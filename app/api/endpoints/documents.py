import asyncio
import logging

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    HTTPException,
    UploadFile,
    status,
)
from pypdf import PdfReader
from sqlalchemy.orm import Session

from app.api import deps
from app.core.database import SessionLocal
from app.models.all_models import Document, User
from app.schemas.all_schemas import (
    AnswerOutput,
    DocumentDetailOut,
    DocumentOut,
    DocumentUpdateTags,
    QuestionInput,
)
from app.services.ai_service import ai_service
from app.services.websocket_manager import ws_manager

router = APIRouter()
logger = logging.getLogger(__name__)


def run_background_indexing(doc_id: int, user_id: int):
    """Background task to run LangChain text splitting, embedding, summarization, and tag generation."""
    # Create isolated DB session for background thread
    db = SessionLocal()
    try:
        # 1. Update websocket clients that processing has started
        asyncio.run(
            ws_manager.send_to_user(
                {
                    "event": "doc_status",
                    "doc_id": doc_id,
                    "status": "processing",
                    "message": "AI generation and indexing started...",
                },
                user_id,
            )
        )

        # 2. Run heavy AI operations (LLM summarization, embeddings)
        ai_service.process_and_index_document(db, doc_id)

        # 3. Retrieve final status
        doc = db.query(Document).filter(Document.id == doc_id).first()
        status_val = doc.status if doc else "failed"

        # 4. Notify websocket clients of final completion state
        asyncio.run(
            ws_manager.send_to_user(
                {
                    "event": "doc_status",
                    "doc_id": doc_id,
                    "status": status_val,
                    "message": "AI indexing completed!"
                    if status_val == "completed"
                    else "AI indexing failed.",
                },
                user_id,
            )
        )

    except Exception as e:
        logger.error(
            f"Background task exception for document {doc_id}: {e}", exc_info=True
        )
    finally:
        db.close()


@router.post("/upload", response_model=DocumentOut, status_code=status.HTTP_201_CREATED)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    db: Session = Depends(deps.get_db),
    current_user: User = Depends(deps.get_current_user),
):
    """Uploads plain-text, markdown, or PDF files and registers an AI processing background task."""
    filename = file.filename
    file_ext = filename.split(".")[-1].lower()

    if file_ext not in ["txt", "md", "pdf"]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file extension. Only .txt, .md, and .pdf are allowed.",
        )

    # Read and parse contents
    text_content = ""
    try:
        if file_ext == "pdf":
            pdf_reader = PdfReader(file.file)
            for page in pdf_reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text_content += page_text + "\n"
        else:
            file_bytes = await file.read()
            text_content = file_bytes.decode("utf-8")
    except Exception as e:
        logger.error(f"File reading error: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Could not read or parse the uploaded file.",
        )

    if not text_content.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded file contains no readable text content.",
        )

    # Save document database record in pending state
    db_doc = Document(
        title=filename,
        content=text_content,
        file_type=file_ext,
        status="pending",
        owner_id=current_user.id,
    )
    db.add(db_doc)
    db.commit()
    db.refresh(db_doc)

    # Enqueue AI summarization and embedding calculations
    background_tasks.add_task(run_background_indexing, db_doc.id, current_user.id)

    return DocumentOut.model_validate(db_doc)


@router.get("/", response_model=list[DocumentOut])
def list_documents(
    search: str | None = None,
    db: Session = Depends(deps.get_db),
    current_user: User = Depends(deps.get_current_user),
):
    """Lists and filters stored documents (SQL title / tag filter)."""
    query = db.query(Document).filter(Document.owner_id == current_user.id)

    if search:
        search_term = f"%{search}%"
        query = query.filter(
            (Document.title.ilike(search_term)) | (Document.tags.ilike(search_term))
        )

    db_docs = query.order_by(Document.created_at.desc()).all()
    return [DocumentOut.model_validate(d) for d in db_docs]


@router.get("/{doc_id}", response_model=DocumentDetailOut)
def get_document(
    doc_id: int,
    db: Session = Depends(deps.get_db),
    current_user: User = Depends(deps.get_current_user),
):
    """Returns full text content and metadata of a single document."""
    doc = (
        db.query(Document)
        .filter(Document.id == doc_id, Document.owner_id == current_user.id)
        .first()
    )
    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found"
        )
    return DocumentDetailOut.model_validate(doc)


@router.delete("/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(
    doc_id: int,
    db: Session = Depends(deps.get_db),
    current_user: User = Depends(deps.get_current_user),
):
    """Deletes a document and cascades deletion to vector database chunks."""
    doc = (
        db.query(Document)
        .filter(Document.id == doc_id, Document.owner_id == current_user.id)
        .first()
    )
    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found"
        )
    db.delete(doc)
    db.commit()
    return None


@router.put("/{doc_id}/tags", response_model=DocumentOut)
def update_document_tags(
    doc_id: int,
    tags_in: DocumentUpdateTags,
    db: Session = Depends(deps.get_db),
    current_user: User = Depends(deps.get_current_user),
):
    """Updates the custom tags associated with a document."""
    doc = (
        db.query(Document)
        .filter(Document.id == doc_id, Document.owner_id == current_user.id)
        .first()
    )
    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found"
        )
    doc.tags = ",".join([t.strip().lower() for t in tags_in.tags if t.strip()])
    db.commit()
    db.refresh(doc)
    return DocumentOut.model_validate(doc)


# --- AI & RAG Endpoints ---


@router.post("/chat", response_model=AnswerOutput)
def query_knowledge_base(
    query: QuestionInput,
    db: Session = Depends(deps.get_db),
    current_identity: deps.SecurityContext = Depends(deps.get_current_identity),
):
    """RAG Chat query across all indexed documents owned by the active user/agent context."""
    user_id = current_identity.user.id
    response = ai_service.answer_question(db, query.question, user_id=user_id)
    return response


@router.post("/{doc_id}/chat", response_model=AnswerOutput)
def query_single_document(
    doc_id: int,
    query: QuestionInput,
    db: Session = Depends(deps.get_db),
    current_identity: deps.SecurityContext = Depends(deps.get_current_identity),
):
    """RAG Chat query scoped to a single document index."""
    user_id = current_identity.user.id
    # Verify ownership
    doc = (
        db.query(Document)
        .filter(Document.id == doc_id, Document.owner_id == user_id)
        .first()
    )
    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found"
        )

    response = ai_service.answer_question(
        db, query.question, user_id=user_id, document_id=doc_id
    )
    return response
