import logging
from io import BytesIO
from pathlib import Path

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    UploadFile,
    status,
)
from pypdf import PdfReader
from sqlalchemy.orm import Session

from app.api import deps
from app.core.config import settings
from app.models.all_models import Document, ProcessingJob, User
from app.schemas.all_schemas import (
    AnswerOutput,
    DocumentDetailOut,
    DocumentOut,
    DocumentUpdateTags,
    QuestionInput,
)
from app.services.ai_service import ai_service

router = APIRouter()
logger = logging.getLogger(__name__)


def enqueue_processing(db: Session, document: Document) -> None:
    db.add(ProcessingJob(document_id=document.id, user_id=document.owner_id))
    document.status = "pending"
    db.commit()


@router.post("/upload", response_model=DocumentOut, status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(deps.get_db),
    identity: deps.SecurityContext = Depends(deps.require_scope("documents:write")),
):
    """Uploads plain-text, markdown, or PDF files and registers an AI processing background task."""
    current_user = identity.user
    filename = Path(file.filename or "upload").name
    file_ext = filename.split(".")[-1].lower()

    if file_ext not in ["txt", "md", "pdf"]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file extension. Only .txt, .md, and .pdf are allowed.",
        )

    # Read and parse contents
    if (
        db.query(Document).filter(Document.owner_id == current_user.id).count()
        >= settings.MAX_DOCUMENTS_PER_USER
    ):
        raise HTTPException(status_code=429, detail="Document quota reached")

    text_content = ""
    try:
        file_bytes = await file.read(settings.MAX_UPLOAD_BYTES + 1)
        if len(file_bytes) > settings.MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="File exceeds the upload limit")
        if file_ext == "pdf":
            pdf_reader = PdfReader(BytesIO(file_bytes))
            pages = []
            for page in pdf_reader.pages:
                page_text = page.extract_text()
                if page_text:
                    pages.append(page_text)
                else:
                    pages.append("")
            if not any(page.strip() for page in pages):
                try:
                    import pytesseract
                    from pdf2image import convert_from_bytes

                    pages = [
                        pytesseract.image_to_string(image)
                        for image in convert_from_bytes(file_bytes)
                    ]
                except (ImportError, RuntimeError) as exc:
                    raise HTTPException(
                        status_code=422,
                        detail="Scanned PDF detected. Install Tesseract, Poppler, pdf2image and pytesseract to enable OCR.",
                    ) from exc
            text_content = "\f".join(pages)
        else:
            text_content = file_bytes.decode("utf-8")
    except HTTPException:
        raise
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

    enqueue_processing(db, db_doc)

    return DocumentOut.model_validate(db_doc)


@router.post("/{doc_id}/reprocess", response_model=DocumentOut)
def reprocess_document(
    doc_id: int,
    db: Session = Depends(deps.get_db),
    current_user: User = Depends(deps.get_current_user),
):
    doc = (
        db.query(Document)
        .filter(Document.id == doc_id, Document.owner_id == current_user.id)
        .first()
    )
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    active_job = (
        db.query(ProcessingJob)
        .filter(
            ProcessingJob.document_id == doc.id,
            ProcessingJob.status.in_(["queued", "processing"]),
        )
        .first()
    )
    if not active_job:
        enqueue_processing(db, doc)
    db.refresh(doc)
    return DocumentOut.model_validate(doc)


@router.get("/", response_model=list[DocumentOut])
def list_documents(
    search: str | None = None,
    db: Session = Depends(deps.get_db),
    identity: deps.SecurityContext = Depends(deps.require_scope("documents:read")),
):
    """Lists and filters stored documents (SQL title / tag filter)."""
    query = db.query(Document).filter(Document.owner_id == identity.user.id)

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
    identity: deps.SecurityContext = Depends(deps.require_scope("documents:read")),
):
    """Returns full text content and metadata of a single document."""
    doc = (
        db.query(Document)
        .filter(Document.id == doc_id, Document.owner_id == identity.user.id)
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
    identity: deps.SecurityContext = Depends(deps.require_scope("documents:write")),
):
    """Deletes a document and cascades deletion to vector database chunks."""
    doc = (
        db.query(Document)
        .filter(Document.id == doc_id, Document.owner_id == identity.user.id)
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
    identity: deps.SecurityContext = Depends(deps.require_scope("documents:write")),
):
    """Updates the custom tags associated with a document."""
    doc = (
        db.query(Document)
        .filter(Document.id == doc_id, Document.owner_id == identity.user.id)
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
    current_identity: deps.SecurityContext = Depends(deps.enforce_chat_rate_limit),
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
    current_identity: deps.SecurityContext = Depends(deps.enforce_chat_rate_limit),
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
