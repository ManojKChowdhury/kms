import logging
from typing import Any

import numpy as np
from langchain_community.chat_models import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings

# LangChain Imports
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from app.core.config import settings
from app.models.all_models import Document, DocumentChunk

logger = logging.getLogger(__name__)


class AIService:
    def __init__(self):
        # Initialize Embeddings
        self._init_embeddings()
        # Initialize LLM
        self._init_llm()

    def _init_embeddings(self):
        """Initializes embedding models. Defaults to local HuggingFace if keys are missing."""
        if settings.EMBEDDING_PROVIDER == "openai" and settings.OPENAI_API_KEY:
            try:
                self.embeddings = OpenAIEmbeddings(
                    openai_api_key=settings.OPENAI_API_KEY,
                    model="text-embedding-3-small",
                )
                logger.info("Initialized OpenAI Embeddings (dimension 1536)")
                return
            except Exception as e:
                logger.error(
                    f"Failed to initialize OpenAI Embeddings: {e}. Falling back to local."
                )

        # Local embeddings are 384-dimensional. Never silently write them into
        # a database column configured for OpenAI's 1536-dimensional vectors.
        if settings.EMBEDDING_DIMENSION != 384:
            logger.warning(
                "Configured embedding provider is unavailable; using dimension-safe mock embeddings"
            )
            self.embeddings = MockEmbeddings(dimension=settings.EMBEDDING_DIMENSION)
            return

        # Local Embedding fallback
        try:
            self.embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )
            logger.info("Initialized local HuggingFace Embeddings (dimension 384)")
        except Exception as e:
            logger.error(
                f"Failed to initialize HuggingFace Embeddings: {e}. Using Mock Embeddings."
            )
            self.embeddings = MockEmbeddings(dimension=384)

    def _init_llm(self):
        """Initializes the chat model based on provider settings."""
        self.llm_provider = settings.DEFAULT_LLM_PROVIDER

        if self.llm_provider == "openai" and settings.OPENAI_API_KEY:
            try:
                self.llm = ChatOpenAI(
                    openai_api_key=settings.OPENAI_API_KEY,
                    model="gpt-4o-mini",
                    temperature=0.3,
                )
                logger.info("Initialized OpenAI Chat LLM (gpt-4o-mini)")
                return
            except Exception as e:
                logger.error(f"OpenAI LLM initialization failed: {e}")

        elif self.llm_provider == "ollama":
            try:
                self.llm = ChatOllama(
                    base_url=settings.OLLAMA_BASE_URL, model="llama3", temperature=0.3
                )
                logger.info("Initialized local Ollama LLM (llama3)")
                return
            except Exception as e:
                logger.error(f"Ollama LLM initialization failed: {e}")

        # Local mock fallback to allow running without any keys or installations
        logger.warning(
            "No API credentials or Ollama detected. Using Mock LLM for summarization & Q&A."
        )
        self.llm = MockLLM()

    def get_embedding(self, text: str) -> list[float]:
        """Generates embeddings for a given text."""
        try:
            return self.embeddings.embed_query(text)
        except Exception as e:
            logger.error(f"Error generating embedding: {e}")
            # Return zero vector if it fails
            return [0.0] * settings.EMBEDDING_DIMENSION

    def log_usage(self, response: Any, operation: str) -> None:
        metadata = getattr(response, "response_metadata", {}) or {}
        usage = metadata.get("token_usage") or metadata.get("usage") or {}
        input_tokens = usage.get("prompt_tokens", usage.get("input_tokens", 0))
        output_tokens = usage.get("completion_tokens", usage.get("output_tokens", 0))
        cost = (
            input_tokens * settings.LLM_INPUT_COST_PER_MILLION
            + output_tokens * settings.LLM_OUTPUT_COST_PER_MILLION
        ) / 1_000_000
        logger.info(
            "llm_usage operation=%s provider=%s input_tokens=%s output_tokens=%s estimated_cost=%.6f",
            operation,
            self.llm_provider,
            input_tokens,
            output_tokens,
            cost,
        )

    def split_text(
        self, text: str, chunk_size: int = 800, chunk_overlap: int = 150
    ) -> list[str]:
        """Splits document text into manageable overlapping chunks."""
        # Simple recursive text splitter implementation to avoid heavy dependency layers
        words = text.split()
        chunks = []
        current_chunk = []
        current_length = 0

        for word in words:
            current_chunk.append(word)
            current_length += len(word) + 1  # count word + space
            if current_length >= chunk_size:
                chunks.append(" ".join(current_chunk))
                # keep overlap
                overlap_words = current_chunk[-max(1, int(chunk_overlap / 10)) :]
                current_chunk = list(overlap_words)
                current_length = sum(len(w) + 1 for w in current_chunk)

        if current_chunk:
            chunks.append(" ".join(current_chunk))

        return chunks

    def split_document(self, text: str) -> list[tuple[str, int]]:
        chunks = []
        for page_number, page in enumerate(text.split("\f"), start=1):
            chunks.extend((chunk, page_number) for chunk in self.split_text(page))
        return chunks

    def process_and_index_document(self, db: Session, doc_id: int):
        """Processes document: generates summary, extracts tags, splits, embeds, and stores chunks."""
        doc = db.query(Document).filter(Document.id == doc_id).first()
        if not doc:
            return

        try:
            doc.status = "processing"
            db.commit()

            # 1. Summarization
            summary = self.summarize_text(doc.content)
            doc.summary = summary

            # 2. Tag Extraction
            tags = self.extract_tags(doc.content)
            doc.tags = ",".join(tags)

            # 3. Text Chunking
            chunks = self.split_document(doc.content)

            # 4. Clear old chunks if any exist (in case of re-indexing)
            db.query(DocumentChunk).filter(DocumentChunk.document_id == doc.id).delete()

            # 5. Embedding generation and storage
            for idx, (chunk_text, page_number) in enumerate(chunks):
                vector = self.get_embedding(chunk_text)
                db_chunk = DocumentChunk(
                    document_id=doc.id,
                    content=chunk_text,
                    embedding=vector,
                    chunk_index=idx,
                    page_number=page_number,
                )
                db.add(db_chunk)

            doc.status = "completed"
            db.commit()
            logger.info(f"Successfully processed and indexed document ID: {doc.id}")

        except Exception as e:
            db.rollback()
            doc.status = "failed"
            db.commit()
            logger.error(f"Failed to process document ID {doc_id}: {e}", exc_info=True)
            raise

    def summarize_text(self, text: str) -> str:
        """Invokes LLM to generate summary of document text."""
        prompt = (
            "Summarize the following document content in a concise, structured manner. "
            "Identify the core topic, key takeaways, and conclusions. "
            "Write the summary in about 150-250 words.\n\n"
            f"Content:\n{text[:12000]}\n\nSummary:"
        )
        try:
            response = self.llm.invoke(prompt)
            self.log_usage(response, "summarize")
            if hasattr(response, "content"):
                return response.content.strip()
            return str(response).strip()
        except Exception as e:
            logger.error(f"Error calling LLM for summarization: {e}")
            # Primitive fallback
            return f"Summary fallback (AI processing error): {text[:200]}..."

    def extract_tags(self, text: str) -> list[str]:
        """Invokes LLM to extract keywords/tags from document text."""
        prompt = (
            "Extract 3 to 5 relevant technical/domain tags or keywords for the following content. "
            "Respond ONLY with a comma-separated list of tags, without numbering, explanation, or introductory text. "
            "Example format: angular, rxjs, vector-search\n\n"
            f"Content:\n{text[:6000]}\n\nTags:"
        )
        try:
            response = self.llm.invoke(prompt)
            self.log_usage(response, "extract_tags")
            content = (
                response.content if hasattr(response, "content") else str(response)
            )
            tags = [t.strip().lower() for t in content.split(",") if t.strip()]
            return tags[:6]
        except Exception as e:
            logger.error(f"Error calling LLM for tags: {e}")
            return ["general", "document"]

    def similarity_search(
        self, db: Session, query: str, user_id: int, limit: int = 4
    ) -> list[tuple[DocumentChunk, float]]:
        """Performs pgvector cosine distance search against user's documents."""
        query_vector = self.get_embedding(query)

        # Use pgvector's cosine distance operator. Eager-load the parent document to
        # avoid an N+1 query when callers read chunk.document.
        stmt = (
            select(
                DocumentChunk,
                DocumentChunk.embedding.cosine_distance(query_vector).label("distance"),
            )
            .join(Document)
            .options(joinedload(DocumentChunk.document))
            .where(Document.owner_id == user_id, Document.status == "completed")
            .order_by("distance")
            .limit(limit)
        )

        results = db.execute(stmt).all()
        # Convert list of Row objects to tuples
        return [(row[0], float(row[1])) for row in results]

    def answer_question(
        self, db: Session, question: str, user_id: int, document_id: int | None = None
    ) -> dict[str, Any]:
        """Uses RAG to answer questions based on matching context chunks."""
        # 1. Similarity search
        query_vector = self.get_embedding(question)

        # Build query. Eager-load the parent document so building the context and
        # source list below does not trigger a lazy load per chunk (N+1).
        stmt = (
            select(
                DocumentChunk,
                DocumentChunk.embedding.cosine_distance(query_vector).label("distance"),
            )
            .join(Document)
            .options(joinedload(DocumentChunk.document))
        )
        if document_id:
            stmt = stmt.where(Document.id == document_id)
        stmt = (
            stmt.where(Document.owner_id == user_id, Document.status == "completed")
            .order_by("distance")
            .limit(12)
        )

        vector_chunks = db.execute(stmt).all()

        # Hybrid retrieval: blend vector results with chunks containing question terms.
        terms = [term for term in question.lower().split() if len(term) >= 4][:6]
        keyword_chunks = []
        if terms:
            keyword_stmt = (
                select(DocumentChunk)
                .join(Document)
                .options(joinedload(DocumentChunk.document))
                .where(
                    Document.owner_id == user_id,
                    Document.status == "completed",
                    *[DocumentChunk.content.ilike(f"%{term}%") for term in terms[:2]],
                )
            )
            if document_id:
                keyword_stmt = keyword_stmt.where(Document.id == document_id)
            keyword_chunks = db.execute(keyword_stmt.limit(4)).scalars().all()

        ranked = {}
        for chunk, distance in vector_chunks:
            similarity = 1 - float(distance)
            if similarity >= settings.MIN_RELEVANCE_SCORE:
                ranked[chunk.id] = (chunk, similarity)
        for chunk in keyword_chunks:
            previous = ranked.get(chunk.id)
            ranked[chunk.id] = (chunk, max(previous[1] if previous else 0, 0.55))
        chunks = sorted(ranked.values(), key=lambda item: item[1], reverse=True)[:4]

        if not chunks:
            return {
                "answer": "No relevant documents found. Please upload documents and ensure they are processed before asking questions.",
                "sources": [],
            }

        # 2. Build context
        context_parts = []
        sources = []
        for idx, (chunk, similarity) in enumerate(chunks):
            # cosine distance = 1 - cosine similarity. Distance < 0.8 is generally relevant
            context_parts.append(
                f"[Source {idx + 1} (Doc: {chunk.document.title})]:\n{chunk.content}"
            )
            sources.append(
                {
                    "document_id": chunk.document_id,
                    "document_title": chunk.document.title,
                    "chunk_index": chunk.chunk_index,
                    "similarity_score": round(similarity, 4),
                    "page_number": chunk.page_number,
                    "excerpt": chunk.content[:240],
                }
            )

        context_str = "\n\n---\n\n".join(context_parts)

        # 3. Prompt LLM
        prompt = (
            "You are an AI-powered Knowledge Assistant. Answer the user's question based strictly on the provided context snippets. "
            "If the text does not contain the answer, politely state that the information is not found in the files. "
            "Cite your sources (e.g., [Source 1]) when referencing details.\n\n"
            f"Context:\n{context_str}\n\n"
            f"Question: {question}\n\n"
            "Answer:"
        )

        try:
            response = self.llm.invoke(prompt)
            self.log_usage(response, "answer_question")
            answer = response.content if hasattr(response, "content") else str(response)
            return {"answer": answer.strip(), "sources": sources}
        except Exception as e:
            logger.error(f"Error in RAG invocation: {e}")
            return {
                "answer": "An error occurred while communicating with the AI model.",
                "sources": sources,
            }


# --- Mock Fallbacks for Offline/Credential-free runs ---


class MockEmbeddings:
    """Mock Embeddings class mimicking LangChain Embeddings interface."""

    def __init__(self, dimension: int):
        self.dimension = dimension

    def embed_query(self, text: str) -> list[float]:
        # Generate a semi-deterministic vector based on character hashes
        vector = np.zeros(self.dimension)
        for i in range(self.dimension):
            vector[i] = (hash(text + str(i)) % 1000) / 1000.0
        # Normalize
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        return vector.tolist()


class MockLLM:
    """Mock LLM class mimicking LangChain ChatModel interface."""

    def invoke(self, prompt: str) -> Any:
        class MockResponse:
            def __init__(self, content: str):
                self.content = content

        # Very simple extraction depending on prompt content
        if "Summarize" in prompt:
            # Locate content start
            try:
                content_part = prompt.split("Content:\n")[1].split("\n\nSummary:")[0]
                summary = "SUMMARY (LOCAL MOCK AI):\n"
                summary += "• This document discusses: " + content_part[:150] + "...\n"
                summary += "• Key highlights include general topics and textual information stored within the Knowledge Management System.\n"
                summary += "• This summary is generated locally without an external LLM subscription API key."
                return MockResponse(summary)
            except Exception:
                return MockResponse(
                    "SUMMARY (MOCK): Document content processed locally. Add an OpenAI key to get production-grade summaries."
                )
        elif "Extract 3 to 5" in prompt:
            # Look for common keywords in content
            content_lower = prompt.lower()
            found = []
            keywords = [
                "angular",
                "rxjs",
                "fastapi",
                "python",
                "postgres",
                "vector",
                "database",
                "ai",
                "security",
                "oauth",
            ]
            for k in keywords:
                if k in content_lower:
                    found.append(k)
            if not found:
                found = ["knowledge", "document", "general"]
            return MockResponse(", ".join(found[:5]))
        else:
            # QA response
            return MockResponse(
                "ANSWER (LOCAL MOCK AI):\n"
                "I am running in offline mock mode. Below is the retrieved database context that would be sent to OpenAI:\n\n"
                f'You asked: "{prompt.split("Question: ")[-1].split("Answer:")[0].strip()}"\n\n'
                "To get genuine LLM responses, please configure `OPENAI_API_KEY` or start local Ollama."
            )


ai_service = AIService()
