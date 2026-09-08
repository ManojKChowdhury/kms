from app.core.config import settings
from app.services.ai_service import MockEmbeddings, MockLLM, ai_service


def test_split_text_produces_multiple_chunks_for_long_input():
    text = " ".join(f"word{i}" for i in range(500))
    chunks = ai_service.split_text(text, chunk_size=200, chunk_overlap=50)
    assert len(chunks) > 1
    assert all(chunk for chunk in chunks)


def test_split_text_short_input_is_single_chunk():
    chunks = ai_service.split_text("just a few words here")
    assert chunks == ["just a few words here"]


def test_split_document_assigns_page_numbers_on_formfeed():
    text = "page one content\fpage two content"
    result = ai_service.split_document(text)
    pages = {page for _, page in result}
    assert pages == {1, 2}


def test_mock_embeddings_dimension_and_normalized():
    emb = MockEmbeddings(dimension=16)
    vector = emb.embed_query("hello world")
    assert len(vector) == 16
    norm = sum(component**2 for component in vector) ** 0.5
    assert abs(norm - 1.0) < 1e-6


def test_mock_llm_summarize_and_tags_and_qa():
    llm = MockLLM()

    summary = llm.invoke("Summarize the following.\n\nContent:\nangular\n\nSummary:")
    assert "SUMMARY" in summary.content

    tags = llm.invoke("Extract 3 to 5 tags.\n\nContent:\nangular and fastapi\n\nTags:")
    assert "angular" in tags.content
    assert "fastapi" in tags.content

    answer = llm.invoke("Context...\n\nQuestion: what is this?\n\nAnswer:")
    assert "what is this?" in answer.content


def test_get_embedding_returns_zero_vector_on_failure():
    class BoomEmbeddings:
        def embed_query(self, text):
            raise RuntimeError("provider down")

    original = ai_service.embeddings
    ai_service.embeddings = BoomEmbeddings()
    try:
        vector = ai_service.get_embedding("anything")
    finally:
        ai_service.embeddings = original

    assert vector == [0.0] * settings.EMBEDDING_DIMENSION
