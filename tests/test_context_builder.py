from technical_knowledge_assistant.rag.context_builder import build_context
from technical_knowledge_assistant.retrieval.retriever import RetrievedChunk


def test_build_context():

    results = [
        RetrievedChunk(
            content="Docker runs isolated containers.",
            document_name="docker.md",
            distance=0.15
        ),
        RetrievedChunk(
            content="PostgreSQL stores relational data.",
            document_name="database.md",
            distance=0.25
        )
    ]

    context = build_context(results)

    assert "[Source 1: docker.md]" in context
    assert "[Source 2: database.md]" in context
    assert "Docker runs isolated containers." in context
    assert "PostgreSQL stores relational data." in context