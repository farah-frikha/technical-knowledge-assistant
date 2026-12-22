from technical_knowledge_assistant.retrieval.retriever import Retriever


def test_retrieve():
    retriever = Retriever(top_k=2)
    results = retriever.retrieve("How can I isolate my application?")

    assert len(results) <= 2

    for result in results:
        assert isinstance(result.content, str)
        assert isinstance(result.document_name, str)
        assert isinstance(result.distance, float)
        assert result.distance <= retriever.distance_threshold