from technical_knowledge_assistant.embeddings.embedder import Embedder


def test_generate_embedding():
    embedder = Embedder()

    embedding = embedder.generate_embedding(
        "Docker is a containerization platform."
    )

    assert isinstance(embedding, list)
    assert len(embedding) == 384
    assert all(isinstance(value, float) for value in embedding)