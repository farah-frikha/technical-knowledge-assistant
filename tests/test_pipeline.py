from technical_knowledge_assistant.ingestion.loader import load_document
from technical_knowledge_assistant.ingestion.chunker import split_text
from technical_knowledge_assistant.embeddings.embedder import Embedder


def test_document_pipeline():
    # Load document
    text = load_document("documents/sample.pdf")

    # Split into chunks
    chunks = split_text(text, chunk_size=500, overlap=50)

    # Generate embeddings
    embedder = Embedder()

    embeddings = [
        embedder.generate_embedding(chunk)
        for chunk in chunks
    ]

    # Verify the complete pipeline
    assert len(chunks) > 0
    assert len(embeddings) == len(chunks)
    assert all(len(embedding) == 384 for embedding in embeddings)