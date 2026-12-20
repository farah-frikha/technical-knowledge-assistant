import hashlib
from pathlib import Path

from technical_knowledge_assistant.ingestion.loader import load_document
from technical_knowledge_assistant.ingestion.chunker import split_text
from technical_knowledge_assistant.embeddings.embedder import Embedder
from technical_knowledge_assistant.retrieval.vector_store import (
    get_connection,
    get_or_create_document,
    insert_chunk
)


def ingest_document(
    file_path: str,
    chunk_size: int = 500,
    overlap: int = 50
) -> int:

    # 1. Load document
    text = load_document(file_path)

    # 2. Generate SHA-256 hash
    content_hash = hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()

    document_name = Path(file_path).name

    # 3. Split document into chunks
    chunks = split_text(
        text,
        chunk_size=chunk_size,
        overlap=overlap
    )

    if not chunks:
        return 0

    # 4. Initialize embedding model and generate embeddings
    embedder = Embedder()

    embeddings = [
        embedder.generate_embedding(chunk)
        for chunk in chunks
    ]

    # 5. Start database transaction
    connection = get_connection()

    try:
        document_id, created = get_or_create_document(
            connection=connection,
            name=document_name,
            content_hash=content_hash
        )

        if not created:
            connection.rollback()
            return 0

        # 6. Insert all chunks
        for chunk, embedding in zip(chunks, embeddings):
            insert_chunk(
                connection=connection,
                content=chunk,
                document_id=document_id,
                embedding=embedding
            )

        # 7. Commit the complete transaction
        connection.commit()

        return len(chunks)

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()