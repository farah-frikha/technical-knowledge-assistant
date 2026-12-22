
import hashlib
from pathlib import Path

from technical_knowledge_assistant.ingestion.loader import load_document_with_pages
from technical_knowledge_assistant.ingestion.chunker import split_pages
from technical_knowledge_assistant.embeddings.embedder import Embedder
from technical_knowledge_assistant.retrieval.vector_store import (
    get_connection,
    get_or_create_document,
    insert_chunk
)


def ingest_document(
    file_path: str,
    chunk_size: int = 200,
    overlap: int = 30
) -> int:

    # 1. Load document pages
    pages = load_document_with_pages(file_path)

    # 2. Generate SHA-256 hash
    text = "\n".join(content for content, _ in pages)

    content_hash = hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()

    document_name = Path(file_path).name

    # 3. Split pages into chunks while preserving page numbers
    chunks_with_pages = split_pages(
        pages,
        chunk_size=chunk_size,
        overlap=overlap
    )

    if not chunks_with_pages:
        return 0

    # 4. Generate embeddings
    embedder = Embedder()

    embeddings = [
        embedder.generate_embedding(chunk)
        for chunk, _ in chunks_with_pages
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

        # 6. Insert chunks with their page numbers
        for (chunk, page_number), embedding in zip(
            chunks_with_pages,
            embeddings
        ):
            insert_chunk(
                connection=connection,
                content=chunk,
                document_id=document_id,
                embedding=embedding,
                page_number=page_number
            )

        # 7. Commit the transaction
        connection.commit()

        return len(chunks_with_pages)

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()
