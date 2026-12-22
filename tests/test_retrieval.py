import hashlib
import uuid

from technical_knowledge_assistant.embeddings.embedder import Embedder

from technical_knowledge_assistant.retrieval.vector_store import (
    get_connection,
    get_or_create_document,
    insert_chunk,
    search_similar_chunks
)


def test_search_similar_chunks(cleanup_test_documents):
    embedder = Embedder()

    # 1. Prepare test chunks
    chunks = [
        "Docker allows applications to run in isolated containers.",
        "PostgreSQL is a relational database management system.",
        "Docker containers provide application isolation."
    ]

    # 2. Create a unique test document
    unique_id = uuid.uuid4().hex

    document_name = f"pytest_retrieval_test_{unique_id}.md"

    content_hash = hashlib.sha256(
        "\n".join(chunks).encode("utf-8")
    ).hexdigest()

    connection = get_connection()

    try:
        document_id, created = get_or_create_document(
            connection=connection,
            name=document_name,
            content_hash=content_hash
        )

        # 3. Generate embeddings and insert chunks
        for chunk in chunks:
            embedding = embedder.generate_embedding(chunk)

            insert_chunk(
                connection=connection,
                content=chunk,
                document_id=document_id,
                embedding=embedding
            )

        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()

    # 4. Generate query embedding
    query = "How can I isolate my application?"
    query_embedding = embedder.generate_embedding(query)

    # 5. Search for similar chunks
    results = search_similar_chunks(
        query_embedding=query_embedding,
        limit=2
    )

    for result in results:
        content, document_name, page_number, distance = result

        print(f"Document: {document_name}")
        print(f"Page: {page_number}")
        print(f"Content: {content}")
        print(f"Cosine distance: {distance}")
        print("-------------------------")

    assert len(results) == 2
    assert "Docker" in results[0][0]