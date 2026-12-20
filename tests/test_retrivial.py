from technical_knowledge_assistant.embeddings.embedder import Embedder

from technical_knowledge_assistant.retrieval.vector_store import (
    get_connection,
    insert_chunk,
    search_similar_chunks
)
def clean_test_data():
    connection = get_connection()

    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                DELETE FROM document_chunks
                WHERE document_name LIKE 'retrieval_test_%'
                """
            )

        connection.commit()

    finally:
        connection.close()
def test_search_similar_chunks():
    clean_test_data() 
    embedder = Embedder()

    # Prepare test documents
    chunks = [
        "Docker allows applications to run in isolated containers.",
        "PostgreSQL is a relational database management system.",
        "Docker containers provide application isolation."
    ]

    # Generate embeddings and insert chunks
    for index, chunk in enumerate(chunks):
        embedding = embedder.generate_embedding(chunk)

        insert_chunk(
            content=chunk,
            document_name=f"retrieval_test_{index}.md",
            embedding=embedding
        )

    # Generate query embedding
    query = "How can I isolate my application?"
    query_embedding = embedder.generate_embedding(query)

    # Search for similar chunks
    results = search_similar_chunks(
        query_embedding=query_embedding,
        limit=2
    )
    for result in results:
        content, document_name, distance = result

        print(f"Document: {document_name}")
        print(f"Content: {content}")
        print(f"Cosine distance: {distance}")
        print("-------------------------")
    assert len(results) == 2
    assert "Docker" in results[0][0]