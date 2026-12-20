from technical_knowledge_assistant.retrieval.vector_store import (
    get_connection,
        get_or_create_document,
    insert_chunk
)


def test_database_connection():
    connection = get_connection()

    assert connection is not None

    connection.close()


import uuid

def test_insert_chunk(cleanup_test_documents):
    embedding = [0.1] * 384
    connection = get_connection()

    unique_id = uuid.uuid4().hex

    try:
        document_id, created = get_or_create_document(
            connection=connection,
            name=f"pytest_database_{unique_id}.md",
            content_hash=unique_id
        )

        insert_chunk(
            connection=connection,
            content="Docker allows applications to run in isolated containers.",
            document_id=document_id,
            embedding=embedding
        )

        connection.commit()

        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT content, document_id, vector_dims(embedding)
                FROM document_chunks
                WHERE document_id = %s
                """,
                (document_id,)
            )

            result = cursor.fetchone()

        assert result is not None
        assert result[0] == "Docker allows applications to run in isolated containers."
        assert result[1] == document_id
        assert result[2] == 384

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()