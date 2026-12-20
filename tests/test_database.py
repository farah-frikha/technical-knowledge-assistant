from technical_knowledge_assistant.retrieval.vector_store import (
    get_connection,
    insert_chunk
)


def test_database_connection():
    connection = get_connection()

    assert connection is not None

    connection.close()


def test_insert_chunk():
    embedding = [0.1] * 384

    insert_chunk(
        content="Docker allows applications to run in isolated containers.",
        document_name="docker_intro.md",
        embedding=embedding
    )

    connection = get_connection()

    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT content, document_name, vector_dims(embedding)
                FROM document_chunks
                WHERE document_name = %s
                ORDER BY id DESC
                LIMIT 1
                """,
                ("docker_intro.md",)
            )

            result = cursor.fetchone()

        assert result is not None
        assert result[0] == "Docker allows applications to run in isolated containers."
        assert result[1] == "docker_intro.md"
        assert result[2] == 384

    finally:
        connection.close()