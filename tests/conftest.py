import pytest

from technical_knowledge_assistant.retrieval.vector_store import get_connection


@pytest.fixture
def cleanup_test_documents():
    yield

    connection = get_connection()

    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                DELETE FROM documents
                WHERE name LIKE 'pytest_%'
                """
            )

        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()