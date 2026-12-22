import os

import psycopg
from dotenv import load_dotenv


load_dotenv()


def get_connection():
    connection = psycopg.connect(
        host="localhost",
        port=os.getenv("POSTGRES_PORT"),
        dbname=os.getenv("POSTGRES_DB"),
        user=os.getenv("POSTGRES_USER"),
        password=os.getenv("POSTGRES_PASSWORD")
    )

    return connection


def get_or_create_document(
    connection,
    name: str,
    content_hash: str
) -> tuple[int, bool]:

    with connection.cursor() as cursor:
        cursor.execute(
            """
            INSERT INTO documents (name, content_hash)
            VALUES (%s, %s)
            ON CONFLICT (content_hash) DO NOTHING
            RETURNING id
            """,
            (name, content_hash)
        )

        result = cursor.fetchone()

        if result is not None:
            return result[0], True

        cursor.execute(
            """
            SELECT id
            FROM documents
            WHERE content_hash = %s
            """,
            (content_hash,)
        )

        return cursor.fetchone()[0], False


def insert_chunk(
    connection,
    content: str,
    document_id: int,
    embedding: list[float],
    page_number: int | None = None
):
    with connection.cursor() as cursor:
        cursor.execute(
            """
            INSERT INTO document_chunks (
                content,
                document_id,
                embedding,
                page_number
            )
            VALUES (%s, %s, %s, %s)
            """,
            (content, document_id, embedding, page_number)
        )




def search_similar_chunks(
    query_embedding: list[float],
    limit: int = 3
) -> list[tuple]:

    connection = get_connection()

    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT
                    chunks.content,
                    documents.name,
                    chunks.page_number,
                    chunks.embedding <=> %s::vector AS distance
                FROM document_chunks AS chunks
                JOIN documents
                    ON chunks.document_id = documents.id
                ORDER BY distance
                LIMIT %s
                """,
                (query_embedding, limit)
            )

            results = cursor.fetchall()

        return results

    finally:
        connection.close()
