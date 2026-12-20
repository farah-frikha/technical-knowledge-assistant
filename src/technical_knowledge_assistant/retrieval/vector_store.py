import os

import psycopg
from dotenv import load_dotenv


# Load environment variables from .env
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
def insert_chunk(content: str, document_name: str, embedding: list[float]):
    connection = get_connection()

    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO document_chunks (content, document_name, embedding)
                VALUES (%s, %s, %s)
                """,
                (content, document_name, embedding)
            )

        connection.commit()

    except Exception as e:
        print(f"Error occurred while inserting chunk: {e}")
        connection.rollback()
    finally:
        connection.close()
def search_similar_chunks(
    query_embedding: list[float],
    limit: int = 3
) -> list[tuple]:

    connection = get_connection()

    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT content, document_name,
                       embedding <=> %s::vector AS distance
                FROM document_chunks
                WHERE embedding <=> %s::vector < 0.5
                ORDER BY distance
                LIMIT %s
                """,
                (query_embedding, limit)
            )

            results = cursor.fetchall()

        return results

    finally:
        connection.close()