from technical_knowledge_assistant.embeddings.embedder import Embedder
from technical_knowledge_assistant.retrieval.vector_store import search_similar_chunks

from dataclasses import dataclass


@dataclass
class RetrievedChunk:
    content: str
    document_name: str
    distance: float
class Retriever:

    def __init__(self, top_k: int = 3):
        self.embedder = Embedder()
        self.top_k = top_k

    def retrieve(self, query: str) -> list[RetrievedChunk]:
        query_embedding = self.embedder.generate_embedding(query)

        results = search_similar_chunks(
            query_embedding=query_embedding,
            limit=self.top_k
        )

        return [
            RetrievedChunk(
                content=content,
                document_name=document_name,
                distance=distance
            )
            for content, document_name, distance in results
        ]