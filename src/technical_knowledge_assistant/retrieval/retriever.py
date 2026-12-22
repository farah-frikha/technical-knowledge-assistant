
from dataclasses import dataclass

from technical_knowledge_assistant.embeddings.embedder import Embedder
from technical_knowledge_assistant.retrieval.vector_store import search_similar_chunks


@dataclass
class RetrievedChunk:
    content: str
    document_name: str
    distance: float
    page_number: int | None = None


class Retriever:

    def __init__(
        self,
        top_k: int = 3,
        distance_threshold: float = 0.30
    ):
        self.embedder = Embedder()
        self.top_k = top_k
        self.distance_threshold = distance_threshold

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
                page_number=page_number,
                distance=distance
            )
            for content, document_name, page_number, distance in results
            if distance <= self.distance_threshold
        ]
