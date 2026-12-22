from dataclasses import dataclass


from technical_knowledge_assistant.retrieval.retriever import (
    Retriever,
    RetrievedChunk
)
from technical_knowledge_assistant.llm.groq_client import GroqClient
from technical_knowledge_assistant.rag.prompt_builder import build_prompt

@dataclass
class RAGResponse:
    answer: str
    sources: list[RetrievedChunk]
class RAGChain:

    def __init__(self, retriever: Retriever, llm: GroqClient):
        self.retriever = retriever
        self.llm = llm

    def answer(self, question: str) -> RAGResponse:

        # 1. Retrieve relevant chunks
        results = self.retriever.retrieve(question)

        # 2. Check if relevant chunks were found
        if not results:
            return RAGResponse(
                answer="I couldn't find relevant information in the available documents.",
                sources=[]
            )

        # 3. Build the prompt
        prompt = build_prompt(question, results)

        # 4. Generate the answer
        response = self.llm.generate(prompt)

        # 5. Return answer and sources
        return RAGResponse(
            answer=response,
            sources=results
        )
            