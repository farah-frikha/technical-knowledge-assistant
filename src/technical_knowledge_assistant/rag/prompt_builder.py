from technical_knowledge_assistant.rag.context_builder import build_context
from technical_knowledge_assistant.retrieval.retriever import RetrievedChunk


def build_prompt(
    question: str,
    results: list[RetrievedChunk]
) -> str:

    context = build_context(results)

    prompt = f"""
You are a technical knowledge assistant.

Answer the question using only the provided context.
If the answer is not available in the context, say that you don't know.

Context:
{context}

Question:
{question}

Answer:
"""

    return prompt.strip()