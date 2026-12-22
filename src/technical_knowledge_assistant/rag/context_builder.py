
from technical_knowledge_assistant.retrieval.retriever import RetrievedChunk


def build_context(results: list[RetrievedChunk]) -> str:
    context_parts = []

    for index, result in enumerate(results, start=1):

        if result.page_number is not None:
            source = (
                f"[Source {index}: {result.document_name}, "
                f"page {result.page_number}]"
            )
        else:
            source = f"[Source {index}: {result.document_name}]"

        context_parts.append(
            f"{source}\n{result.content}"
        )

    return "\n\n".join(context_parts)
