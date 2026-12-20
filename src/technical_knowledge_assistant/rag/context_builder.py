from technical_knowledge_assistant.retrieval.retriever import RetrievedChunk


def build_context(results: list[RetrievedChunk]) -> str:
    context_parts = []

    for index, result in enumerate(results, start=1):
        source = f"[Source {index}: {result.document_name}]"

        context_parts.append(
            f"{source}\n{result.content}"
        )

    return "\n\n".join(context_parts)