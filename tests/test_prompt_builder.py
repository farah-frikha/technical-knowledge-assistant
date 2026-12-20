from technical_knowledge_assistant.rag.prompt_builder import build_prompt
from technical_knowledge_assistant.retrieval.retriever import RetrievedChunk


def test_build_prompt():
    results = [
        RetrievedChunk(
            content="Docker runs applications in isolated containers.",
            document_name="docker.md",
            distance=0.15
        )
    ]

    question = "How can I isolate my application?"

    prompt = build_prompt(question, results)

    print("\n========== GENERATED PROMPT ==========\n")
    print(prompt)
    print("\n======================================\n")

    assert "technical knowledge assistant" in prompt
    assert "Docker runs applications in isolated containers." in prompt
    assert "docker.md" in prompt
    assert question in prompt
    assert "don't know" in prompt