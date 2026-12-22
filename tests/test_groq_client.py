from technical_knowledge_assistant.llm.groq_client import GroqClient


def test_groq_client_initialization():
    client = GroqClient(model="test-model")

    print("\n========== GROQ CLIENT ==========\n")
    print(f"Model: {client.model}")
    print(f"Client: {client.client}")
    print("\n======================================\n")

    assert client.model == "test-model"
    assert client.client is not None


def test_groq_generate_response():
    client = GroqClient(model="openai/gpt-oss-120b")

    response = client.generate(
        "Explain what Docker is in two sentences."
    )

    print("\n========== GROQ RESPONSE ==========\n")
    print(response)
    print("\n===================================\n")

    assert isinstance(response, str)
    assert len(response) > 0