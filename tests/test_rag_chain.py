from technical_knowledge_assistant.rag.chain import RAGChain
from technical_knowledge_assistant.retrieval.retriever import RetrievedChunk
from technical_knowledge_assistant.retrieval.retriever import Retriever
from technical_knowledge_assistant.llm.groq_client import GroqClient
from technical_knowledge_assistant.rag.prompt_builder import build_prompt
from technical_knowledge_assistant.llm.groq_client import GroqClientError
from unittest.mock import Mock
import pytest 
class FakeRetriever:

    def retrieve(self, question):
        return [
            RetrievedChunk(
                content="Docker runs applications in isolated containers.",
                document_name="docker.md",
                distance=0.15
            )
        ]


class FakeLLM:

    def __init__(self):
        self.received_prompt = None

    def generate(self, prompt):
        self.received_prompt = prompt
        return "Docker uses containers to isolate applications."


def test_rag_chain():

    retriever = FakeRetriever()
    llm = FakeLLM()

    rag = RAGChain(retriever=retriever, llm=llm)

    question = "How can I isolate my application?"

    answer = rag.answer(question)

    # Verify generated answer
    assert answer.answer == "Docker uses containers to isolate applications."
    assert len(answer.sources) == 1
    assert answer.sources[0].document_name == "docker.md"
    # Verify prompt sent to LLM
    assert question in llm.received_prompt
    assert "Docker runs applications in isolated containers." in llm.received_prompt
    assert "docker.md" in llm.received_prompt
    assert answer.sources[0].content == "Docker runs applications in isolated containers."
    assert answer.sources[0].distance == 0.15
def test_real_rag_chain():
    retriever = Retriever(top_k=3)
    llm = GroqClient(model="openai/gpt-oss-120b")

    rag = RAGChain(
        retriever=retriever,
        llm=llm
    )

    question = "How does Docker isolate applications?"
    answer = rag.answer(question)

    print("\n========== REAL RAG ANSWER ==========\n")
    print(answer)
    print("\n=====================================\n")

    assert isinstance(answer.answer, str)
    assert len(answer.answer) > 0
    assert len(answer.sources) > 0
def test_rag_chain_without_results():
    retriever = FakeRetriever()
    retriever.retrieve = lambda question: []

    llm = FakeLLM()
    rag = RAGChain(retriever=retriever, llm=llm)

    answer = rag.answer("What is Kubernetes?")

    assert answer.answer == "I couldn't find relevant information in the available documents."
    assert answer.sources == []
    assert llm.received_prompt is None
def test_build_context_includes_page_number():
    from technical_knowledge_assistant.rag.context_builder import build_context
    from technical_knowledge_assistant.retrieval.retriever import RetrievedChunk

    results = [
        RetrievedChunk(
            content="Docker containers provide isolation.",
            document_name="docker_guide.pdf",
            distance=0.15,
            page_number=4
        )
    ]

    context = build_context(results)

    assert "[Source 1: docker_guide.pdf, page 4]" in context
    assert "Docker containers provide isolation." in context
def test_build_context_without_page_number():
    from technical_knowledge_assistant.rag.context_builder import build_context
    from technical_knowledge_assistant.retrieval.retriever import RetrievedChunk

    results = [
        RetrievedChunk(
            content="Python is a programming language.",
            document_name="python_guide.md",
            distance=0.12,
            page_number=None
        )
    ]

    context = build_context(results)

    assert "[Source 1: python_guide.md]" in context
    assert "page" not in context
    assert "Python is a programming language." in context
def test_rag_chain_propagates_groq_error():
    retriever = Mock()
    llm = Mock()

    retriever.retrieve.return_value = [
        RetrievedChunk(
            content="Docker packages applications.",
            document_name="docker.md",
            distance=0.1
        )
    ]

    llm.generate.side_effect = GroqClientError("Groq unavailable")

    chain = RAGChain(retriever=retriever, llm=llm)

    with pytest.raises(GroqClientError, match="Groq unavailable"):
        chain.answer("What is Docker?")