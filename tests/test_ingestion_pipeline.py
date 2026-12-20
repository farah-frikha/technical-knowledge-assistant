from technical_knowledge_assistant.ingestion.pipeline import ingest_document
import uuid


def test_ingest_document(tmp_path ,cleanup_test_documents):
    unique_id = uuid.uuid4()

    content = (
        f"Docker containers provide application isolation. "
        f"Test identifier: {unique_id}"
    )

    file_path = tmp_path / "pytest_sample.txt"
    file_path.write_text(content, encoding="utf-8")

    first_count = ingest_document(str(file_path))
    second_count = ingest_document(str(file_path))

    assert first_count > 0
    assert second_count == 0



def test_ignore_same_content_with_different_names(tmp_path, cleanup_test_documents):
    unique_id = uuid.uuid4()

    content = (
        f"Docker provides application isolation. "
        f"Test identifier: {unique_id}"
    )

    file1 = tmp_path / "pytest_docker_guide.md"
    file2 = tmp_path / "pytest_docker_notes.md"

    file1.write_text(content, encoding="utf-8")
    file2.write_text(content, encoding="utf-8")

    first_count = ingest_document(str(file1))
    second_count = ingest_document(str(file2))

    assert first_count > 0
    assert second_count == 0