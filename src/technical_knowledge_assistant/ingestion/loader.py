
from pathlib import Path
from pypdf import PdfReader


def validate_file(file_path: str) -> Path:
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if not path.is_file():
        raise ValueError(f"Path is not a file: {file_path}")

    return path


def load_pdf(file_path: str) -> str:
    path = validate_file(file_path)
    reader = PdfReader(path)

    pages_text = []

    for page in reader.pages:
        text = page.extract_text() or ""
        pages_text.append(text)

    return "\n".join(pages_text)


def load_text(file_path: str) -> str:
    path = validate_file(file_path)
    return path.read_text(encoding="utf-8")


def load_document(file_path: str) -> str:
    path = Path(file_path)
    extension = path.suffix.lower()

    if extension == ".pdf":
        return load_pdf(file_path)

    elif extension in [".txt", ".md"]:
        return load_text(file_path)

    else:
        raise ValueError(f"Unsupported file format: {extension}")
