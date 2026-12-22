
from functools import lru_cache
from transformers import AutoTokenizer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_NAME)


def split_text(
    text: str,
    chunk_size: int = 200,
    overlap: int = 30
) -> list[str]:

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between 0 and chunk_size")

    if not text.strip():
        return []

    tokenizer = get_tokenizer()

    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True
    )

    offsets = encoded["offset_mapping"]

    chunks = []
    start = 0

    while start < len(offsets):
        end = min(start + chunk_size, len(offsets))

        start_char = offsets[start][0]
        end_char = offsets[end - 1][1]

        chunk_text = text[start_char:end_char].strip()
        chunks.append(chunk_text)

        if end >= len(offsets):
            break

        start += chunk_size - overlap

    return chunks
def split_pages(
    pages: list[tuple[str, int | None]],
    chunk_size: int = 200,
    overlap: int = 30
) -> list[tuple[str, int | None]]:

    chunks_with_pages = []

    for page_content, page_number in pages:
        chunks = split_text(
            page_content,
            chunk_size=chunk_size,
            overlap=overlap
        )

        for chunk in chunks:
            chunks_with_pages.append((chunk, page_number))

    return chunks_with_pages