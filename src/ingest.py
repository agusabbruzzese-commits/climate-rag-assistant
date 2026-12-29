
from pathlib import Path
import json
import pymupdf
import re

# 1. Configuration
RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200

def clean_text(text: str) -> str:
    """
    Remove recurring editorial noise from extracted PDF text.
    """

    # Remove recurring IEA copyright footer
    text = re.sub(
        r"IEA\. CC BY 4\.0\.",
        "",
        text
    )

    # Normalize multiple spaces
    text = re.sub(r"[ \t]+", " ", text)

    # Normalize excessive line breaks
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# 2. Extract text from PDF
def extract_pages(pdf_path: Path) -> list[dict]:

    pages = []

    with pymupdf.open(pdf_path) as document:

        for page_number, page in enumerate(document, start=1):

            text = clean_text(page.get_text("text"))

            if text:
                pages.append({
                    "source": pdf_path.name,
                    "page": page_number,
                    "text": text
                })

    return pages


# 3. Split text into chunks
def split_into_chunks(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP
) -> list[str]:

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    chunks = []
    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - overlap

    return chunks


# 4. Process a complete PDF
def process_pdf(pdf_path: Path) -> list[dict]:

    pages = extract_pages(pdf_path)

    records = []

    for page in pages:

        chunks = split_into_chunks(page["text"])

        for chunk_index, chunk in enumerate(chunks):

            records.append({
                "source": page["source"],
                "page": page["page"],
                "chunk_id": chunk_index,
                "text": chunk
            })

    return records


# 5. Save chunks as JSONL
def save_chunks(records: list[dict], output_path: Path):

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:

        for record in records:

            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )


# 6. Main execution
def main():

    pdf_files = list(RAW_DIR.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError("No PDF found in data/raw/")

    all_records = []

    for pdf_path in pdf_files:

        records = process_pdf(pdf_path)

        all_records.extend(records)

        print(f"Processed: {pdf_path.name}")
        print(f"Chunks: {len(records)}")

    output_path = PROCESSED_DIR / "chunks.jsonl"

    save_chunks(all_records, output_path)

    print("\nPipeline completed!")
    print(f"Total chunks: {len(all_records)}")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
