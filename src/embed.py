
from pathlib import Path
import json
import ollama


# ============================================================
# 1. CONFIGURATION
# ============================================================

INPUT_FILE = Path("data/processed/chunks.jsonl")
OUTPUT_FILE = Path("data/processed/embeddings.jsonl")

MODEL = "bge-m3"
BATCH_SIZE = 16


# ============================================================
# 2. LOAD CHUNKS
# ============================================================

def load_chunks() -> list[dict]:
    """
    Load processed chunks from a JSONL file.
    Each line represents one chunk with its metadata.
    """

    chunks = []

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    with INPUT_FILE.open("r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                chunk = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number}"
                ) from error

            if not chunk.get("text"):
                continue

            chunks.append(chunk)

    return chunks


# ============================================================
# 3. GENERATE EMBEDDINGS
# ============================================================

def generate_embeddings(chunks: list[dict]) -> list[dict]:
    """
    Generate embeddings for all chunks using Ollama.
    Processes chunks in batches to reduce API calls.
    """

    results = []

    total_chunks = len(chunks)

    for start in range(0, total_chunks, BATCH_SIZE):

        # Select current batch
        batch = chunks[start:start + BATCH_SIZE]

        # Extract text from each chunk
        texts = [item["text"] for item in batch]

        # Generate embeddings using BGE-M3
        response = ollama.embed(
            model=MODEL,
            input=texts
        )

        embeddings = response["embeddings"]

        # Validate number of returned embeddings
        if len(embeddings) != len(batch):
            raise ValueError(
                f"Expected {len(batch)} embeddings, "
                f"received {len(embeddings)}"
            )

        # Validate vector dimensions
        for chunk, embedding in zip(batch, embeddings):

            if len(embedding) != 1024:
                raise ValueError(
                    f"Unexpected embedding dimension: "
                    f"{len(embedding)}"
                )

            results.append({
                **chunk,
                "embedding": embedding
            })

        # Progress information
        processed = min(start + BATCH_SIZE, total_chunks)

        print(
            f"Processed {processed} / {total_chunks} chunks"
        )

    return results


# ============================================================
# 4. SAVE EMBEDDINGS
# ============================================================

def save_embeddings(records: list[dict]) -> None:
    """
    Save chunks and their embeddings in JSONL format.
    """

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:

        for record in records:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

    print(f"Saved embeddings to: {OUTPUT_FILE}")


# ============================================================
# 5. MAIN EXECUTION
# ============================================================

def main():

    print("\n=== EMBEDDING PIPELINE ===\n")

    # Step 1: Load chunks
    print("Loading chunks...")

    chunks = load_chunks()

    print(f"Loaded {len(chunks)} chunks.")

    if not chunks:
        raise ValueError("No valid chunks found.")

    # Step 2: Generate embeddings
    print("\nGenerating embeddings...")

    records = generate_embeddings(chunks)

    # Step 3: Validate final output
    if len(records) != len(chunks):
        raise ValueError(
            f"Expected {len(chunks)} records, "
            f"received {len(records)}"
        )

    # Step 4: Save results
    print("\nSaving embeddings...")

    save_embeddings(records)

    # Step 5: Final summary
    print("\n=== PIPELINE COMPLETED ===")

    print(f"Total chunks: {len(chunks)}")
    print(f"Total embeddings: {len(records)}")
    print("Embedding dimensions: 1024")


if __name__ == "__main__":
    main()

from pathlib import Path
import json
import ollama


# ============================================================
# 1. CONFIGURATION
# ============================================================

INPUT_FILE = Path("data/processed/chunks.jsonl")
OUTPUT_FILE = Path("data/processed/embeddings.jsonl")

MODEL = "bge-m3"
BATCH_SIZE = 16


# ============================================================
# 2. LOAD CHUNKS
# ============================================================

def load_chunks() -> list[dict]:
    """
    Load processed chunks from a JSONL file.
    Each line represents one chunk with its metadata.
    """

    chunks = []

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    with INPUT_FILE.open("r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                chunk = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number}"
                ) from error

            if not chunk.get("text"):
                continue

            chunks.append(chunk)

    return chunks


# ============================================================
# 3. GENERATE EMBEDDINGS
# ============================================================

def generate_embeddings(chunks: list[dict]) -> list[dict]:
    """
    Generate embeddings for all chunks using Ollama.
    Processes chunks in batches to reduce API calls.
    """

    results = []

    total_chunks = len(chunks)

    for start in range(0, total_chunks, BATCH_SIZE):

        # Select current batch
        batch = chunks[start:start + BATCH_SIZE]

        # Extract text from each chunk
        texts = [item["text"] for item in batch]

        # Generate embeddings using BGE-M3
        response = ollama.embed(
            model=MODEL,
            input=texts
        )

        embeddings = response["embeddings"]

        # Validate number of returned embeddings
        if len(embeddings) != len(batch):
            raise ValueError(
                f"Expected {len(batch)} embeddings, "
                f"received {len(embeddings)}"
            )

        # Validate vector dimensions
        for chunk, embedding in zip(batch, embeddings):

            if len(embedding) != 1024:
                raise ValueError(
                    f"Unexpected embedding dimension: "
                    f"{len(embedding)}"
                )

            results.append({
                **chunk,
                "embedding": embedding
            })

        # Progress information
        processed = min(start + BATCH_SIZE, total_chunks)

        print(
            f"Processed {processed} / {total_chunks} chunks"
        )

    return results


# ============================================================
# 4. SAVE EMBEDDINGS
# ============================================================

def save_embeddings(records: list[dict]) -> None:
    """
    Save chunks and their embeddings in JSONL format.
    """

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:

        for record in records:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

    print(f"Saved embeddings to: {OUTPUT_FILE}")


# ============================================================
# 5. MAIN EXECUTION
# ============================================================

def main():

    print("\n=== EMBEDDING PIPELINE ===\n")

    # Step 1: Load chunks
    print("Loading chunks...")

    chunks = load_chunks()

    print(f"Loaded {len(chunks)} chunks.")

    if not chunks:
        raise ValueError("No valid chunks found.")

    # Step 2: Generate embeddings
    print("\nGenerating embeddings...")

    records = generate_embeddings(chunks)

    # Step 3: Validate final output
    if len(records) != len(chunks):
        raise ValueError(
            f"Expected {len(chunks)} records, "
            f"received {len(records)}"
        )

    # Step 4: Save results
    print("\nSaving embeddings...")

    save_embeddings(records)

    # Step 5: Final summary
    print("\n=== PIPELINE COMPLETED ===")

    print(f"Total chunks: {len(chunks)}")
    print(f"Total embeddings: {len(records)}")
    print("Embedding dimensions: 1024")


if __name__ == "__main__":
    main()
