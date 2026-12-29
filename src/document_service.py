import pymupdf
import psycopg

from ingest import clean_text, split_into_chunks
from config import DB_CONFIG, ollama_client


MODEL = "bge-m3"
BATCH_SIZE = 16


def process_pdf_bytes(pdf_bytes: bytes, filename: str) -> list[dict]:
    """
    Extract text from an uploaded PDF and create chunks.
    """

    records = []

    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:

        for page_number, page in enumerate(document, start=1):

            text = clean_text(page.get_text("text"))

            if not text:
                continue

            chunks = split_into_chunks(text)

            for chunk_index, chunk in enumerate(chunks):

                records.append({
                    "source": filename,
                    "page": page_number,
                    "chunk_id": chunk_index,
                    "text": chunk
                })

    return records


def generate_embeddings(chunks: list[dict]) -> list[dict]:
    """
    Generate BGE-M3 embeddings in batches.
    """

    results = []

    for start in range(0, len(chunks), BATCH_SIZE):

        batch = chunks[start:start + BATCH_SIZE]

        texts = [item["text"] for item in batch]

        response = ollama_client.embed(
            model=MODEL,
            input=texts
        )

        embeddings = response["embeddings"]

        if len(embeddings) != len(batch):
            raise ValueError("Embedding count mismatch.")

        for chunk, embedding in zip(batch, embeddings):

            if len(embedding) != 1024:
                raise ValueError("Unexpected embedding dimension.")

            results.append({
                **chunk,
                "embedding": embedding
            })

        print(
            f"Embedded {min(start + BATCH_SIZE, len(chunks))}"
            f"/{len(chunks)} chunks"
        )

    return results


def insert_document(records: list[dict]) -> None:
    """
    Insert document chunks and embeddings into PostgreSQL.
    """

    insert_query = """
        INSERT INTO document_chunks
        (source, page, chunk_id, content, embedding)
        VALUES (%s, %s, %s, %s, %s::vector)
    """

    with psycopg.connect(**DB_CONFIG) as connection:

        with connection.cursor() as cursor:

            for record in records:

                embedding_string = (
                    "[" +
                    ",".join(str(value) for value in record["embedding"]) +
                    "]"
                )

                cursor.execute(
                    insert_query,
                    (
                        record["source"],
                        record["page"],
                        record["chunk_id"],
                        record["text"],
                        embedding_string
                    )
                )


def document_exists(filename: str) -> bool:
    """
    Check whether a document with this filename
    already exists in the database.
    """

    query = """
        SELECT EXISTS (
            SELECT 1
            FROM document_chunks
            WHERE source = %s
        )
    """

    with psycopg.connect(**DB_CONFIG) as connection:

        with connection.cursor() as cursor:

            cursor.execute(query, (filename,))

            return cursor.fetchone()[0]


def ingest_uploaded_pdf(pdf_bytes: bytes, filename: str) -> dict:
    """
    Complete upload -> extraction -> embeddings -> database pipeline.
    """

    if document_exists(filename):
        raise ValueError(
            f"{filename} already exists in the database."
        )

    chunks = process_pdf_bytes(pdf_bytes, filename)

    if not chunks:
        raise ValueError("No extractable text found in this PDF.")

    embeddings = generate_embeddings(chunks)

    insert_document(embeddings)

    return {
        "filename": filename,
        "chunks": len(chunks),
        "status": "success"
    }
