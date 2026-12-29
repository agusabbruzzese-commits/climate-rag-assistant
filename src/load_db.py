from pathlib import Path
import json
import psycopg
from config import DB_CONFIG


INPUT_FILE = Path("data/processed/embeddings.jsonl")


def load_embeddings() -> list[dict]:
    records = []

    with INPUT_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    return records


def insert_embeddings(records: list[dict]) -> None:

    insert_query = """
        INSERT INTO document_chunks
        (source, page, chunk_id, content, embedding)
        VALUES (%s, %s, %s, %s, %s::vector)
    """

    with psycopg.connect(**DB_CONFIG) as connection:

        with connection.cursor() as cursor:

            for index, record in enumerate(records, start=1):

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
                        embedding_string,
                    )
                )

                if index % 50 == 0:
                    print(f"Inserted {index}/{len(records)} records")

    print(f"Successfully inserted {len(records)} records.")


def main():

    print("Loading embeddings...")
    records = load_embeddings()

    print(f"Loaded {len(records)} records.")

    print("\nInserting records into PostgreSQL...")
    insert_embeddings(records)


if __name__ == "__main__":
    main()
