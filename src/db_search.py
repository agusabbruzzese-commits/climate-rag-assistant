import psycopg
from config import DB_CONFIG, ollama_client

MODEL = "bge-m3"
TOP_K = 3

def embed_query(query: str) -> list[float]:
    """Convert the user's question into an embedding."""

    response = ollama_client.embed(
    model=MODEL,
    input=query
)

    return response["embeddings"][0]


def search_database(
    query_embedding: list[float],
    top_k: int = TOP_K
) -> list[dict]:

    embedding_string = (
        "[" +
        ",".join(str(value) for value in query_embedding) +
        "]"
    )

    sql_query = """
        SELECT
            source,
            page,
            chunk_id,
            content,
            1 - (embedding <=> %s::vector) AS similarity
        FROM document_chunks
        ORDER BY embedding <=> %s::vector
        LIMIT %s;
    """

    with psycopg.connect(**DB_CONFIG) as connection:
        with connection.cursor() as cursor:

            cursor.execute(
                sql_query,
                (embedding_string, embedding_string, top_k)
            )

            rows = cursor.fetchall()

    results = []

    for row in rows:
        results.append({
            "source": row[0],
            "page": row[1],
            "chunk_id": row[2],
            "text": row[3],
            "score": float(row[4])
        })

    return results


def main():

    print("\n=== POSTGRESQL SEMANTIC SEARCH ===\n")

    query = input("Enter your question: ").strip()

    if not query:
        raise ValueError("Query cannot be empty.")

    print("\nGenerating query embedding...")

    query_embedding = embed_query(query)

    print("Searching PostgreSQL...")

    results = search_database(query_embedding)

    for rank, result in enumerate(results, start=1):

        print(f"\n--- Result {rank} ---")
        print(f"Similarity: {result['score']:.4f}")
        print(f"Page: {result['page']}")
        print(f"Source: {result['source']}")
        print(f"Text: {result['text'][:700]}")


if __name__ == "__main__":
    main()
