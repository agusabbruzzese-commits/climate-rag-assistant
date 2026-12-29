from pathlib import Path
import json
import math
import ollama


# ============================================================
# 1. CONFIGURATION
# ============================================================

EMBEDDINGS_FILE = Path("data/processed/embeddings.jsonl")

MODEL = "bge-m3"
TOP_K = 5


# ============================================================
# 2. LOAD EMBEDDINGS
# ============================================================

def load_embeddings() -> list[dict]:
    """
    Load chunks and their embeddings from JSONL.
    """

    records = []

    with EMBEDDINGS_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            records.append(json.loads(line))

    return records


# ============================================================
# 3. GENERATE QUERY EMBEDDING
# ============================================================

def embed_query(query: str) -> list[float]:
    """
    Convert the user query into a vector using BGE-M3.
    """

    response = ollama.embed(
        model=MODEL,
        input=query
    )

    return response["embeddings"][0]


# ============================================================
# 4. COSINE SIMILARITY
# ============================================================

def cosine_similarity(
    vector_a: list[float],
    vector_b: list[float]
) -> float:
    """
    Calculate cosine similarity between two vectors.
    """

    if len(vector_a) != len(vector_b):
        raise ValueError("Vectors must have the same dimensions.")

    dot_product = sum(
        a * b for a, b in zip(vector_a, vector_b)
    )

    norm_a = math.sqrt(sum(a * a for a in vector_a))
    norm_b = math.sqrt(sum(b * b for b in vector_b))

    if norm_a == 0 or norm_b == 0:
        raise ValueError("Cannot compare zero vectors.")

    return dot_product / (norm_a * norm_b)


# ============================================================
# 5. RETRIEVE MOST RELEVANT CHUNKS
# ============================================================

def retrieve(
    query: str,
    records: list[dict],
    top_k: int = TOP_K
) -> list[dict]:
    """
    Retrieve the top-k most relevant chunks for a query.
    """

    query_embedding = embed_query(query)

    scored_records = []

    for record in records:

        score = cosine_similarity(
            query_embedding,
            record["embedding"]
        )

        scored_records.append({
            **record,
            "score": score
        })

    # Sort by similarity score, highest first
    scored_records.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return scored_records[:top_k]


# ============================================================
# 6. MAIN EXECUTION
# ============================================================

def main():

    print("\n=== SEMANTIC SEARCH ===\n")

    records = load_embeddings()

    print(f"Loaded {len(records)} embeddings.")

    query = input("\nEnter your question: ").strip()

    if not query:
        raise ValueError("Query cannot be empty.")

    results = retrieve(query, records)

    print(f"\nTop {len(results)} results:\n")

    for rank, result in enumerate(results, start=1):

        print(f"--- Result {rank} ---")
        print(f"Similarity: {result['score']:.4f}")
        print(f"Page: {result['page']}")
        print(f"Source: {result['source']}")
        print(f"Text: {result['text'][:700]}")
        print()


if __name__ == "__main__":
    main()
