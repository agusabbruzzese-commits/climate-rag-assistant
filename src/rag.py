from db_search import embed_query, search_database
from config import ollama_client
import time

GENERATION_MODEL = "qwen2.5:3b"
TOP_K = 8



def build_context(results: list[dict]) -> str:

    context_parts = []

    for result in results:

        source_id = (
            f"{result['source']}, "
            f"page {result['page']}"
        )

        context_parts.append(
            f"""
<document_excerpt>
SOURCE_ID: {source_id}

CONTENT:
{result['text']}
</document_excerpt>
"""
        )

    return "\n".join(context_parts)


def generate_answer(query: str, context: str) -> str:



    system_prompt = """
You are a rigorous energy research assistant.

Answer using ONLY the supplied document excerpts.

CITATION RULES:
- Cite every factual paragraph.
- Use this exact format: (Source: filename, p. X).
- X must match the page number in SOURCE_ID.
- Never invent or change page numbers.
- Each citation must support the claim immediately before it.

CONTENT RULES:
- Distinguish general battery barriers from application-specific ones.
- Separate technical, regulatory and financial barriers.
- Preserve the distinction between EV batteries,
  stationary battery storage and energy access projects.
- Do not infer beyond the excerpts.
- If evidence is insufficient, say so.

FORMAT:
- Start with a short executive summary.
- Use clear categories.
- Keep the answer concise but complete.
"""

    user_prompt = f"""
CONTEXT:

{context}

QUESTION:

{query}

Answer using only the context above.
Include relevant page references.
"""

    response = ollama_client.chat(
        model=GENERATION_MODEL,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        options={
            "temperature": 0.1,
            "num_predict": 700
        }
    )

    return response.message.content

def run_rag(query: str) -> dict:

    query_embedding = embed_query(query)

    results = search_database(
        query_embedding=query_embedding,
        top_k=TOP_K
    )

    if not results:
        return {
            "question": query,
            "context": "",
            "answer": "",
            "results": []
        }

    context = build_context(results)

    answer = generate_answer(
        query=query,
        context=context
    )

    return {
        "question": query,
        "context": context,
        "answer": answer,
        "results": results
    }

def main():

    print("\n=== CLIMATE RAG ASSISTANT ===\n")

    query = input("Ask a question: ").strip()

    if not query:
        raise ValueError("Query cannot be empty.")

    # 1. Generate query embedding
    print("\nGenerating query embedding...")

    start = time.perf_counter()

    query_embedding = embed_query(query)

    embedding_time = time.perf_counter() - start

    print(f"Embedding time: {embedding_time:.2f}s")

    # 2. Retrieve relevant chunks from PostgreSQL
    print("\nRetrieving information from PostgreSQL...")

    start = time.perf_counter()

    results = search_database(
        query_embedding=query_embedding,
        top_k=TOP_K
    )

    retrieval_time = time.perf_counter() - start

    print(f"Retrieval time: {retrieval_time:.2f}s")

    if not results:
        print("No relevant documents found.")
        return

    # 3. Build context
    context = build_context(results)

    print(f"\nContext characters: {len(context)}")

    print("\n=== RETRIEVED CONTEXT ===")
    print(context)

    # 4. Generate answer
    print("\nGenerating answer with Qwen...")

    start = time.perf_counter()

    answer = generate_answer(
        query=query,
        context=context
    )

    generation_time = time.perf_counter() - start

    # 5. Display answer
    print("\n" + "=" * 60)
    print("ANSWER")
    print("=" * 60)

    print(answer)

    # 6. Display sources
    print("\n" + "=" * 60)
    print("SOURCES")
    print("=" * 60)

    for result in results:
        print(
            f"Page {result['page']} | "
            f"Similarity: {result['score']:.4f}"
        )

    # 7. Performance metrics
    print("\n" + "=" * 60)
    print("PERFORMANCE METRICS")
    print("=" * 60)

    print(f"Embedding time:  {embedding_time:.2f}s")
    print(f"Retrieval time:  {retrieval_time:.2f}s")
    print(f"Generation time: {generation_time:.2f}s")

    total_time = (
        embedding_time +
        retrieval_time +
        generation_time
    )

    print(f"Total time:      {total_time:.2f}s")

if __name__ == "__main__":
    main()
