EVALUATION_DATASET = [
    {
        "question": "What are the main barriers to battery deployment?",
        "expected_pages": [45, 112, 133]
    },
    {
    "question": "What are the main technical challenges of batteries in mini-grids?",
    "expected_pages": [45, 109, 110, 133]
},
    {
        "question": "What are the regulatory risks for battery storage investments?",
        "expected_pages": [112]
    }
]


from db_search import embed_query, search_database

def calculate_recall_at_k(
    retrieved_pages: list[int],
    expected_pages: list[int]
) -> float:

    expected = set(expected_pages)
    retrieved = set(retrieved_pages)

    relevant_retrieved = expected.intersection(retrieved)

    return len(relevant_retrieved) / len(expected)

def calculate_precision_at_k(
    retrieved_pages: list[int],
    expected_pages: list[int]
) -> float:

    expected = set(expected_pages)
    retrieved = set(retrieved_pages)

    relevant_retrieved = expected.intersection(retrieved)

    if not retrieved:
        return 0.0

    return len(relevant_retrieved) / len(retrieved)

def calculate_reciprocal_rank(
    retrieved_pages: list[int],
    expected_pages: list[int]
) -> float:

    expected = set(expected_pages)

    for rank, page in enumerate(retrieved_pages, start=1):
        if page in expected:
            return 1 / rank

    return 0.0

def main():

    top_k = 3
    total_recall = 0
    total_precision = 0
    total_mrr = 0

    print("\n=== RAG RETRIEVAL EVALUATION ===\n")

    for item in EVALUATION_DATASET:

        question = item["question"]
        expected_pages = item["expected_pages"]

        query_embedding = embed_query(question)

        results = search_database(
            query_embedding=query_embedding,
            top_k=top_k
        )

        retrieved_pages = [
            result["page"] for result in results
        ]

        recall = calculate_recall_at_k(
            retrieved_pages,
            expected_pages
        )

        precision = calculate_precision_at_k(
            retrieved_pages,
            expected_pages
        )

        reciprocal_rank = calculate_reciprocal_rank(
            retrieved_pages,
            expected_pages
        )

        total_recall += recall
        total_precision += precision
        total_mrr += reciprocal_rank

        print(f"Question: {question}")
        print(f"Expected pages: {expected_pages}")
        print(f"Retrieved pages: {retrieved_pages}")
        print(f"Recall@{top_k}: {recall:.2%}")
        print(f"Precision@{top_k}: {precision:.2%}")
        print(f"Reciprocal Rank: {reciprocal_rank:.2%}")
        print("-" * 50)

    average_recall = total_recall / len(EVALUATION_DATASET)

    print(f"\nAverage Recall@{top_k}: {average_recall:.2%}")

    average_precision = total_precision / len(EVALUATION_DATASET)

    print(f"Average Precision@{top_k}: {average_precision:.2%}")

    average_mrr = total_mrr / len(EVALUATION_DATASET)

    print(f"Mean Reciprocal Rank: {average_mrr:.2%}")


if __name__ == "__main__":
    main()