
import ollama
import json
from rag import run_rag


# ------------------------------------------
# 1. EVALUATION DATASET
# ------------------------------------------

EVALUATION_DATASET = [
    {
        "question": "What are the main barriers to battery deployment?"
    },
    {
        "question": "What are the main technical challenges of batteries in mini-grids?"
    },
    {
        "question": "What are the regulatory risks for battery storage investments?"
    }
]


# ------------------------------------------
# 2. FAITHFULNESS EVALUATION
# ------------------------------------------

def evaluate_faithfulness(
    question: str,
    context: str,
    answer: str
) -> dict:

    system_prompt = """
You are a strict factuality evaluator.

Evaluate each factual claim in the answer
against the supplied context.

Rules:
- Use ONLY the supplied context.
- Split compound claims into separate claims.
- supported: fully supported by context.
- partially_supported: only partly supported.
- unsupported: not supported by context.
- Do not use external knowledge.
- Do not confuse plausibility with evidence.
- Identify the exact SOURCE_ID supporting each claim.
- Never invent source references.
- Keep evidence short (maximum 20 words).

Return valid JSON only:

{
  "claims": [
    {
      "claim": "Short factual claim",
      "verdict": "supported",
      "evidence": "Short supporting excerpt",
      "source": "Exact SOURCE_ID"
    }
  ]
}

Every claim must contain all four fields.
"""

    user_prompt = f"""
QUESTION:
{question}

CONTEXT:
{context}

GENERATED ANSWER:
{answer}

Evaluate every factual claim in the answer.
Return only the JSON object.
"""

    response = ollama.chat(
        model="qwen2.5:3b",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        format="json",
        options={
            "temperature": 0,
            "num_predict": 1200
        }
    )

    try:
        return json.loads(response.message.content)

    except json.JSONDecodeError as error:
        print("\nERROR: The evaluator returned invalid JSON.")
        print(response.message.content)

        raise ValueError(
            "Faithfulness evaluation failed. "
            "The JSON response was incomplete or malformed."
        ) from error


# ------------------------------------------
# 3. CALCULATE FAITHFULNESS SCORE
# ------------------------------------------

def calculate_faithfulness(evaluation: dict) -> float:

    claims = evaluation.get("claims", [])

    if not claims:
        return 0.0

    scores = {
        "supported": 1.0,
        "partially_supported": 0.5,
        "unsupported": 0.0
    }

    total_score = sum(
        scores.get(claim.get("verdict"), 0.0)
        for claim in claims
    )

    return total_score / len(claims)


# ------------------------------------------
# 4. VALIDATE CITED SOURCE
# ------------------------------------------

def validate_source_exists(source, retrieved_results):
    """
    Checks whether the cited document and page
    exist among the retrieved RAG results.
    """

    if not source:
        return False

    source = source.strip()

    for result in retrieved_results:

        expected_source = (
            f"SOURCE_ID: {result['source']}, "
            f"page {result['page']}"
        )

        if source == expected_source:
            return True

    return False


# ------------------------------------------
# 5. MAIN EVALUATION PIPELINE
# ------------------------------------------

def main():

    print("\n=== RAG GENERATION EVALUATION ===\n")

    for item in EVALUATION_DATASET:

        question = item["question"]

        print(f"\nQuestion: {question}")

        # Step 1: Run the RAG pipeline
        result = run_rag(question)

        print("\nGenerated answer:")
        print(result["answer"])

        # Step 2: Evaluate faithfulness
        print("\nEvaluating faithfulness...")

        evaluation = evaluate_faithfulness(
            question=question,
            context=result["context"],
            answer=result["answer"]
        )

        faithfulness_score = calculate_faithfulness(
            evaluation
        )

        # Step 3: Display and validate each claim
        print("\nClaim-level evaluation:")

        for claim in evaluation["claims"]:

            print(
                f"\nClaim: {claim.get('claim', 'Missing claim')}"
            )

            print(
                f"Verdict: {claim.get('verdict', 'Missing verdict')}"
            )

            print(
                f"Evidence: {claim.get('evidence', 'Not provided')}"
            )

            print(
                f"Source: {claim.get('source', 'Not provided')}"
            )

            # Validate source against retrieved documents
            source_valid = validate_source_exists(
                claim.get("source"),
                result["results"]
            )

            print(
                f"Source exists in retrieved context: {source_valid}"
            )

        # Step 4: Display faithfulness score
        print(
            f"\nFaithfulness Score: {faithfulness_score:.2%}"
        )

        # Step 5: Display retrieved pages
        print("\nRetrieved pages:")

        for document in result["results"]:

            print(
                f"Page {document['page']} | "
                f"Similarity: {document['score']:.4f}"
            )

        print("-" * 60)


# ------------------------------------------
# 6. RUN SCRIPT
# ------------------------------------------

if __name__ == "__main__":
    main()
