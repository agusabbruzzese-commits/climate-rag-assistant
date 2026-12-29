# RAG Evaluation — Baseline v1

**Date:** December 2026

**Dataset:** IEA — Batteries and Secure Energy Transitions

**Configuration:**
- Embedding model: BGE-M3
- Vector database: PostgreSQL + pgvector
- Generation model: Qwen 2.5 3B
- Top K: 3
- Evaluation questions: 3

## Retrieval metrics

| Metric | Score |
|---|---:|
| Average Recall@3 | 91.67% |
| Average Precision@3 | 77.78% |
| Mean Reciprocal Rank | 77.78% |

## Main observations

- General battery deployment barriers: strong retrieval.
- Mini-grid technical challenges: one expected relevant page not retrieved.
- Regulatory risks: relevant page retrieved at rank 3.
- Ground-truth relevance labels require further validation.

## Next improvements

1. Expand the evaluation dataset.
2. Validate relevant chunks and pages.
3. Improve retrieval ranking.
4. Evaluate answer faithfulness and citation accuracy.