# Retrieval experiments

## Single-question diagnosis
Question: "What conditions might indicate substantial doubt about going concern?"
Goal: get AS2415 pages 3–4 (the list of conditions) into the top 4 chunks.

| Run | Change | Rank of p.3 | Best score | Result |
|---|---|---|---|---|
| 1 | Baseline: all-MiniLM-L6-v2, chunks 1000/150 (142 chunks) | 10 | distance 0.671 | List not retrieved; answer was vague |
| 2 | Smaller chunks: 500/100 | 10 | distance 0.634 | No improvement, so chunk size wasn't the cause |
| 3 | Embedding model: bge-small-en-v1.5 (back to 1000/150) | 8 | distance 0.407* | Partial improvement |
| 4 | + Cross-encoder reranker (ms-marco-MiniLM-L-6-v2), top 20 → 4 | **1** | rerank score 6.96 | Fixed: answer now lists concrete conditions |

*Distances can't be compared across embedding models; compare ranks only.

## Evaluation set: 19 questions, expected pages verified against source text

| Method | Standard@1 | Page hit@4 | MRR |
|---|---|---|---|
| bge-small-en-v1.5, vector only | 100% | 89% | 0.75 |
| bge-small-en-v1.5 + cross-encoder rerank | 100% | **100%** | **1.00** |

Key insight: Standard@1 was 100% for both methods, so the document-level metric
couldn't see the problem. Page-level metrics revealed it.

## Known limitations
- Lists that cross a page break are split into separate chunks (e.g. AS2415 p.4,
  the second half of the going-concern list, is still not retrieved).
- The eval set has saturated at 100%; harder questions are needed.
- Low-confidence threshold (reranker score < 0) is checked on only a few questions.