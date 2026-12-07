from sentence_transformers import CrossEncoder
from langchain_chroma import Chroma
from config import get_embeddings, DB_DIR, COLLECTION, RERANK_MODEL
from eval_questions import EVAL_SET

K = 4        # how many chunks the LLM receives
POOL = 20    # how many candidates the reranker reorders

db = Chroma(persist_directory=DB_DIR, embedding_function=get_embeddings(),
            collection_name=COLLECTION)
reranker = CrossEncoder(RERANK_MODEL)


def rerank(question, pool):
    scores = reranker.predict([(question, d.page_content) for d in pool])
    return [d for d, s in sorted(zip(pool, scores), key=lambda x: x[1], reverse=True)]


def first_relevant_rank(docs, item):
    """Rank (1 = best) of the first chunk from a correct page, or None if not found."""
    for rank, d in enumerate(docs, start=1):
        if d.metadata["standard"] == item["standard"] and d.metadata["page"] in item["pages"]:
            return rank
    return None


methods = {"Vector only": [], "Vector + rerank": []}

print(f"{'Question':<62} {'Vector':>7} {'Rerank':>7}")
print("-" * 78)
for item in EVAL_SET:
    pool = db.similarity_search(item["question"], k=POOL)
    ranked = rerank(item["question"], pool)

    row = []
    for name, docs in (("Vector only", pool), ("Vector + rerank", ranked)):
        rank = first_relevant_rank(docs, item)
        methods[name].append({
            "standard_ok": docs[0].metadata["standard"] == item["standard"],
            "rank": rank,
        })
        row.append(str(rank) if rank else "miss")
    print(f"{item['question'][:60]:<62} {row[0]:>7} {row[1]:>7}")

print("\nSUMMARY")
n = len(EVAL_SET)
for name, rows in methods.items():
    std_at_1 = sum(r["standard_ok"] for r in rows) / n
    page_hit = sum(1 for r in rows if r["rank"] and r["rank"] <= K) / n
    mrr = sum(1 / r["rank"] for r in rows if r["rank"]) / n
    print(f"{name:<16}  Standard@1: {std_at_1:.0%}   Page hit@{K}: {page_hit:.0%}   MRR: {mrr:.2f}")