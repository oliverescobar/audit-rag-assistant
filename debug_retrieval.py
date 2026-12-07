from sentence_transformers import CrossEncoder
from langchain_chroma import Chroma
from config import get_embeddings, DB_DIR, COLLECTION, RERANK_MODEL

db = Chroma(persist_directory=DB_DIR, embedding_function=get_embeddings(),
            collection_name=COLLECTION)
reranker = CrossEncoder(RERANK_MODEL)

question = "What conditions might indicate substantial doubt about going concern?"


def is_target(doc):
    return doc.metadata["standard"] == "AS2415" and doc.metadata["page"] in (3, 4)


# Stage 1: broad vector search for 20 candidates
candidates = db.similarity_search(question, k=20)

# Stage 2: the cross-encoder scores each (question, chunk) pair together
scores = reranker.predict([(question, doc.page_content) for doc in candidates])

# Pair each chunk with its score and its original rank, then sort best-first
ranked = sorted(
    zip(candidates, scores, range(1, len(candidates) + 1)),
    key=lambda item: item[1],
    reverse=True,
)

print("AFTER RERANKING (higher score = better):")
for new_rank, (doc, score, old_rank) in enumerate(ranked[:10], start=1):
    marker = "  <-- the list we want" if is_target(doc) else ""
    print(f"{new_rank:>2}. [{doc.metadata['standard']}, p. {doc.metadata['page']}] "
          f"score={score:.2f}  (was #{old_rank}){marker}")
    print("     ", doc.page_content[:100].replace("\n", " "), "...")