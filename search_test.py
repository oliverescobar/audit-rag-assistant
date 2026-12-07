from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# Open the saved database (same model and collection name as ingest.py)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings,
    collection_name="pcaob_standards",
)

# Each question paired with the standard that SHOULD answer it
tests = [
    ("How long must audit documentation be retained?", "AS1215"),
    ("What are examples of fraud risk factors?", "AS2401"),
    ("What conditions raise substantial doubt about going concern?", "AS2415"),
    ("What should the auditor do about journal entries and management override?", "AS2401"),
]

hits = 0
for question, expected in tests:
    results = db.similarity_search_with_score(question, k=3)
    top_standard = results[0][0].metadata["standard"]
    correct = top_standard == expected
    hits += correct

    print(f"\n=== {question} ===")
    print(f"Expected {expected} | Top result {top_standard} | {'✓' if correct else '✗'}")
    for doc, distance in results:
        print(f"  [{doc.metadata['standard']}, page {doc.metadata['page']}] distance={distance:.3f}")
        print("    ", doc.page_content[:150].replace("\n", " "), "...")

print(f"\nTop-1 hit rate: {hits}/{len(tests)}")