from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = Chroma(persist_directory="chroma_db", embedding_function=embeddings,
            collection_name="pcaob_standards")

question = "What conditions might indicate substantial doubt about going concern?"

for rank, (doc, distance) in enumerate(db.similarity_search_with_score(question, k=10), start=1):
    marker = "  <-- the list we want" if doc.metadata["page"] in (3, 4) and doc.metadata["standard"] == "AS2415" else ""
    print(f"{rank:>2}. [{doc.metadata['standard']}, p. {doc.metadata['page']}] distance={distance:.3f}{marker}")
    print("     ", doc.page_content[:110].replace("\n", " "), "...")