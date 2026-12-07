import os
import re
from pypdf import PdfReader
from langchain_core.documents import Document
import shutil
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

DATA_DIR = "data"

SIDEBAR_START = "General Auditing Standards"          # first line of the website menu
BREADCRUMB = "Home Oversight Standards Auditing Standards"
FOOTNOTE_MARKER = re.compile(r"^\[?\d+[A-Z]?\]?$")    # lines like 3, 3A, 20B, [39]


def clean_page(text):
    """Remove website clutter from one page.
    Returns (cleaned_text, reached_sidebar)."""
    kept_lines = []
    for line in text.replace("\xa0", " ").split("\n"):
        stripped = line.strip()
        if stripped.startswith(SIDEBAR_START):
            return "\n".join(kept_lines), True       # everything after this is menu/footer
        if stripped == BREADCRUMB:
            continue
        if stripped in ("", ",") or FOOTNOTE_MARKER.match(stripped):
            continue
        kept_lines.append(line.rstrip())
    return "\n".join(kept_lines), False


documents = []
for filename in sorted(os.listdir(DATA_DIR)):
    if not filename.endswith(".pdf"):
        continue

    standard = filename.split("_")[0]
    reader = PdfReader(os.path.join(DATA_DIR, filename))

    for i, pdf_page in enumerate(reader.pages):
        text, reached_sidebar = clean_page(pdf_page.extract_text() or "")
        if text.strip():
            documents.append(
                Document(
                    page_content=text,
                    metadata={"standard": standard, "source": filename, "page": i + 1},
                )
            )
        if reached_sidebar:
            break                                     # skip the remaining footer pages

    kept = sum(1 for d in documents if d.metadata["standard"] == standard)
    print(f"{standard}: kept {kept} of {len(reader.pages)} pages")

print(f"\nTotal clean pages: {len(documents)}")

DB_DIR = "chroma_db"
COLLECTION = "pcaob_standards"

# 1. Split the clean pages into overlapping chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
chunks = splitter.split_documents(documents)
print(f"\nCreated {len(chunks)} chunks")
for standard in ["AS1215", "AS2401", "AS2415"]:
    count = sum(1 for c in chunks if c.metadata["standard"] == standard)
    print(f"  {standard}: {count} chunks")

# 2. Delete the old database so re-running doesn't store every chunk twice
if os.path.exists(DB_DIR):
    shutil.rmtree(DB_DIR)

# 3. Embed every chunk and save to Chroma
print("\nEmbedding chunks (this can take a minute)...")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=DB_DIR,
    collection_name=COLLECTION,
)
print(f"Saved {len(chunks)} chunks to {DB_DIR}/")

# 4. Peek at one chunk to see exactly what the LLM will read later
sample = chunks[len(chunks) // 2]
print("\n--- Sample chunk ---")
print("Metadata:", sample.metadata)
print(sample.page_content)