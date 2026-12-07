from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from sentence_transformers import CrossEncoder
from config import get_embeddings, DB_DIR, COLLECTION, RERANK_MODEL

load_dotenv()

# --- Set up the three pieces: embeddings, database, LLM ---
from config import get_embeddings, DB_DIR, COLLECTION
embeddings = get_embeddings()
db = Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings,
    collection_name="pcaob_standards",
)
llm = ChatAnthropic(model="claude-haiku-4-5", temperature=0, max_tokens=600)
reranker = CrossEncoder(RERANK_MODEL)

# --- The prompt: the rules the model must follow ---
PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You answer questions about PCAOB auditing standards.\n"
     "Rules:\n"
     "1. Use ONLY the sources below. Do not use outside knowledge.\n"
     "2. After each claim, cite its source label in brackets, like [AS1215, p. 8].\n"
     "3. If the sources do not contain the answer, reply exactly: "
     "\"I don't know based on the provided standards.\"\n"
     "4. Be concise: a short paragraph or a few bullet points.\n\n"
     "Sources:\n{context}"),
    ("human", "{question}"),
])


def format_sources(docs):
    """Label each chunk so the model can cite it."""
    return "\n\n".join(
        f"[{d.metadata['standard']}, p. {d.metadata['page']}]\n{d.page_content}"
        for d in docs
    )


def answer(question, k=4, candidates=20):
    """Retrieve broadly, rerank precisely, then ask the LLM."""
    # 1. Retrieve: broad vector search
    pool = db.similarity_search(question, k=candidates)

    # 2. Rerank: score each (question, chunk) pair and keep the best k
    scores = reranker.predict([(question, doc.page_content) for doc in pool])
    ranked = sorted(zip(pool, scores), key=lambda item: item[1], reverse=True)
    docs = []
    for doc, score in ranked[:k]:
        doc.metadata["rerank_score"] = float(score)
        docs.append(doc)

    # 3. Augment + Generate
    messages = PROMPT.format_messages(context=format_sources(docs), question=question)
    response = llm.invoke(messages)
    return response.content, docs


if __name__ == "__main__":
    questions = [
        "What conditions might indicate substantial doubt about going concern?",   # normal
        "What is the capital of France?",                                         # off-topic
        "What are the rules on auditor independence?",                            # not in our 3 standards
    ]

    for question in questions:
        text, docs = answer(question)
        print("=" * 70)
        print(f"QUESTION: {question}\n")
        print(f"ANSWER:\n{text}\n")
        print("SOURCES RETRIEVED:",
              ", ".join(f"[{d.metadata['standard']}, p. {d.metadata['page']}]" for d in docs))