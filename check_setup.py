import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_anthropic import ChatAnthropic

# 1. Is the API key loaded?
load_dotenv()
print("API key found:", bool(os.getenv("ANTHROPIC_API_KEY")))

# 2. Does the local embedding model work?
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vector = embeddings.embed_query("What is audit documentation?")
print("Embedding length:", len(vector))

# 3. Can we reach the LLM?
llm = ChatAnthropic(model="claude-haiku-4-5", max_tokens=50)
print("LLM says:", llm.invoke("Reply with exactly: setup works").content)

# 4. Are the PDFs there?
print("PDFs in data/:", [f for f in os.listdir("data") if f.endswith(".pdf")])