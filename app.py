import streamlit as st
from rag import answer

LOW_CONFIDENCE = 0.0   # reranker scores below this mean a weak match

EXAMPLES = [
    "How long must audit documentation be retained?",
    "What three conditions are generally present when fraud occurs?",
    "What conditions might indicate substantial doubt about going concern?",
]

st.set_page_config(page_title="Audit Standards Assistant", page_icon="📘")

# ---------- Sidebar ----------
with st.sidebar:
    st.header("How it works")
    st.markdown(
        "1. **Retrieve:** finds the 20 most similar passages "
        "(bge-small embeddings in a Chroma vector database)\n"
        "2. **Rerank:** a cross-encoder scores each passage against "
        "your question and keeps the best 4\n"
        "3. **Generate:** Claude answers using *only* those passages "
        "and cites the standard and page"
    )
    st.header("Evaluation")
    st.markdown(
        "On a 19-question test set, reranking raised page-level "
        "retrieval accuracy from **89% to 100%** and MRR from "
        "**0.75 to 1.00**."
    )
    st.caption("Sources: PCAOB AS 1215, AS 2401, AS 2415")

# ---------- Main page ----------
st.title("📘 Audit Standards Assistant")
st.caption(
    "Ask questions about PCAOB auditing standards. "
    "Every answer cites the standard and page it came from."
)

if "question" not in st.session_state:
    st.session_state.question = ""

st.write("Try an example:")
for example in EXAMPLES:
    if st.button(example):
        st.session_state.question = example
        st.session_state.run_now = True

question = st.text_input(
    "Your question",
    key="question",
    placeholder="e.g. How long must audit documentation be retained?",
)

ask_clicked = st.button("Ask", type="primary")
run_now = st.session_state.pop("run_now", False)

if (ask_clicked or run_now) and question.strip():
    with st.spinner("Searching the standards..."):
        text, docs = answer(question)

    top_score = docs[0].metadata.get("rerank_score", 0)
    if top_score < LOW_CONFIDENCE:
        st.warning(
            "Low confidence: none of the retrieved passages closely match "
            "your question. It may not be covered by these three standards."
        )

    st.subheader("Answer")
    st.markdown(text)

    st.subheader("Sources")
    for i, d in enumerate(docs, start=1):
        score = d.metadata.get("rerank_score", 0)
        with st.expander(
            f"{i}. {d.metadata['standard']}, page {d.metadata['page']} "
            f"(relevance {score:.1f})"
        ):
            st.text(d.page_content)