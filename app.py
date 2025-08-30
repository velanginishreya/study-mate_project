import io, json
import pandas as pd
import streamlit as st
from pypdf import PdfReader

from retrieval import VectorIndex
from llm_hf import chat as llm_chat

st.set_page_config(page_title="StudyMate (Hugging Face)", page_icon="📚", layout="wide")
st.title("📚 StudyMate — Colab + Hugging Face Inference API")

# State
if "index" not in st.session_state:
    st.session_state.index = None
if "docs" not in st.session_state:
    st.session_state.docs = {}

# Sidebar
with st.sidebar:
    st.header("Upload PDFs")
    files = st.file_uploader("Select one or more PDFs", type=["pdf"], accept_multiple_files=True)
    if files:
        for f in files:
            raw = f.read()
            reader = PdfReader(io.BytesIO(raw))
            pages = []
            for i, p in enumerate(reader.pages, start=1):
                t = p.extract_text() or ""
                pages.append(t)
            st.session_state.docs[f.name] = "\n".join(pages)
        st.success(f"Loaded {len(files)} file(s).")

    if st.button("Build / Rebuild Index", type="primary"):
        if not st.session_state.docs:
            st.warning("Upload PDFs first.")
        else:
            idx = VectorIndex()
            for name, text in st.session_state.docs.items():
                idx.add_document(name, text)
            st.session_state.index = idx
            st.success("Index ready!")

tab_search, tab_chat, tab_quiz, tab_sum = st.tabs(["🔎 Search", "💬 Chat", "📝 Quiz", "🧾 Summarize"])

# Search tab
with tab_search:
    st.subheader("Semantic search")
    q = st.text_input("Query (no LLM here):")
    if st.button("Search"):
        if st.session_state.index is None:
            st.error("Build the index first.")
        else:
            hits = st.session_state.index.search(q, k=5)
            for i, h in enumerate(hits, start=1):
                st.markdown(f"**{i}. {h['source']}** (score={h['score']:.3f})")
                st.write(h["text"][:500] + ("..." if len(h["text"]) > 500 else ""))
                st.divider()

# Chat tab
with tab_chat:
    st.subheader("Ask questions about your PDFs")
    user_q = st.text_input("Your question:")
    if st.button("Answer from PDFs"):
        if st.session_state.index is None:
            st.error("Build the index first.")
        elif not user_q:
            st.warning("Type a question.")
        else:
            hits = st.session_state.index.search(user_q, k=5)
            context = "\n\n".join([f"[{h['source']}] {h['text']}" for h in hits])
            system = "You are StudyMate. Answer ONLY from the provided context. If answer not found, say you don't know."
            user = f"Question: {user_q}\n\nContext:\n{context}"
            answer = llm_chat([
                {"role": "system", "content": system},
                {"role": "user", "content": user}
            ])
            st.markdown("### Answer")
            st.write(answer)

# Quiz tab
with tab_quiz:
    st.subheader("Generate practice questions")
    num_q = st.slider("Number of questions", 3, 20, 5)
    if st.button("Generate quiz"):
        material = "\n\n".join(st.session_state.docs.values())[:20000]
        system = "Create study questions strictly from provided material. Return JSON: { 'items': [ { 'question':..., 'answer':... } ] }"
        user = f"Create {num_q} questions.\n\nMaterial:\n{material}"
        raw = llm_chat([
            {"role": "system", "content": system},
            {"role": "user", "content": user}
        ])
        try:
            data = json.loads(raw)
            items = data.get("items", [])
            df = pd.DataFrame(items)
            st.dataframe(df)
        except Exception:
            st.code(raw)

# Summarize tab
with tab_sum:
    st.subheader("Summarize your PDFs")
    if st.button("Summarize PDFs"):
        combined = "\n\n".join(st.session_state.docs.values())[:24000]
        system = "Summarize the material into concise notes."
        user = f"Summarize this:\n\n{combined}"
        out = llm_chat([
            {"role": "system", "content": system},
            {"role": "user", "content": user}
        ])
        st.write(out)
