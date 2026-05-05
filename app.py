import streamlit as st
import os
from rag_pipeline import load_pdf, split_text, create_vectorstore, build_qa_chain

# ── Page Config ───────────────────────────────────────────
st.set_page_config(
    page_title="PDF Q&A System",
    page_icon="📄",
    layout="centered"
)

# ── Title ─────────────────────────────────────────────────
st.title("📄 PDF Q&A System")
st.markdown("Upload a PDF and ask anything about it!")

# ── Session State (remembers data between interactions) ───
if "chain" not in st.session_state:
    st.session_state.chain = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ── PDF Upload ────────────────────────────────────────────
uploaded_file = st.file_uploader("Upload your PDF", type="pdf")

if uploaded_file is not None and st.session_state.chain is None:
    with st.spinner("🧠 Processing your PDF... please wait"):
        # Save uploaded file temporarily
        temp_path = f"temp_{uploaded_file.name}"
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.read())

        # Build RAG pipeline
        text = load_pdf(temp_path)
        chunks = split_text(text)
        vectorstore = create_vectorstore(chunks)
        st.session_state.chain = build_qa_chain(vectorstore)

        # Cleanup temp file
        os.remove(temp_path)

    st.success("✅ PDF processed! Ask your questions below.")

# ── Chat Interface ────────────────────────────────────────
if st.session_state.chain is not None:

    # Show chat history
    for chat in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(chat["question"])
        with st.chat_message("assistant"):
            st.write(chat["answer"])

    # Question input
    question = st.chat_input("Ask a question about your PDF...")

    if question:
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer = st.session_state.chain.invoke(question)
            st.write(answer)

        # Save to chat history
        st.session_state.chat_history.append({
            "question": question,
            "answer": answer
        })

# ── Empty state ───────────────────────────────────────────
elif uploaded_file is None:
    st.info("👆 Upload a PDF to get started!")