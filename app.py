"""
app.py — Streamlit web interface for the Energy RAG app.

Usage:
    streamlit run app.py
"""

import os
import tempfile
import streamlit as st

from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ── Config ────────────────────────────────────────────────────────────────────
CHROMA_DIR = "./chroma_db"
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "qwen2.5:14b"
TOP_K = 5

PROMPT_TEMPLATE = """You are an energy market analyst assistant.
Use the following context excerpts to answer the question accurately and concisely.
If the answer is not in the context, say so — do not make up information.

Context:
{context}

Question: {question}

Answer:"""

# ── Helpers ───────────────────────────────────────────────────────────────────

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


@st.cache_resource(show_spinner="Loading vector store...")
def get_retriever():
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    db = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)
    return db.as_retriever(search_kwargs={"k": TOP_K})


@st.cache_resource(show_spinner="Loading LLM...")
def get_chain(_retriever):
    llm = ChatOllama(model=LLM_MODEL, temperature=0)
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=PROMPT_TEMPLATE,
    )
    chain = (
        {"context": _retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain


def ingest_uploaded_file(uploaded_file) -> int:
    """Save upload to a temp file, chunk, embed, and add to ChromaDB."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    loader = PyPDFLoader(tmp_path)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)

    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    db = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)
    db.add_documents(chunks)

    os.unlink(tmp_path)

    # clear cached retriever so new docs are picked up
    get_retriever.clear()
    get_chain.clear()

    return len(chunks)


def count_indexed_docs() -> int:
    try:
        embeddings = OllamaEmbeddings(model=EMBED_MODEL)
        db = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)
        return db._collection.count()
    except Exception:
        return 0


# ── Page setup ────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Energy RAG",
    page_icon="⚡",
    layout="wide",
)

st.title("⚡ Energy Market RAG")
st.caption(f"Powered by **{LLM_MODEL}** · Embeddings: **{EMBED_MODEL}** · Vector DB: ChromaDB")

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("📄 Documents")

    chunk_count = count_indexed_docs()
    st.metric("Indexed chunks", chunk_count)

    uploaded = st.file_uploader(
        "Upload a PDF to index",
        type=["pdf"],
        accept_multiple_files=False,
    )

    if uploaded:
        if st.button("Ingest document", type="primary", use_container_width=True):
            with st.spinner(f"Ingesting {uploaded.name}..."):
                n = ingest_uploaded_file(uploaded)
            st.success(f"Added {n} chunks from **{uploaded.name}**")
            st.rerun()

    st.divider()
    st.header("⚙️ Settings")
    top_k = st.slider("Chunks retrieved (TOP_K)", min_value=1, max_value=10, value=TOP_K)
    st.caption("More chunks = more context, but slower responses.")

    if st.button("Clear chat history", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ── Chat ──────────────────────────────────────────────────────────────────────

if chunk_count == 0:
    st.info("No documents indexed yet. Upload a PDF in the sidebar to get started.", icon="📂")
    st.stop()

retriever = get_retriever()
retriever.search_kwargs["k"] = top_k
chain = get_chain(retriever)

if "messages" not in st.session_state:
    st.session_state.messages = []

# render history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.markdown(f"- `{s}`")

# new input
if question := st.chat_input("Ask about the energy market..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            source_docs = retriever.invoke(question)
            answer = chain.invoke(question)

        st.markdown(answer)

        sources = []
        seen = set()
        for doc in source_docs:
            src = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page", "?")
            label = f"{os.path.basename(src)}, page {page}"
            if label not in seen:
                sources.append(label)
                seen.add(label)

        if sources:
            with st.expander("Sources"):
                for s in sources:
                    st.markdown(f"- `{s}`")

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
    })
