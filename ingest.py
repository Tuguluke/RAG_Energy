"""
ingest.py — Load documents, chunk them, embed, and store in ChromaDB.

Usage:
    python ingest.py                        # loads all PDFs from ./data/
    python ingest.py path/to/file.pdf       # loads a specific file
"""

import sys
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

CHROMA_DIR = "./chroma_db"
DATA_DIR = "./data"
EMBED_MODEL = "nomic-embed-text"


def load_documents(source: str) -> list:
    path = Path(source)
    if path.is_file():
        print(f"Loading file: {path}")
        loader = PyPDFLoader(str(path))
    else:
        print(f"Loading all PDFs from: {path}")
        loader = DirectoryLoader(str(path), glob="**/*.pdf", loader_cls=PyPDFLoader)
    return loader.load()


def chunk_documents(docs: list) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"Split into {len(chunks)} chunks from {len(docs)} pages")
    return chunks


def embed_and_store(chunks: list):
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
    )
    print(f"Stored {len(chunks)} chunks in ChromaDB at '{CHROMA_DIR}'")
    return db


if __name__ == "__main__":
    source = sys.argv[1] if len(sys.argv) > 1 else DATA_DIR
    docs = load_documents(source)
    if not docs:
        print("No documents found. Add PDF files to ./data/ and re-run.")
        sys.exit(1)
    chunks = chunk_documents(docs)
    embed_and_store(chunks)
    print("Ingestion complete.")
