# RAG Energy

A local Retrieval-Augmented Generation (RAG) application for querying energy market documents. Runs fully offline using [Ollama](https://ollama.com) — no API keys required.

## How it works

```
PDF documents → chunk → embed (nomic-embed-text) → ChromaDB
                                                         ↓
User question → embed → similarity search → top-K chunks → qwen2.5:14b → answer
```

## Stack

| Component | Tool |
|---|---|
| LLM | `qwen2.5:14b` via Ollama |
| Embeddings | `nomic-embed-text` via Ollama |
| Vector store | ChromaDB (local) |
| Framework | LangChain (LCEL) |

## Requirements

- [Ollama](https://ollama.com) installed and running
- Python 3.9+

## Setup

**1. Pull the required Ollama models:**
```bash
ollama pull qwen2.5:14b
ollama pull nomic-embed-text
```

**2. Clone the repo and create a virtual environment:**
```bash
git clone <repo-url>
cd RAG_Energy

python3 -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
```

**3. Install dependencies:**
```bash
pip install -r requirements.txt
```

**4. Add documents:**

Place PDF files into the `data/` directory. Example sources:
- [EIA Short-Term Energy Outlook](https://www.eia.gov/outlooks/steo/pdf/steo_full.pdf)
- [IEA World Energy Outlook](https://www.iea.org/reports/world-energy-outlook)
- Any energy market report in PDF format

## Usage

### Web UI (recommended)

```bash
streamlit run app.py
```

Opens at `http://localhost:8501`. Upload PDFs directly from the sidebar — no terminal needed.

### CLI

**Ingest documents** (run once, or again when you add new files):
```bash
python ingest.py              # ingests all PDFs in ./data/
python ingest.py path/to/file.pdf   # ingest a specific file
```

**Start the Q&A chat:**
```bash
python rag.py
```

Example questions:
- *"What is the outlook for crude oil prices in 2026?"*
- *"What are the forecasts for US natural gas production?"*
- *"How is electricity demand expected to change?"*
- *"What are the key risks to the energy market this year?"*

## Project structure

```
RAG_Energy/
├── app.py           # Streamlit web UI
├── ingest.py        # Load PDFs, chunk, embed, store in ChromaDB (CLI)
├── rag.py           # Interactive RAG Q&A loop (CLI)
├── requirements.txt
├── data/            # Place your PDF documents here (git-ignored)
└── chroma_db/       # Auto-generated vector store (git-ignored)
```

## Configuration

Key settings are at the top of each file:

| File | Variable | Default | Description |
|---|---|---|---|
| `ingest.py` | `EMBED_MODEL` | `nomic-embed-text` | Ollama embedding model |
| `ingest.py` | `CHROMA_DIR` | `./chroma_db` | Vector store location |
| `rag.py` | `LLM_MODEL` | `qwen2.5:14b` | Ollama chat model |
| `rag.py` | `TOP_K` | `5` | Number of chunks retrieved per query |

To swap models, change the model name to any model you have pulled in Ollama (e.g. `qwen2.5-coder:14b`, `llama3.2`, `mistral`).
