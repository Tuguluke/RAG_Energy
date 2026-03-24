"""
rag.py — Interactive RAG chat over your energy market documents.

Usage:
    python rag.py
"""

from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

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


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def build_chain():
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    db = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)
    retriever = db.as_retriever(search_kwargs={"k": TOP_K})

    llm = ChatOllama(model=LLM_MODEL, temperature=0)

    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=PROMPT_TEMPLATE,
    )

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain, retriever


def print_sources(docs):
    seen = set()
    for doc in docs:
        src = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        key = (src, page)
        if key not in seen:
            print(f"  - {src}, page {page}")
            seen.add(key)


def main():
    print("Building RAG chain...")
    chain, retriever = build_chain()
    print(f"Ready. Using model: {LLM_MODEL}\n")
    print("Type your question (or 'quit' to exit).\n")

    while True:
        question = input("You: ").strip()
        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            break

        source_docs = retriever.invoke(question)
        answer = chain.invoke(question)

        print(f"\nAssistant: {answer}")
        print("\nSources:")
        print_sources(source_docs)
        print()


if __name__ == "__main__":
    main()
