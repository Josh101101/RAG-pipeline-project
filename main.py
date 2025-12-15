from ingestion.pdf_loader import load_pdfs_from_directory
from chunking.text_splitter import split_text_into_chunks
from embeddings.embedder import HFEmbedder
from vectorstore.faiss_store import FAISSVectorStore
from retrieval.retriever import Retriever
from llm.groq_client import GroqLLM
import os

VECTOR_DB_PATH = "vector_db"


def build_prompt(query, retrieved_chunks):
    context = ""
    for i, chunk in enumerate(retrieved_chunks, 1):
        context += (
            f"[{i}] Source: {chunk['source']} | Page: {chunk['page']}\n"
            f"{chunk['text']}\n\n"
        )

    return f"""
Answer the question strictly using the context below.
If the answer is not present, say "I don't know based on the provided documents."

Context:
{context}

Question:
{query}

Answer (include source references):
"""


def ingest_if_needed():
    docs = load_pdfs_from_directory("data")
    chunks = split_text_into_chunks(docs)

    texts = [c["text"] for c in chunks]
    metadatas = [
        {
            "text": c["text"],
            "source": c["source"],
            "page": c["page"],
            "chunk_id": c["chunk_id"],
        }
        for c in chunks
    ]

    embedder = HFEmbedder()
    embeddings = embedder.embed_texts(texts)

    store = FAISSVectorStore(embeddings.shape[1])
    store.add_embeddings(embeddings, metadatas)
    store.save(VECTOR_DB_PATH)

    return store, embedder


def main():
    if os.path.exists(VECTOR_DB_PATH):
        print("Loading existing vector store...")
        embedder = HFEmbedder()
        store = FAISSVectorStore(embedding_dim=1024)
        store.load(VECTOR_DB_PATH)
    else:
        print("Building vector store from PDFs...")
        store, embedder = ingest_if_needed()

    retriever = Retriever(store, embedder)
    llm = GroqLLM()

    print("\nRAG system ready. Ask questions (type 'exit' to quit).\n")

    while True:
        query = input(">> ")
        if query.lower() == "exit":
            break

        retrieved = retriever.retrieve(query)
        prompt = build_prompt(query, retrieved)
        answer = llm.generate(prompt)

        print("\nAnswer:\n")
        print(answer)
        print("\n" + "-" * 80 + "\n")


if __name__ == "__main__":
    main()
