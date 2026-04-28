import os
from pathlib import Path

import config
from indexing import (
    build_index_metadata,
    chunk_data,
    create_aggregate_summary_documents,
    create_embeddings,
    create_text_documents,
    get_or_create_vector_store,
    load_data,
)
from retrieval import retrieve_and_generate


def resolve_data_path() -> str:
    """
    Finds the sales CSV file.

    Expected project structure:
        project/
        ├── app.py
        ├── indexing.py
        ├── retrieval.py
        ├── config.py
        └── data/
            └── data.csv

    If your file is directly in the project folder, data.csv is also accepted.
    """
    candidate_paths = [
        "data/data.csv",
        "data.csv",
    ]

    for path in candidate_paths:
        if os.path.exists(path):
            return path

    raise FileNotFoundError(
        "Could not find data.csv. Put the file either in 'data/data.csv' "
        "or directly as 'data.csv' in the project folder."
    )


def build_rag_system(data_path: str):
    """
    Builds the pure RAG system.

    Query-time flow:
        user query
        -> query embedding
        -> vector search in ChromaDB
        -> retrieved chunks
        -> LLM answer

    Pandas is used only during preprocessing to create transaction documents
    and aggregate summary documents.
    """
    print("\nLoading dataset...")
    df = load_data(data_path)

    print(f"Dataset loaded with {len(df)} rows and {len(df.columns)} columns.")

    print("\nCreating transaction-level text documents...")
    transaction_documents = create_text_documents(df)

    print("Creating aggregate analysis summary documents...")
    summary_documents = create_aggregate_summary_documents(df)

    documents = transaction_documents + summary_documents

    print(f"Created {len(transaction_documents)} transaction documents.")
    print(f"Created {len(summary_documents)} aggregate summary documents.")
    print(f"Total documents before chunking: {len(documents)}")

    print("\nChunking documents...")
    chunked_documents = chunk_data(
        documents,
        chunk_size=config.CHUNK_SIZE,
        overlap=config.CHUNK_OVERLAP,
    )

    print(f"Total documents after chunking: {len(chunked_documents)}")

    print("\nCreating embeddings...")
    embeddings = create_embeddings(config.EMBEDDING_MODEL)

    index_metadata = build_index_metadata(
        data_path=data_path,
        document_strategy=config.DOCUMENT_STRATEGY,
        chunk_size=config.CHUNK_SIZE,
        overlap=config.CHUNK_OVERLAP,
        embedding_model=config.EMBEDDING_MODEL,
        distance_metric=config.CHROMA_DISTANCE_METRIC,
        source_document_count=len(documents),
        chunked_document_count=len(chunked_documents),
    )

    print("\nCreating or loading Chroma vector database...")
    vector_store = get_or_create_vector_store(
        embeddings=embeddings,
        documents=chunked_documents,
        index_metadata=index_metadata,
        persist_dir=config.PERSIST_DIR,
    )

    return vector_store


def main():
    data_path = resolve_data_path()

    print("=" * 90)
    print("PURE RAG SALES ANALYSIS SYSTEM")
    print("=" * 90)
    print(f"Using data file: {Path(data_path).resolve()}")
    print(f"Embedding model: {config.EMBEDDING_MODEL}")
    print(f"LLM model: {config.OLLAMA_MODEL}")
    print(f"Vector database path: {config.PERSIST_DIR}")
    print("=" * 90)

    vector_store = build_rag_system(data_path)

    demo_queries = [
        "What is the sales trend over the 4-year period?",
        "Which months show the highest sales? Is there seasonality?",
        "Which product category generates the most revenue?",
        "Which region has the best sales performance?",
        "Compare Technology vs Furniture sales trends.",
    ]

    print("\n" + "=" * 90)
    print("PART 4 DEMO: ANALYSIS QUESTIONS")
    print("=" * 90)

    for query in demo_queries:
        print("\n" + "=" * 90)
        print(f"ANALYSIS QUESTION: {query}")
        print("=" * 90)

        answer, retrieved_docs = retrieve_and_generate(
            vector_store=vector_store,
            query=query,
            k=config.DEFAULT_K,
            model=config.OLLAMA_MODEL,
            verbose=config.VERBOSE,
        )

        print("\nFINAL RAG ANSWER:")
        print("-" * 90)
        print(answer)
        print("-" * 90)

    print("\nDemo completed.")


if __name__ == "__main__":
    main()