from config import CHUNK_OVERLAP, CHUNK_SIZE, DEFAULT_K, DOCUMENT_STRATEGY, EMBEDDING_MODEL, OLLAMA_MODEL
from indexing import (
    build_index_metadata,
    chunk_data,
    create_embeddings,
    create_text_documents,
    get_or_create_vector_store,
    load_data,
)
from retrieval import retrieve_and_generate


def main():
    path_to_file = "data/data.csv"
    df = load_data(path_to_file)

    documents = create_text_documents(df, strategy=DOCUMENT_STRATEGY)
    chunked_documents = chunk_data(documents, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
    embeddings = create_embeddings()
    index_metadata = build_index_metadata(
        data_path=path_to_file,
        document_strategy=DOCUMENT_STRATEGY,
        chunk_size=CHUNK_SIZE,
        overlap=CHUNK_OVERLAP,
        embedding_model=EMBEDDING_MODEL,
    )

    vector_store = get_or_create_vector_store(embeddings, chunked_documents, index_metadata)
    example_queries = [
        "What are the sales trends over the last 4 years?",
        "Which region has the highest sales?",
        "Compare Technology and Furniture sales over time.",
        "What are the most profitable subcategories?",
        "Which category has the highest revenue?",
    ]

    for query in example_queries:
        answer, retrieved_docs = retrieve_and_generate(
            vector_store,
            query,
            k=DEFAULT_K,
            model=OLLAMA_MODEL
        )
        print(f"\n--- Query: {query} ---")
        print(answer)


if __name__ == "__main__":
    main()
