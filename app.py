from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CHROMA_DISTANCE_METRIC,
    DEFAULT_K,
    DOCUMENT_STRATEGY,
    EMBEDDING_MODEL,
    OLLAMA_MODEL,
    VERBOSE,
)
from indexing import (
    build_index_metadata,
    chunk_data,
    create_embeddings,
    create_text_documents,
    get_or_create_vector_store,
    load_data,
)
from retrieval import retrieve_and_generate

# Program entry point that
# - Loads data
# - Processes it into documents
# - Creates embeddings
# - Builds a vector store
# - And finaly runs example queries to demonstrate the retrieval and answer generation capabilities of the system.
def main():
    # Assume the data is in a CSV file locally on the users machine and load it into a DataFrame.
    path_to_file = "data/data.csv"
    df = load_data(path_to_file)

    # Process the DataFrame into text documents
    documents = create_text_documents(df, strategy=DOCUMENT_STRATEGY)

    # Chunk the documents
    chunked_documents = chunk_data(documents, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)

    # Create embeddings for the chunked documents
    embeddings = create_embeddings()

    # Build the vector store using the embeddings and chunked documents, along with metadata about the index.
    index_metadata = build_index_metadata(
        data_path=path_to_file,
        document_strategy=DOCUMENT_STRATEGY,
        chunk_size=CHUNK_SIZE,
        overlap=CHUNK_OVERLAP,
        embedding_model=EMBEDDING_MODEL,
        distance_metric=CHROMA_DISTANCE_METRIC,
    )

    # Get or create the vector store based on the embeddings, chunked documents, and index metadata. This will be used for retrieving relevant documents based on queries.
    vector_store = get_or_create_vector_store(embeddings, chunked_documents, index_metadata)

    # Example queries to demonstrate the retrieval and answer generation capabilities of the system.
    example_queries = [
        "What are the sales trends over the last 4 years?",
        "Which region has the highest sales?",
        "Compare Technology and Furniture sales over time.",
        "What are the most profitable subcategories?",
        "Which category has the highest revenue?"
    ]

    # Run the example queries through the retrieval and answer generation process, printing the results for each query.
    for query in example_queries:
        answer, retrieved_docs, exact_table = retrieve_and_generate(
            vector_store,
            query,
            k=DEFAULT_K,
            model=OLLAMA_MODEL,
            df=df,
        )

        print(f"\n--- Query: {query} ---")

        print("\n--- Exact DataAnalyzer Table ---")
        print(exact_table.to_string(index=False))

        print("\n--- Ollama Business Insight ---")
        print(answer)

        
        if VERBOSE:
            print(f"\n--- Retrieved Documents ({len(retrieved_docs)}) ---")
            for i, doc in enumerate(retrieved_docs, 1):
                print(f"Doc {i}: {doc.page_content[:200]}...")


if __name__ == "__main__":
    main()
