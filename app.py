from ollama import embeddings
import pandas as pd
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

def load_data(path_to_file):
    # Load data, assuming it is a CSV file
    df = pd.read_csv(path_to_file, encoding="latin1")

    # debug print that loading works, more exception handling could be added etc.
    print("Data loaded successfully!")
    print(df.head())
    return df

def create_text_documents(df):
    documents = []
    for _, row in df.iterrows():
        # TODO:
        # - Fine-tune these according to the use case and questions that need answering (RAG slides, slide nr. 22)
        # - Think about using metadata?
        # - Statistical summaries
        # - Aggregated insights
        text = f"""
        Customer {row['Customer Name']} ordered {row['Quantity']}x {row['Product Name']} ({row['Category']}) on {row['Order Date']}.
        Sales: ${row['Sales']}, Profit: ${row['Profit']}, Discount: {row['Discount']*100}%.
        Location: {row['City']}, {row['State']}, {row['Country']}.
        Shipping: {row['Ship Mode']} (shipped {row['Ship Date']}).
        """
        
        documents.append(
            Document(
                page_content=text.strip(),
                metadata={
                    "order_id": row["Order ID"],
                    "customer": row["Customer Name"],
                    "category": row["Category"],
                    "region": row["Region"]
                }
            )
        )

    # Debug print to check the created documents
    print(documents[0].page_content)
    return documents

def chunk_data(documents, chunk_sizes):
    # TODO: refactor to go through all the sizes and validate does the results make any sense
    size = chunk_sizes[0]  # For simplicity, using the first chunk size at first only
    overlap = 50 # Overlap is needed here because otherwise we might lose important context between chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap) # This was suggested to be used as by the RAG slides
    chunked_documents = []
    for doc in documents:
        chunks = text_splitter.split_text(doc.page_content)
        for chunk in chunks:
            chunked_documents.append(
                Document(
                    page_content=chunk,
                    metadata=doc.metadata
                )
            )
    print(len(documents), "→", len(chunked_documents))
    print(chunked_documents[0].page_content)
    return chunked_documents

def create_embeddings(documents):
    # Use all-MiniLM-L6-v2 as in the RAG slides, could be refactored to be more flexible and allow for different models in the future
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    print(embeddings.embed_query("test"))

    return embeddings

def create_vector_store(embeddings, documents):

    # Use ChromaDB as the vector store, as suggested in the RAG slides, could be refactored to allow for different vector stores in the future
    vector_storage = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory="chroma_db" # Name of the directory to be saved into
    )

    # Saves to disk
    vector_storage.persist()
    return vector_storage

# Main function to run the app
def main():
    # TODO: refactor this to be more modular, e.g. by creating a class for the RAG
    path_to_file = "data/data.csv"
    df = load_data(path_to_file)
    
    # Debug print for inspecting data
    print(df.iloc[0].to_dict())
    
    # Create text documents because LLMs work better with text, and we can also add metadata to the documents which can be useful for retrieval
    documents = create_text_documents(df)

    # Different chunk sizes as instructed in the RAG slides
    chunk_sizes = [500, 1000, 2000]

    # Chunk documents (debatable if this is needed for tabular data, but let's follow the instructions for now)
    chunked_documents = chunk_data(documents, chunk_sizes)

    # Create embeddings for the chunked documents (this is where the actual RAG magic happens, but we will leave it as a placeholder for now)
    embeddings = create_embeddings(chunked_documents)

    # Create vector storage using ChromaDB using the embeddings and chunked documents
    vector_store = create_vector_store(embeddings, chunked_documents)

    query = "What did Claire Gute buy?"
    
    results = vector_store.similarity_search(query, k=3)
    
    # TODO: make sense of these
    print("\n Query:", query)
    for i, doc in enumerate(results, 1):
        print(f"\n--- Result {i} ---")
        print(doc.page_content)

if __name__ == "__main__":
    main()
    