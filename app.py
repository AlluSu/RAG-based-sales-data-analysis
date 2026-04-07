import pandas as pd
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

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
    overlap = 50
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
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

# Main function to run the app
def main():
    path_to_file = "data/data.csv"
    df = load_data(path_to_file)
    
    # Debug print for inspecting data
    print(df.iloc[0].to_dict())
    
    # Create text documents
    documents = create_text_documents(df)

    # As instructed in the RAG slides
    chunk_sizes = [500, 1000, 2000]
    chunked_documents = chunk_data(documents, chunk_sizes)

if __name__ == "__main__":
    main()
    