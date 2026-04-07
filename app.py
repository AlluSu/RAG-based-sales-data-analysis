import pandas as pd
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

def chunk_data(documents):
    # TODO: Implement document chunking logic
    pass

# Main function to run the app
def main():
    path_to_file = "data/data.csv"
    df = load_data(path_to_file)
    
    # Debug print for inspecting data
    print(df.iloc[0].to_dict())
    
    # Create text documents
    documents = create_text_documents(df)
    chunked_documents = chunk_data(documents)

if __name__ == "__main__":
    main()
    