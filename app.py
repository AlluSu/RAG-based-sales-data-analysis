from ollama import embeddings, chat
import pandas as pd
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate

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
        # - Create statistical summaries
        # - Created aggregated insights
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

# TODO: refactor to go through all the sizes and validate does the results make any sense
def chunk_data(documents, chunk_size):
    # Overlap is needed here because otherwise we might lose important context between chunks
    overlap = 50

    # This was suggested to be used as by the RAG slides
    doc_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)

    chunked_documents = []
    for doc in documents:
        if len(doc.page_content) > chunk_size:
            chunks = doc_splitter.split_documents([doc])
            chunked_documents.extend(chunks)
        else:
            chunked_documents.append(doc)

    # Debug print to check the chunking process works
    print(len(documents), "→", len(chunked_documents))
    
    for i in range(min(3, len(chunked_documents))):
        print(f"\nChunk {i+1}:\n{chunked_documents[i].page_content}")

    return chunked_documents

# Use all-MiniLM-L6-v2 as in the RAG slides, could be refactored to be more flexible and allow for different models in the future
def create_embeddings(documents):
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # Debug print to see, i.e., that packages are installed and work
    # print(embeddings.embed_query("test"))
    
    return embeddings

# Use ChromaDB as the vector store, as suggested in the RAG slides, could be refactored to allow for different vector stores in the future
def create_vector_store(embeddings, documents):
    vector_storage = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory="chroma_db" # Name of the directory to be saved into, added to .gitignore
    )
    return vector_storage

# RETRIEVAL + GENERATION FUNCTIONS

def retrieve_documents(vector_store, query, k=3, customer_filter=None):
    """Retrieve the top-k most relevant documents for a query.
    
    Args:
        vector_store: The Chroma vector store
        query: The search query
        k: Number of results to return
        customer_filter: Optional customer name to filter by
    """
    # Build filter if customer name is provided
    filter_dict = {"customer": customer_filter} if customer_filter else None
    
    results = vector_store.similarity_search(query, k=k, filter=filter_dict)
    return results

def create_prompt_template():
    """Create the prompt template for RAG."""
    template = """You are a helpful assistant answering questions based on the provided context.

Context:
{context}

Question: {question}

Answer:"""
    return PromptTemplate(template=template, input_variables=["context", "question"])

def generate_answer(prompt_template, context_docs, question, model="llama3.2"):
    """Generate an answer using Ollama with retrieved context."""
    # Assemble context from retrieved documents
    context = "\n\n".join([doc.page_content for doc in context_docs])
    
    # Format the prompt
    prompt = prompt_template.format(context=context, question=question)
    
    # Call Ollama
    response = chat(
        model=model,
        messages=[{"role": "user", "content": prompt}]
    )
    
    return response["message"]["content"]

def retrieve_and_generate(vector_store, query, k=3, model="llama3.2", customer_filter=None):
    # Step 1: Retrieve relevant documents
    retrieved_docs = retrieve_documents(vector_store, query, k, customer_filter)
    
    print(f"\n--- Retrieved {len(retrieved_docs)} documents ---")
    for i, doc in enumerate(retrieved_docs, 1):
        print(f"\nDoc {i}: {doc.page_content[:200]}...")
    
    # Step 2: Create prompt and generate answer
    prompt_template = create_prompt_template()
    answer = generate_answer(prompt_template, retrieved_docs, query, model)
    
    return answer, retrieved_docs

# Main function to run the app
# For the time being only concerns the INDEXING part
def main():

    # THIS IS MAINLY ONLY THE INDEXING PART OF THE RAG PIPELINE

    # TODO: refactor this to be more modular, e.g. by creating a class for the RAG
    path_to_file = "data/data.csv"
    df = load_data(path_to_file)
    
    # Debug print for inspecting data
    print(df.iloc[0].to_dict())
    
    # Create text documents because LLMs work better with text, and we can also add metadata to the documents which can be useful for retrieval
    documents = create_text_documents(df)

    # Skip chunking for tabular data - each row is already a self-contained document
    # Chunking can actually hurt retrieval for this use case
    # chunks = [500, 1000, 2000]
    chunked_documents = documents  # Use documents directly without chunking 

    # Create embeddings for the chunked documents (this is where the actual RAG magic happens, but we will leave it as a placeholder for now)
    embeddings = create_embeddings(chunked_documents)

    # Create vector storage using ChromaDB using the embeddings and chunked documents
    vector_store = create_vector_store(embeddings, chunked_documents)

    query = "What did Claire Gute buy?"
    
    # Full retrieval + generation pipeline with customer filtering
    answer, retrieved_docs = retrieve_and_generate(
        vector_store, query, k=10, model="llama3.2", customer_filter="Claire Gute"
    )
    
    print("\n" + "="*50)
    print("FINAL ANSWER:")
    print("="*50)
    print(answer)

if __name__ == "__main__":
    main()
    