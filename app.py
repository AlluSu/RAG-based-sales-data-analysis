from ollama import chat
import pandas as pd
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
import os

# Configuration
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 50
PERSIST_DIR = "chroma_db"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
OLLAMA_MODEL = "llama3.2"
DEFAULT_K = 10

# Load data, assuming it is a CSV file
# This could always be refactored to be more flexible
def load_data(path_to_file):
    df = pd.read_csv(path_to_file, encoding="latin1")

    # Debug print to check the data is loaded correctly and to inspect the columns and data types
    print("==================================DEBUG PRINT==================================\n")
    print(df.head())
    print(df.dtypes)
    return df

# Create text documents based on the rows of the dataframe using LangChain
# This is needed because LLMs work better with text
def create_text_documents(df):
    documents = []
    for _, row in df.iterrows():
        # TODO:
        # - Fine-tune these according to the use case and questions that need answering (RAG slides, slide nr. 22)
        # - Use metadata (?)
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

    # Debug print to sanity check the created documents
    print("==================================DEBUG PRINT=================================\n")
    print("EXAMPLE DOCUMENT FORMAT: \\n" + documents[0].page_content)
    return documents

# Chunk the data into smaller pieces to get better precision, i.e., results from the LLM
# TODO: refactor to go through all the sizes and validate does the results make any sense
def chunk_data(documents, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    # Overlap (in characters) is needed here because otherwise we might lose important context between chunks

    # This was suggested to be used as by the RAG slides
    # TODO: check that works as expected, and that the chunking is actually happening (debug print)
    doc_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)

    chunked_documents = []
    for doc in documents:
        if len(doc.page_content) > chunk_size:
            chunks = doc_splitter.split_documents([doc])
            chunked_documents.extend(chunks)
        else:
            chunked_documents.append(doc)

    return chunked_documents

# Use the "all-MiniLM-L6-v2" embedding model as in the RAG slides
# This could be always refactored to be more flexible and allow also other embedding models
def create_embeddings(model_name=EMBEDDING_MODEL):
    embeddings = HuggingFaceEmbeddings(model_name=model_name)
    return embeddings

# Use ChromaDB as the vector store, as suggested in the RAG slides
# This could be always refactored to allow for other vector stores in the future
def get_or_create_vector_store(embeddings, documents, persist_dir=PERSIST_DIR):
    if os.path.exists(persist_dir) and os.listdir(persist_dir):
        print(f"Loading existing vector store from {persist_dir}")
        vector_storage = Chroma(persist_directory=persist_dir, embedding_function=embeddings)
    else:
        print(f"Creating new vector store in {persist_dir}")
        vector_storage = Chroma.from_documents(
            documents=documents,
            embedding=embeddings,
            persist_directory=persist_dir
        )
    return vector_storage

# Retrieve the top-k most relevant documents for a query
def retrieve_documents(vector_store, query, k=3):
    # Apply the similarity search without customer filtering
    results = vector_store.similarity_search(query, k=k)
    return results

# Create the prompt template for RAG
def create_prompt_template():
    template = """You are a helpful assistant answering questions based on the provided context.

Context:
{context}

Question:
{question}

Answer:"""
    return PromptTemplate(template=template, input_variables=["context", "question"])

# Here we get the answers to the questions as requested in the RAF slides, slide nr. 22
def build_analysis_summary(analyzer: 'DataAnalyzer') -> str:
    # Trend analysis
    try:
        trends = analyzer.sales_trends_over_years().to_string(index=False)
    except Exception:
        trends = "Sales trends unavailable."

    # Regional analysis
    try:
        best_region = analyzer.best_region_for_sales()
    except Exception:
        best_region = "Best region unavailable."

    # Comparative analysis
    try:
        tech_furn = analyzer.tech_vs_furniture_trends().to_string(index=False)
    except Exception:
        tech_furn = "Tech vs Furniture trends unavailable."

    summary = (
        "Based on analysis insights:\n"
        f"Sales trends by year:\n{trends}\n\n"
        f"Best region for sales: {best_region}\n\n"
        f"Tech vs Furniture sales trends:\n{tech_furn}"
    )
    return summary

# Generate the answer using the retrieved documents and the prompt template
def generate_answer(prompt_template, context_docs, question, analysis_summary=None, model="llama3.2"):
    # Assemble context from retrieved documents
    context = "\n\n".join([doc.page_content for doc in context_docs])
    if analysis_summary:
        context = f"Based on trends: {analysis_summary}\n\n{context}"
    
    # Format the prompt
    prompt = prompt_template.format(context=context, question=question)
    
    # Call Ollama
    response = chat(
        model=model,
        messages=[{"role": "user", "content": prompt}]
    )
    
    return response["message"]["content"]

def answer_with_analyzer(question: str, analyzer: 'DataAnalyzer') -> str:
    q = question.lower()

    if "tech vs" in q or "furniture" in q and "technology" in q:
        return analyzer.tech_vs_furniture_trends().to_string(index=False)
    if "west vs east" in q or "east profit" in q or "west profit" in q:
        return analyzer.west_vs_east_profit().to_string(index=False)
    if "sales trends" in q or "trend" in q:
        return analyzer.sales_trends_over_years().to_string(index=False)
    if "highest sale" in q or "sale months" in q:
        return analyzer.highest_sale_months().to_string(index=False)
    if "profit margin" in q:
        return analyzer.profit_margin_over_time().to_string(index=False)
    if "most revenue" in q and "category" in q:
        return analyzer.most_revenue_by_category().to_string(index=False)
    if "highest profit" in q and "sub" in q:
        return analyzer.highest_profit_subcategories().to_string(index=False)
    if "discounted" in q and "category" in q:
        return analyzer.most_frequently_discounted_categories().to_string(index=False)
    if "best region" in q or "best region for sales" in q:
        return str(analyzer.best_region_for_sales())
    if "compare sales" in q and "state" in q:
        return analyzer.compare_sales_by_states().to_string(index=False)
    if "top cities" in q or "city" in q and "sales" in q:
        return analyzer.top_cities_by_sales().to_string(index=False)

    return ""

def retrieve_and_generate(vector_store, query, k=3, model="llama3.2", analyzer=None, analysis_summary=None):
    # Try to answer analysis questions directly from DataAnalyzer first
    if analyzer is not None:
        analysis_answer = answer_with_analyzer(query, analyzer)
        if analysis_answer:
            print("\n--- Answered by DataAnalyzer ---")
            return analysis_answer, []

    # Retrieve relevant documents
    retrieved_docs = retrieve_documents(vector_store, query, k)
    
    print(f"\n--- Retrieved {len(retrieved_docs)} documents ---")
    for i, doc in enumerate(retrieved_docs, 1):
        print(f"\nDoc {i}: {doc.page_content[:200]}...")
    
    # Create prompt and generate answer
    prompt_template = create_prompt_template()
    answer = generate_answer(prompt_template, retrieved_docs, query, analysis_summary, model)
    
    return answer, retrieved_docs

class DataAnalyzer:
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        if 'Order Date' in self.df.columns:
            self.df['Order Date'] = pd.to_datetime(self.df['Order Date'], errors='coerce')
        if 'Ship Date' in self.df.columns:
            self.df['Ship Date'] = pd.to_datetime(self.df['Ship Date'], errors='coerce')
        if 'Profit Margin' not in self.df.columns and 'Sales' in self.df.columns and 'Profit' in self.df.columns:
            self.df['Profit Margin'] = self.df['Profit'] / self.df['Sales']
    
    # Trend Analysis'
    # Sales trends over 4 years
    def sales_trends_over_years(self) -> pd.DataFrame:
        if 'Order Date' not in self.df.columns:
            raise ValueError("Order Date column required")
        self.df['Year'] = self.df['Order Date'].dt.year
        trends = self.df.groupby('Year')['Sales'].sum().reset_index()
        return trends
    
    # Highest sale months across all years
    def highest_sale_months(self, top_n: int = 5) -> pd.DataFrame:
        if 'Order Date' not in self.df.columns:
            raise ValueError("Order Date column required")
        self.df['Month'] = self.df['Order Date'].dt.month
        monthly_sales = self.df.groupby('Month')['Sales'].sum().reset_index()
        return monthly_sales.nlargest(top_n, 'Sales')
    
    # Profit margin over time
    def profit_margin_over_time(self, freq: str = 'M') -> pd.DataFrame:
        if 'Order Date' not in self.df.columns or 'Profit Margin' not in self.df.columns:
            raise ValueError("Order Date and Profit Margin columns required")
        self.df.set_index('Order Date', inplace=True)
        margin_trend = self.df.resample(freq)['Profit Margin'].mean().reset_index()
        self.df.reset_index(inplace=True)
        return margin_trend
    
    # Category Analysis
    # Most revenue by category
    def most_revenue_by_category(self) -> pd.DataFrame:
        if 'Category' not in self.df.columns:
            raise ValueError("Category column required")
        revenue = self.df.groupby('Category')['Sales'].sum().reset_index().sort_values('Sales', ascending=False)
        return revenue
    
    # Highest profit sub-categories
    def highest_profit_subcategories(self, top_n: int = 5) -> pd.DataFrame:
        sub_cat_col = 'Sub-Category' if 'Sub-Category' in self.df.columns else 'Category'
        profit = self.df.groupby(sub_cat_col)['Profit'].sum().reset_index().sort_values('Profit', ascending=False)
        return profit.head(top_n)
    
    # Most frequently discounted categories
    def most_frequently_discounted_categories(self) -> pd.DataFrame:
        if 'Category' not in self.df.columns or 'Discount' not in self.df.columns:
            raise ValueError("Category and Discount columns required")
        discounted = self.df[self.df['Discount'] > 0].groupby('Category')['Discount'].agg(['mean', 'count']).reset_index()
        discounted = discounted.sort_values('mean', ascending=False)
        return discounted
    
    # Regional Analysis
    # Best region for sales
    def best_region_for_sales(self) -> str:
        if 'Region' not in self.df.columns:
            raise ValueError("Region column required")
        region_sales = self.df.groupby('Region')['Sales'].sum()
        return region_sales.idxmax()
    
    # Compare sales by states
    def compare_sales_by_states(self) -> pd.DataFrame:
        if 'State' not in self.df.columns:
            raise ValueError("State column required")
        state_sales = self.df.groupby('State')['Sales'].sum().reset_index().sort_values('Sales', ascending=False)
        return state_sales
    
    # Top cities by sales
    def top_cities_by_sales(self, top_n: int = 10) -> pd.DataFrame:
        if 'City' not in self.df.columns:
            raise ValueError("City column required")
        city_sales = self.df.groupby('City')['Sales'].sum().reset_index().sort_values('Sales', ascending=False)
        return city_sales.head(top_n)
    
    # Comparative Analysis
    # Tech vs. Furniture sales trends over time
    def tech_vs_furniture_trends(self) -> pd.DataFrame:
        if 'Category' not in self.df.columns or 'Order Date' not in self.df.columns:
            raise ValueError("Category and Order Date columns required")
        filtered = self.df[self.df['Category'].isin(['Technology', 'Furniture'])]
        filtered['Year'] = filtered['Order Date'].dt.year
        trends = filtered.groupby(['Year', 'Category'])['Sales'].sum().unstack().reset_index()
        return trends
    
    # West vs. East profit trends over time
    def west_vs_east_profit(self) -> pd.DataFrame:
        if 'Region' not in self.df.columns or 'Order Date' not in self.df.columns:
            raise ValueError("Region and Order Date columns required")
        filtered = self.df[self.df['Region'].isin(['West', 'East'])]
        filtered['Year'] = filtered['Order Date'].dt.year
        trends = filtered.groupby(['Year', 'Region'])['Profit'].sum().unstack().reset_index()
        return trends
    
# Main function to run the app
def main():

    # This could be always refactored to be more modular, e.g. by creating a seaprate class
    path_to_file = "data/data.csv"
    df = load_data(path_to_file)
    
    # Debug print for inspecting data
    # print(df.iloc[0].to_dict())
    
    # Run data analysis example
    # print("\n--- Running Data Analysis ---")
    analyzer = DataAnalyzer(df)
    # print("Sales Trends Over Years:")
    # trends = analyzer.sales_trends_over_years()
    # print(trends)

    analysis_summary = build_analysis_summary(analyzer)
    print("\nAnalysis summary for generation:")
    print(analysis_summary)
    
    # Create text documents
    documents = create_text_documents(df)

    # TODO: implement also chunking
    # chunks = [500, 1000, 2000]
    chunked_documents = chunk_data(documents)  # Enable chunking with default size

    # Create embeddings, i.e., feature vectors for the chunked documents
    embeddings = create_embeddings()

    # Create or load a vector storage using ChromaDB which stores the embeddings and chunked documents
    vector_store = get_or_create_vector_store(embeddings, chunked_documents)

    # Example analysis query that DataAnalyzer can answer directly
    query = "What are the sales trends over the last 4 years?"
    
    # Full retrieval + generation pipeline with analysis context
    answer, retrieved_docs = retrieve_and_generate(
        vector_store,
        query,
        k=DEFAULT_K,
        model=OLLAMA_MODEL,
        analyzer=analyzer,
        analysis_summary=analysis_summary
    )
    print("\n--- Final Answer ---")
    print(answer)
    

if __name__ == "__main__":
    main()
    