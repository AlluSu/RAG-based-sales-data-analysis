from ollama import chat
import pandas as pd
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
import os
import re

# Configurations for better readability and maintainability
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
    # print("==================================DEBUG PRINT==================================\n")
    # print(df.head())
    # print(df.dtypes)
    return df

def calculate_order_metrics(row):
    """Calculate derived metrics for an order."""
    metrics = {}
    
    # Profitability metrics
    metrics['profit_margin'] = (row['Profit'] / row['Sales'] * 100) if row['Sales'] > 0 else 0
    metrics['is_profitable'] = "profitable" if row['Profit'] > 0 else "loss-making"
    
    # Discount impact
    metrics['discount_applied'] = row['Discount'] > 0
    metrics['discount_percentage'] = row['Discount'] * 100
    
    # Order value classification
    metrics['order_value'] = "high-value" if row['Sales'] > 500 else "medium-value" if row['Sales'] > 100 else "low-value"
    metrics['quantity_tier'] = "bulk-order" if row['Quantity'] > 10 else "standard-order" if row['Quantity'] > 1 else "single-item"
    
    return metrics


def create_text_documents(df, strategy="enhanced"):
    """
    Create text documents with multiple fine-tuning strategies:
    - 'basic': Simple transaction format
    - 'enhanced': Includes profitability metrics and order classification
    - 'detailed': Full context with insights and aggregations
    """
    documents = []
    
    for _, row in df.iterrows():
        metrics = calculate_order_metrics(row)
        
        if strategy == "basic":
            # Simple transaction format
            text = f"""
            Customer {row['Customer Name']} ordered {row['Quantity']}x {row['Product Name']} ({row['Category']}) on {row['Order Date']}.
            Sales: ${row['Sales']:.2f}, Profit: ${row['Profit']:.2f}, Discount: {metrics['discount_percentage']:.1f}%.
            Location: {row['City']}, {row['State']}, {row['Country']}.
            Shipping: {row['Ship Mode']} (shipped {row['Ship Date']}).
            """
        
        elif strategy == "enhanced":
            # Enhanced with profitability insights
            text = f"""
            ORDER TRANSACTION
            Order ID: {row['Order ID']}
            Customer: {row['Customer Name']}
            
            PRODUCT & QUANTITY
            Product: {row['Product Name']} ({row['Category']})
            Quantity: {row['Quantity']} ({metrics['quantity_tier']})
            
            FINANCIAL METRICS
            Sales Amount: ${row['Sales']:.2f}
            Profit Amount: ${row['Profit']:.2f}
            Profit Margin: {metrics['profit_margin']:.1f}% ({metrics['is_profitable']})
            Discount Applied: {metrics['discount_applied']} ({metrics['discount_percentage']:.1f}%)
            Order Classification: {metrics['order_value']}
            
            LOCATION & LOGISTICS
            Region: {row['Region']}
            Location: {row['City']}, {row['State']}, {row['Country']}
            Ship Mode: {row['Ship Mode']}
            Order Date: {row['Order Date']}
            Ship Date: {row['Ship Date']}
            """
        
        else:  # detailed strategy
            # Comprehensive format with context for analysis
            discount_info = f"with {metrics['discount_percentage']:.1f}% discount applied" if metrics['discount_applied'] else "no discount"
            
            text = f"""
            TRANSACTION RECORD
            
            CUSTOMER & ORDER DETAILS
            Customer: {row['Customer Name']}
            Order ID: {row['Order ID']}
            Order Date: {row['Order Date']}
            
            PRODUCT INFORMATION
            Product Name: {row['Product Name']}
            Category: {row['Category']}
            Sub-Category: {row['Sub-Category'] if 'Sub-Category' in row else 'N/A'}
            Quantity Ordered: {row['Quantity']} units ({metrics['quantity_tier']})
            
            SALES & PROFITABILITY ANALYSIS
            Transaction Revenue: ${row['Sales']:.2f} ({metrics['order_value']})
            Transaction Profit: ${row['Profit']:.2f}
            Profit Margin: {metrics['profit_margin']:.1f}% ({metrics['is_profitable']})
            Status: This is a {metrics['is_profitable']} transaction.
            
            PRICING & DISCOUNT INFORMATION
            Sale Price: ${row['Sales']:.2f}
            Discount Status: {discount_info}
            Discount Rate: {metrics['discount_percentage']:.1f}%
            
            GEOGRAPHIC & SHIPPING INFORMATION
            Region: {row['Region']}
            State: {row['State']}
            City: {row['City']}
            Country: {row['Country']}
            Shipping Method: {row['Ship Mode']}
            Shipping Date: {row['Ship Date']}
            Processing Time: Order placed on {row['Order Date']}, shipped on {row['Ship Date']}
            
            INSIGHTS & CLASSIFICATION
            - Order Value Class: {metrics['order_value']}
            - Order Type: {metrics['quantity_tier']}
            - Profitability: {metrics['is_profitable'].upper()}
            - Discount Incentive: {'Yes' if metrics['discount_applied'] else 'No'}
            """
        
        # Create document with comprehensive metadata for filtering & retrieval
        documents.append(
            Document(
                page_content=text.strip(),
                metadata={
                    "order_id": row["Order ID"],
                    "customer": row["Customer Name"],
                    "category": row["Category"],
                    "sub_category": row["Sub-Category"] if "Sub-Category" in row else "Unknown",
                    "region": row["Region"],
                    "state": row["State"],
                    "city": row["City"],
                    "country": row["Country"],
                    "sales": float(row["Sales"]),
                    "profit": float(row["Profit"]),
                    "profit_margin": round(metrics['profit_margin'], 2),
                    "is_profitable": metrics['is_profitable'],
                    "discount_applied": metrics['discount_applied'],
                    "order_value": metrics['order_value'],
                    "quantity_tier": metrics['quantity_tier'],
                    "ship_mode": row["Ship Mode"],
                    "order_date": str(row["Order Date"]),
                }
            )
        )

    return documents
# Chunk the data into smaller pieces to get better precision, i.e., results from the LLM
# TODO: refactor to go through all the sizes and validate does the results make any sense
def chunk_data(documents, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):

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

# Create prompt templates with different strategies
def create_prompt_template(strategy="zero-shot"):
    """
    Creates prompt templates based on different strategies:
    - zero-shot: Direct answer based on context (simplest)
    - few-shot: Examples provided before the actual question
    - chain-of-thought: Step-by-step reasoning required
    """
    strategies = {
        "zero-shot": """You are a retail sales analyst assistant. Answer questions about superstore sales data using ONLY the provided context.

Context:
{context}

Question:
{question}

Instructions:
- Use only the data provided above
- If information is insufficient, state that clearly
- Provide specific numbers and cite them""",
        
        "few-shot": """You are a retail sales analyst assistant. Answer questions about superstore sales data using ONLY the provided context.

Example 1:
Q: What was total sales for customer X?
A: Based on the data, customer X had total sales of $5,000 across 3 orders.

Example 2:
Q: Which category performed best?
A: Technology category generated the highest revenue at $45,000, followed by Furniture at $38,000.

Now answer this question:
Context:
{context}

Question:
{question}

Answer:""",
        
        "chain-of-thought": """You are a retail sales analyst assistant. Answer questions about superstore sales data using ONLY the provided context.

Context:
{context}

Question:
{question}

Instructions:
1. First, identify what data points are relevant to the question
2. Extract specific numbers from the context
3. Perform any necessary calculations
4. State your conclusion with supporting evidence

Answer step-by-step:""",
        
        "analytical": """You are a retail sales analyst assistant. Provide detailed analytical answers about superstore sales data.

Context:
{context}

Question:
{question}

Provide your answer with:
1. Direct answer to the question
2. Key metrics and numbers
3. Trends or patterns observed
4. Confidence level based on available data""",
    }
    
    template = strategies.get(strategy, strategies["zero-shot"])
 
    return PromptTemplate(template=template, input_variables=["context", "question"])

def select_prompt_strategy(question: str) -> str:
    """
    Selects the best prompt strategy based on the question type.
    - Analytical questions → chain-of-thought
    - Comparative questions → few-shot (with examples)
    - Simple factual questions → zero-shot
    - Complex multi-step questions → analytical
    """
    q_lower = question.lower()
    
    # Chain-of-thought for "why" and "how" questions
    if any(word in q_lower for word in ["why", "how", "explain", "reason"]):
        return "chain-of-thought"
    
    # Few-shot for comparison questions
    if any(word in q_lower for word in ["compare", "vs", "versus", "difference", "similar"]):
        return "few-shot"
    
    # Analytical for "what about", complex patterns
    if any(word in q_lower for word in ["trend", "pattern", "analysis", "performance", "growth", "decline"]):
        return "analytical"
    
    # Default zero-shot for simple factual questions
    return "zero-shot"

def normalize_query(question: str) -> str:
    cleaned = re.sub(r'[^a-z0-9 ]+', ' ', question.lower())
    return ' '.join(cleaned.split())


def query_has(q: str, *terms: str) -> bool:
    return all(term in q for term in terms)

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

    # Category analysis
    try:
        top_category = analyzer.most_revenue_by_category().head(3).to_string(index=False)
    except Exception:
        top_category = "Category revenue unavailable."

    # Comparative analysis
    try:
        tech_furn = analyzer.tech_vs_furniture_trends().to_string(index=False)
    except Exception:
        tech_furn = "Tech vs Furniture trends unavailable."

    summary = (
        "Based on analysis insights:\n"
        f"Sales trends by year:\n{trends}\n\n"
        f"Best region for sales: {best_region}\n\n"
        f"Top revenue categories:\n{top_category}\n\n"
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
    q = normalize_query(question)

    if "tech vs" in q or "technology vs furniture" in q or "furniture vs technology" in q or query_has(q, "technology", "furniture"):
        return analyzer.tech_vs_furniture_trends().to_string(index=False)
    if "west vs east" in q or "east vs west" in q or query_has(q, "east", "profit") or query_has(q, "west", "profit"):
        return analyzer.west_vs_east_profit().to_string(index=False)
    if "profit margin" in q or "margin trend" in q or "profit rate" in q:
        return analyzer.profit_margin_over_time().to_string(index=False)
    if query_has(q, "most", "revenue", "category") or "revenue by category" in q:
        return analyzer.most_revenue_by_category().to_string(index=False)
    if query_has(q, "highest", "profit", "sub") or "subcategory" in q or "sub category" in q:
        return analyzer.highest_profit_subcategories().to_string(index=False)
    if query_has(q, "discount", "category") or "discounted categories" in q or "most discounted" in q:
        return analyzer.most_frequently_discounted_categories().to_string(index=False)
    if "best region" in q or "highest region" in q or "top region" in q or query_has(q, "region", "sales"):
        return str(analyzer.best_region_for_sales())
    if query_has(q, "compare", "sales", "state") or "sales by state" in q:
        return analyzer.compare_sales_by_states().to_string(index=False)
    if query_has(q, "top", "cities", "sales") or query_has(q, "city", "sales"):
        return analyzer.top_cities_by_sales().to_string(index=False)
    if query_has(q, "highest", "sale") or query_has(q, "sale", "months") or "best month" in q:
        return analyzer.highest_sale_months().to_string(index=False)
    if "sales trends" in q or "sales trend" in q or "trend" in q or "trends" in q:
        return analyzer.sales_trends_over_years().to_string(index=False)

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
    
    # Select optimal prompt strategy based on question type
    strategy = select_prompt_strategy(query)
    print(f"--- Using '{strategy}' strategy ---")
    
    # Create prompt with selected strategy and generate answer
    prompt_template = create_prompt_template(strategy=strategy)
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
        df = self.df.copy()
        df['Year'] = df['Order Date'].dt.year
        trends = df.groupby('Year')['Sales'].sum().reset_index()
        return trends
    
    # Highest sale months across all years
    def highest_sale_months(self, top_n: int = 5) -> pd.DataFrame:
        if 'Order Date' not in self.df.columns:
            raise ValueError("Order Date column required")
        df = self.df.copy()
        df['Month'] = df['Order Date'].dt.month
        monthly_sales = df.groupby('Month')['Sales'].sum().reset_index()
        return monthly_sales.nlargest(top_n, 'Sales')
    
    # Profit margin over time
    def profit_margin_over_time(self, freq: str = 'M') -> pd.DataFrame:
        if 'Order Date' not in self.df.columns or 'Profit Margin' not in self.df.columns:
            raise ValueError("Order Date and Profit Margin columns required")
        df = self.df.copy()
        df.set_index('Order Date', inplace=True)
        margin_trend = df.resample(freq)['Profit Margin'].mean().reset_index()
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
        df = self.df.copy()
        state_sales = df.groupby('State')['Sales'].sum().reset_index().sort_values('Sales', ascending=False)
        return state_sales
    
    # Top cities by sales
    def top_cities_by_sales(self, top_n: int = 10) -> pd.DataFrame:
        if 'City' not in self.df.columns:
            raise ValueError("City column required")
        df = self.df.copy()
        city_sales = df.groupby('City')['Sales'].sum().reset_index().sort_values('Sales', ascending=False)
        return city_sales.head(top_n)
    
    # Comparative Analysis
    # Tech vs. Furniture sales trends over time
    def tech_vs_furniture_trends(self) -> pd.DataFrame:
        if 'Category' not in self.df.columns or 'Order Date' not in self.df.columns:
            raise ValueError("Category and Order Date columns required")
        df = self.df.copy()
        filtered = df[df['Category'].isin(['Technology', 'Furniture'])]
        filtered['Year'] = filtered['Order Date'].dt.year
        trends = filtered.groupby(['Year', 'Category'])['Sales'].sum().unstack().reset_index()
        return trends
    
    # West vs. East profit trends over time
    def west_vs_east_profit(self) -> pd.DataFrame:
        if 'Region' not in self.df.columns or 'Order Date' not in self.df.columns:
            raise ValueError("Region and Order Date columns required")
        df = self.df.copy()
        filtered = df[df['Region'].isin(['West', 'East'])]
        filtered['Year'] = filtered['Order Date'].dt.year
        trends = filtered.groupby(['Year', 'Region'])['Profit'].sum().unstack().reset_index()
        return trends
    
# Main function to run the app
def main():

    # This could be always refactored to be more modular, e.g. by creating a separate class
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

    # Example analysis queries that DataAnalyzer can answer directly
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
            model=OLLAMA_MODEL,
            analyzer=analyzer,
            analysis_summary=analysis_summary
        )
        print(f"\n--- Query: {query} ---")
        print(answer)
    

if __name__ == "__main__":
    main()
    