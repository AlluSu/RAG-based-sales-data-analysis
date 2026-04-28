import hashlib
import json
import os
import shutil
from typing import Any

import pandas as pd
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import (
    CHROMA_DISTANCE_METRIC,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DOCUMENT_STRATEGY,
    EMBEDDING_MODEL,
    INDEX_METADATA_FILE,
    PERSIST_DIR,
)


INDEX_VERSION = "pure_rag_with_aggregate_summary_documents_v1"


def load_data(path_to_file: str) -> pd.DataFrame:
    """
    Load and lightly clean the Superstore CSV file.
    """
    df = pd.read_csv(path_to_file, encoding="latin1")

    # Clean column names
    df.columns = [col.strip() for col in df.columns]

    # Convert numeric columns safely
    numeric_columns = ["Sales", "Quantity", "Discount", "Profit"]
    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # Convert dates safely
    date_columns = ["Order Date", "Ship Date"]
    for col in date_columns:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    return df


def safe_value(row: pd.Series, column: str, default: Any = "Unknown") -> Any:
    """
    Safely read a value from a pandas row.
    """
    if column not in row:
        return default

    value = row[column]

    if pd.isna(value):
        return default

    return value


def format_date(value: Any) -> str:
    """
    Format pandas Timestamp values for readable text documents.
    """
    if pd.isna(value):
        return "Unknown"

    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")

    return str(value)


def calculate_order_metrics(row: pd.Series) -> dict:
    """
    Calculate derived row-level metrics for transaction documents.
    """
    sales = float(safe_value(row, "Sales", 0))
    profit = float(safe_value(row, "Profit", 0))
    discount = float(safe_value(row, "Discount", 0))
    quantity = float(safe_value(row, "Quantity", 0))

    profit_margin = (profit / sales * 100) if sales > 0 else 0

    if sales > 500:
        order_value = "high-value"
    elif sales > 100:
        order_value = "medium-value"
    else:
        order_value = "low-value"

    if quantity > 10:
        quantity_tier = "bulk-order"
    elif quantity > 1:
        quantity_tier = "standard-order"
    else:
        quantity_tier = "single-item"

    return {
        "profit_margin": profit_margin,
        "is_profitable": "profitable" if profit > 0 else "loss-making",
        "discount_applied": discount > 0,
        "discount_percentage": discount * 100,
        "order_value": order_value,
        "quantity_tier": quantity_tier,
    }


def create_text_documents(df: pd.DataFrame, strategy: str = DOCUMENT_STRATEGY) -> list[Document]:
    """
    Create transaction-level text documents.

    These are individual row-level descriptions.
    Aggregate analysis documents are created separately in
    create_aggregate_summary_documents().
    """
    documents = []

    for _, row in df.iterrows():
        metrics = calculate_order_metrics(row)

        order_date = format_date(safe_value(row, "Order Date"))
        ship_date = format_date(safe_value(row, "Ship Date"))

        customer_name = safe_value(row, "Customer Name")
        order_id = safe_value(row, "Order ID")
        product_name = safe_value(row, "Product Name")
        category = safe_value(row, "Category")
        sub_category = safe_value(row, "Sub-Category")
        quantity = safe_value(row, "Quantity", 0)
        sales = float(safe_value(row, "Sales", 0))
        profit = float(safe_value(row, "Profit", 0))
        region = safe_value(row, "Region")
        state = safe_value(row, "State")
        city = safe_value(row, "City")
        country = safe_value(row, "Country")
        ship_mode = safe_value(row, "Ship Mode")

        if strategy == "basic":
            text = f"""
TRANSACTION RECORD

Customer {customer_name} ordered {quantity} units of {product_name}.
Product category: {category}
Sub-category: {sub_category}
Order date: {order_date}
Sales: ${sales:.2f}
Profit: ${profit:.2f}
Discount: {metrics["discount_percentage"]:.1f}%
Location: {city}, {state}, {country}
Region: {region}
Shipping mode: {ship_mode}
Ship date: {ship_date}
""".strip()

        elif strategy == "enhanced":
            text = f"""
TRANSACTION RECORD

ORDER DETAILS
Order ID: {order_id}
Customer: {customer_name}
Order Date: {order_date}

PRODUCT DETAILS
Product Name: {product_name}
Category: {category}
Sub-Category: {sub_category}
Quantity Ordered: {quantity}
Quantity Tier: {metrics["quantity_tier"]}

FINANCIAL METRICS
Sales Amount: ${sales:.2f}
Profit Amount: ${profit:.2f}
Profit Margin: {metrics["profit_margin"]:.2f}%
Profitability Status: {metrics["is_profitable"]}
Discount Applied: {metrics["discount_applied"]}
Discount Percentage: {metrics["discount_percentage"]:.1f}%
Order Value Class: {metrics["order_value"]}

GEOGRAPHIC INFORMATION
Region: {region}
State: {state}
City: {city}
Country: {country}

SHIPPING INFORMATION
Ship Mode: {ship_mode}
Ship Date: {ship_date}
""".strip()

        else:
            text = f"""
DETAILED TRANSACTION ANALYSIS DOCUMENT

This transaction belongs to order {order_id}. Customer {customer_name}
ordered {quantity} units of {product_name}, which belongs to the
{category} category and {sub_category} sub-category.

The order date was {order_date}, and the shipment date was {ship_date}.
The shipping mode was {ship_mode}.

The transaction generated sales of ${sales:.2f} and profit of ${profit:.2f}.
The profit margin was {metrics["profit_margin"]:.2f}%.
This transaction is classified as {metrics["is_profitable"]}.
The discount percentage was {metrics["discount_percentage"]:.1f}%.
The order is classified as {metrics["order_value"]} and {metrics["quantity_tier"]}.

The customer location was {city}, {state}, {country}, in the {region} region.
""".strip()

        metadata = {
            "doc_type": "transaction",
            "order_id": str(order_id),
            "customer": str(customer_name),
            "category": str(category),
            "sub_category": str(sub_category),
            "region": str(region),
            "state": str(state),
            "city": str(city),
            "country": str(country),
            "sales": float(round(sales, 2)),
            "profit": float(round(profit, 2)),
            "profit_margin": float(round(metrics["profit_margin"], 2)),
            "discount_applied": bool(metrics["discount_applied"]),
            "order_value": str(metrics["order_value"]),
            "quantity_tier": str(metrics["quantity_tier"]),
            "ship_mode": str(ship_mode),
            "order_date": str(order_date),
        }

        documents.append(Document(page_content=text, metadata=metadata))

    return documents


def clean_table_for_text(table: pd.DataFrame) -> pd.DataFrame:
    """
    Round numeric columns so the retrieved context is readable.
    """
    cleaned = table.copy()

    for col in cleaned.select_dtypes(include="number").columns:
        cleaned[col] = cleaned[col].round(2)

    return cleaned


def add_summary_document(
    documents: list[Document],
    title: str,
    description: str,
    table: pd.DataFrame,
    analysis_type: str,
    keywords: str,
) -> None:
    """
    Add one aggregate summary document.

    These documents are the key change that makes the project pure RAG:
    the aggregate calculations happen before indexing, and query-time answering
    only uses retrieval + LLM.
    """
    table = clean_table_for_text(table)

    text = f"""
ANALYSIS SUMMARY DOCUMENT

Title:
{title}

Analysis Type:
{analysis_type}

Keywords:
{keywords}

Purpose:
{description}

Data Table:
{table.to_string(index=False)}

How to use this document:
Use this retrieved summary to answer business analysis questions.
Give a clear insight answer and include the most important numbers from the table.
Do not invent numbers that are not present in this document.
""".strip()

    metadata = {
        "doc_type": "analysis_summary",
        "analysis_type": analysis_type,
        "title": title,
    }

    documents.append(Document(page_content=text, metadata=metadata))


def create_aggregate_summary_documents(df: pd.DataFrame) -> list[Document]:
    """
    Create aggregate summary documents for analytical questions.

    This function uses pandas only during preprocessing. The resulting summaries
    are converted to text documents and stored in ChromaDB.

    At query time, the system retrieves these documents and sends them to the LLM.
    """
    df = df.copy()

    if "Order Date" not in df.columns:
        raise ValueError("Order Date column is required for aggregate summaries.")

    df["Order Date"] = pd.to_datetime(df["Order Date"], errors="coerce")
    df["Year"] = df["Order Date"].dt.year
    df["Month Number"] = df["Order Date"].dt.month
    df["Month"] = df["Order Date"].dt.month_name()

    documents: list[Document] = []

    # 1. Sales trend over years
    yearly = (
        df.groupby("Year", dropna=True)
        .agg(
            Sales=("Sales", "sum"),
            Profit=("Profit", "sum"),
            Transactions=("Order ID", "count"),
        )
        .reset_index()
        .sort_values("Year")
    )
    yearly["Profit Margin %"] = yearly["Profit"] / yearly["Sales"] * 100

    add_summary_document(
        documents=documents,
        title="Sales trend over the 4-year period",
        description="Yearly sales, profit, transaction count, and profit margin.",
        table=yearly,
        analysis_type="trend analysis",
        keywords="sales trend over 4 years yearly sales profit margin growth decline revenue trend",
    )

    # 2. Monthly seasonality
    monthly = (
        df.groupby(["Month Number", "Month"], dropna=True)
        .agg(
            Sales=("Sales", "sum"),
            Profit=("Profit", "sum"),
            Transactions=("Order ID", "count"),
        )
        .reset_index()
        .sort_values("Sales", ascending=False)
    )
    monthly["Profit Margin %"] = monthly["Profit"] / monthly["Sales"] * 100

    add_summary_document(
        documents=documents,
        title="Monthly sales seasonality and highest sales months",
        description="Monthly total sales, profit, transaction count, and profit margin. Highest months indicate possible seasonality.",
        table=monthly,
        analysis_type="seasonality analysis",
        keywords="highest sales months seasonality monthly sales month highest revenue seasonal pattern",
    )

    # 3. Category revenue
    category = (
        df.groupby("Category", dropna=True)
        .agg(
            Sales=("Sales", "sum"),
            Profit=("Profit", "sum"),
            Transactions=("Order ID", "count"),
        )
        .reset_index()
        .sort_values("Sales", ascending=False)
    )
    category["Profit Margin %"] = category["Profit"] / category["Sales"] * 100

    add_summary_document(
        documents=documents,
        title="Revenue and profit by product category",
        description="Sales, profit, transaction count, and profit margin by product category.",
        table=category,
        analysis_type="category analysis",
        keywords="category revenue product category most revenue highest sales category profit margin",
    )

    # 4. Sub-category profit margins
    subcategory = (
        df.groupby("Sub-Category", dropna=True)
        .agg(
            Sales=("Sales", "sum"),
            Profit=("Profit", "sum"),
            Transactions=("Order ID", "count"),
        )
        .reset_index()
    )
    subcategory["Profit Margin %"] = subcategory["Profit"] / subcategory["Sales"] * 100
    subcategory = subcategory.sort_values("Profit Margin %", ascending=False).head(10)

    add_summary_document(
        documents=documents,
        title="Highest profit margin sub-categories",
        description="Top sub-categories ranked by profit margin.",
        table=subcategory,
        analysis_type="subcategory profit margin analysis",
        keywords="sub-category subcategory highest profit margin most profitable sub-categories",
    )

    # 5. Frequently discounted products
    discounted = df[df["Discount"] > 0].copy()

    discounted_products = (
        discounted.groupby("Product Name", dropna=True)
        .agg(
            Discounted_Transactions=("Order ID", "count"),
            Average_Discount=("Discount", "mean"),
            Sales=("Sales", "sum"),
            Profit=("Profit", "sum"),
        )
        .reset_index()
    )

    discounted_products["Average Discount %"] = discounted_products["Average_Discount"] * 100
    discounted_products = discounted_products.drop(columns=["Average_Discount"])

    discounted_products = discounted_products.sort_values(
        ["Discounted_Transactions", "Average Discount %"],
        ascending=False,
    ).head(10)

    add_summary_document(
        documents=documents,
        title="Products frequently sold at a discount",
        description="Products ranked by number of discounted transactions and average discount percentage.",
        table=discounted_products,
        analysis_type="discount analysis",
        keywords="products frequently sold at a discount discounted products discount frequency average discount",
    )

    # 6. Regional sales performance
    region = (
        df.groupby("Region", dropna=True)
        .agg(
            Sales=("Sales", "sum"),
            Profit=("Profit", "sum"),
            Transactions=("Order ID", "count"),
        )
        .reset_index()
        .sort_values("Sales", ascending=False)
    )
    region["Profit Margin %"] = region["Profit"] / region["Sales"] * 100

    add_summary_document(
        documents=documents,
        title="Regional sales performance",
        description="Sales, profit, transaction count, and profit margin by region.",
        table=region,
        analysis_type="regional analysis",
        keywords="best region sales performance regional sales region highest sales profit",
    )

    # 7. State sales performance
    state = (
        df.groupby("State", dropna=True)
        .agg(
            Sales=("Sales", "sum"),
            Profit=("Profit", "sum"),
            Transactions=("Order ID", "count"),
        )
        .reset_index()
        .sort_values("Sales", ascending=False)
        .head(15)
    )

    add_summary_document(
        documents=documents,
        title="Top states by sales performance",
        description="Top states ranked by total sales, including profit and transaction count.",
        table=state,
        analysis_type="state comparison analysis",
        keywords="state sales performance compare states top states highest sales",
    )

    # 8. City sales performance
    city = (
        df.groupby("City", dropna=True)
        .agg(
            Sales=("Sales", "sum"),
            Profit=("Profit", "sum"),
            Transactions=("Order ID", "count"),
        )
        .reset_index()
        .sort_values("Sales", ascending=False)
        .head(15)
    )

    add_summary_document(
        documents=documents,
        title="Top cities by sales performance",
        description="Top cities ranked by total sales, including profit and transaction count.",
        table=city,
        analysis_type="city performance analysis",
        keywords="top cities sales performance city highest sales best cities",
    )

    # 9. Technology vs Furniture sales trends
    tech_furniture = (
        df[df["Category"].isin(["Technology", "Furniture"])]
        .groupby(["Year", "Category"], dropna=True)["Sales"]
        .sum()
        .unstack(fill_value=0)
        .reset_index()
        .sort_values("Year")
    )

    add_summary_document(
        documents=documents,
        title="Technology vs Furniture sales trends",
        description="Yearly sales comparison between Technology and Furniture categories.",
        table=tech_furniture,
        analysis_type="comparative category analysis",
        keywords="Technology vs Furniture sales trends compare technology furniture category trend",
    )

    # 10. West vs East profit comparison
    west_east = (
        df[df["Region"].isin(["West", "East"])]
        .groupby(["Year", "Region"], dropna=True)["Profit"]
        .sum()
        .unstack(fill_value=0)
        .reset_index()
        .sort_values("Year")
    )

    add_summary_document(
        documents=documents,
        title="West vs East profit comparison",
        description="Yearly profit comparison between the West and East regions.",
        table=west_east,
        analysis_type="comparative regional profit analysis",
        keywords="West vs East profit compare regions regional profit east west",
    )

    return documents


def chunk_data(
    documents: list[Document],
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    """
    Chunk transaction documents.

    Analysis summary documents are kept intact because they contain compact tables
    that should be retrieved as complete context.
    """
    doc_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
    )

    chunked_documents: list[Document] = []

    for doc in documents:
        if doc.metadata.get("doc_type") == "analysis_summary":
            chunked_documents.append(doc)
            continue

        if len(doc.page_content) > chunk_size:
            chunks = doc_splitter.split_documents([doc])
            chunked_documents.extend(chunks)
        else:
            chunked_documents.append(doc)

    return chunked_documents


def create_embeddings(model_name: str = EMBEDDING_MODEL):
    """
    Create HuggingFace embeddings.
    """
    return HuggingFaceEmbeddings(model_name=model_name)


def compute_file_hash(path_to_file: str) -> str:
    """
    Compute SHA-256 hash of the dataset file.
    Used to decide whether the vector index should be rebuilt.
    """
    hasher = hashlib.sha256()

    with open(path_to_file, "rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(8192), b""):
            hasher.update(chunk)

    return hasher.hexdigest()


def build_index_metadata(
    data_path: str,
    document_strategy: str,
    chunk_size: int,
    overlap: int,
    embedding_model: str,
    distance_metric: str,
    source_document_count: int,
    chunked_document_count: int,
) -> dict:
    """
    Build metadata used to determine if the Chroma index should be rebuilt.
    """
    return {
        "index_version": INDEX_VERSION,
        "data_path": os.path.abspath(data_path),
        "data_hash": compute_file_hash(data_path),
        "document_strategy": document_strategy,
        "chunk_size": chunk_size,
        "chunk_overlap": overlap,
        "embedding_model": embedding_model,
        "distance_metric": distance_metric,
        "source_document_count": source_document_count,
        "chunked_document_count": chunked_document_count,
    }


def load_index_metadata(persist_dir: str) -> dict | None:
    """
    Load stored index metadata.
    """
    metadata_path = os.path.join(persist_dir, INDEX_METADATA_FILE)

    if not os.path.exists(metadata_path):
        return None

    with open(metadata_path, "r", encoding="utf-8") as file_handle:
        return json.load(file_handle)


def save_index_metadata(persist_dir: str, metadata: dict) -> None:
    """
    Save index metadata.
    """
    os.makedirs(persist_dir, exist_ok=True)

    metadata_path = os.path.join(persist_dir, INDEX_METADATA_FILE)

    with open(metadata_path, "w", encoding="utf-8") as file_handle:
        json.dump(metadata, file_handle, indent=2)


def should_rebuild_index(persist_dir: str, expected_metadata: dict) -> bool:
    """
    Decide whether the vector database should be rebuilt.
    """
    if not os.path.exists(persist_dir):
        return True

    if not os.listdir(persist_dir):
        return True

    stored_metadata = load_index_metadata(persist_dir)

    if stored_metadata != expected_metadata:
        return True

    return False


def get_or_create_vector_store(
    embeddings,
    documents: list[Document],
    index_metadata: dict,
    persist_dir: str = PERSIST_DIR,
):
    """
    Create or load ChromaDB vector store.
    """
    if should_rebuild_index(persist_dir, index_metadata):
        if os.path.exists(persist_dir):
            shutil.rmtree(persist_dir)

        print(f"Creating new vector store in {persist_dir}")

        vector_storage = Chroma.from_documents(
            documents=documents,
            embedding=embeddings,
            persist_directory=persist_dir,
            collection_metadata={"hnsw:space": CHROMA_DISTANCE_METRIC},
        )

        save_index_metadata(persist_dir, index_metadata)

    else:
        print(f"Loading existing vector store from {persist_dir}")

        vector_storage = Chroma(
            persist_directory=persist_dir,
            embedding_function=embeddings,
        )

    return vector_storage