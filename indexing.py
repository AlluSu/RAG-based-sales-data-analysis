import hashlib
import json
import os
import shutil

import pandas as pd
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CHROMA_DISTANCE_METRIC,
    DOCUMENT_STRATEGY,
    EMBEDDING_MODEL,
    INDEX_METADATA_FILE,
    PERSIST_DIR,
)

# Load the data from the path, assuming it is a CSV file with appropriate encoding and locally on the machine
def load_data(path_to_file):
    df = pd.read_csv(path_to_file, encoding="latin1")
    return df

# Calculate derived metrics: aggregated and statistical summaries
def calculate_order_metrics(row):
    """Calculate derived metrics for an order."""
    metrics = {}

    metrics["profit_margin"] = (row["Profit"] / row["Sales"] * 100) if row["Sales"] > 0 else 0
    metrics["is_profitable"] = "profitable" if row["Profit"] > 0 else "loss-making"
    metrics["discount_applied"] = row["Discount"] > 0
    metrics["discount_percentage"] = row["Discount"] * 100
    metrics["order_value"] = "high-value" if row["Sales"] > 500 else "medium-value" if row["Sales"] > 100 else "low-value"
    metrics["quantity_tier"] = "bulk-order" if row["Quantity"] > 10 else "standard-order" if row["Quantity"] > 1 else "single-item"

    return metrics

# Create text documents, i.e., row-level descriptions with multiple fine-tuning strategies
def create_text_documents(df, strategy=DOCUMENT_STRATEGY):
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
            text = f"""
            Customer {row['Customer Name']} ordered {row['Quantity']}x {row['Product Name']} ({row['Category']}) on {row['Order Date']}.
            Sales: ${row['Sales']:.2f}, Profit: ${row['Profit']:.2f}, Discount: {metrics['discount_percentage']:.1f}%.
            Location: {row['City']}, {row['State']}, {row['Country']}.
            Shipping: {row['Ship Mode']} (shipped {row['Ship Date']}).
            """
        elif strategy == "enhanced":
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
        else:
            discount_info = f"with {metrics['discount_percentage']:.1f}% discount applied" if metrics["discount_applied"] else "no discount"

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
                    "profit_margin": round(metrics["profit_margin"], 2),
                    "is_profitable": metrics["is_profitable"],
                    "discount_applied": metrics["discount_applied"],
                    "order_value": metrics["order_value"],
                    "quantity_tier": metrics["quantity_tier"],
                    "ship_mode": row["Ship Mode"],
                    "order_date": str(row["Order Date"]),
                },
            )
        )

    return documents

# Chunk the text documents into smaller pieces with overlap to preserve context for better retrieval performance
def chunk_data(documents, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    doc_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)

    chunked_documents = []
    for doc in documents:
        if len(doc.page_content) > chunk_size:
            chunks = doc_splitter.split_documents([doc])
            chunked_documents.extend(chunks)
        else:
            chunked_documents.append(doc)

    return chunked_documents

# Create the vector embeddings / feature vectors using the specified HuggingFace model, which will be used for vector storage and retrieval
def create_embeddings(model_name=EMBEDDING_MODEL):
    return HuggingFaceEmbeddings(model_name=model_name)

# Build the index metadata, which includes the data file path, hash, document strategy, chunking parameters, and embedding model used.
# This metadata will be stored alongside the vector store to determine if the index needs to be rebuilt when the data or configuration changes.
def compute_file_hash(path_to_file: str) -> str:
    hasher = hashlib.sha256()
    with open(path_to_file, "rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()

# Build the index metadata, which includes the data file path, hash, document strategy, chunking parameters, and embedding model used. 
# This metadata will be stored alongside the vector store to determine if the index needs to be rebuilt when the data or configuration changes.
def build_index_metadata(
    data_path: str,
    document_strategy: str,
    chunk_size: int,
    overlap: int,
    embedding_model: str,
    distance_metric: str,
) -> dict:
    return {
        "data_path": os.path.abspath(data_path),
        "data_hash": compute_file_hash(data_path),
        "document_strategy": document_strategy,
        "chunk_size": chunk_size,
        "chunk_overlap": overlap,
        "embedding_model": embedding_model,
        "distance_metric": distance_metric,
    }

# Load the index metadata from the specified directory, which will be used to compare against the expected metadata to determine if the index needs to be rebuilt.
# If the metadata file does not exist, it returns None.
def load_index_metadata(persist_dir: str) -> dict | None:
    metadata_path = os.path.join(persist_dir, INDEX_METADATA_FILE)
    if not os.path.exists(metadata_path):
        return None

    with open(metadata_path, "r", encoding="utf-8") as file_handle:
        return json.load(file_handle)

# Save the index metadata to the specified directory, which will be used for future comparisons to determine if the index needs to be rebuilt when the data or configuration changes.
# It creates the directory if it does not exist and writes the metadata as a JSON file.
def save_index_metadata(persist_dir: str, metadata: dict) -> None:
    os.makedirs(persist_dir, exist_ok=True)
    metadata_path = os.path.join(persist_dir, INDEX_METADATA_FILE)
    with open(metadata_path, "w", encoding="utf-8") as file_handle:
        json.dump(metadata, file_handle, indent=2)

# Determine if the vector store index needs to be rebuilt by comparing the expected metadata with the stored metadata.
# If the directory does not exist or is empty, it returns True.
# If the stored metadata does not match the expected metadata, it returns True.
def should_rebuild_index(persist_dir: str, expected_metadata: dict) -> bool:
    if not os.path.exists(persist_dir) or not os.listdir(persist_dir):
        return True

    stored_metadata = load_index_metadata(persist_dir)
    return stored_metadata != expected_metadata

# Get or create the vector store based on the embeddings, documents, and index metadata.
# If the index needs to be rebuilt, it creates a new vector store and saves the metadata.
# Otherwise, it loads the existing vector store from disk.
def get_or_create_vector_store(embeddings, documents, index_metadata, persist_dir=PERSIST_DIR):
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
        vector_storage = Chroma(persist_directory=persist_dir, embedding_function=embeddings)
    return vector_storage
