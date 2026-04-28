from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from ollama import chat

import config


ANALYSIS_KEYWORDS = [
    "trend",
    "sales",
    "profit",
    "margin",
    "category",
    "sub-category",
    "subcategory",
    "region",
    "state",
    "city",
    "compare",
    "comparison",
    "technology",
    "furniture",
    "discount",
    "seasonality",
    "months",
    "highest",
    "best",
    "performance",
    "revenue",
]


def is_analysis_question(question: str) -> bool:
    """
    Detect whether the question is analytical.

    This does not calculate the answer. It only helps retrieval prioritize
    aggregate summary documents from the vector database.
    """
    q = question.lower()

    return any(keyword in q for keyword in ANALYSIS_KEYWORDS)


def deduplicate_documents(documents: list[Document]) -> list[Document]:
    """
    Remove duplicate retrieved documents while preserving order.
    """
    seen = set()
    unique_docs = []

    for doc in documents:
        key = (doc.page_content, tuple(sorted(doc.metadata.items())))

        if key not in seen:
            seen.add(key)
            unique_docs.append(doc)

    return unique_docs


def retrieve_documents(vector_store, query: str, k: int = 10) -> list[Document]:
    """
    Retrieve relevant context from the vector database.

    For analytical questions, this function first retrieves from documents with:
        doc_type = analysis_summary

    This is still pure RAG because the answer is not calculated here.
    The system only retrieves already-indexed documents from ChromaDB.
    """
    retrieved_docs: list[Document] = []

    if is_analysis_question(query):
        try:
            summary_docs = vector_store.similarity_search(
                query,
                k=min(6, k),
                filter={"doc_type": "analysis_summary"},
            )
            retrieved_docs.extend(summary_docs)

        except Exception as error:
            print(f"Warning: metadata-filtered retrieval failed: {error}")
            print("Falling back to normal similarity search.")

    remaining_k = max(k - len(retrieved_docs), 3)

    try:
        general_docs = vector_store.similarity_search(
            query,
            k=remaining_k,
        )
        retrieved_docs.extend(general_docs)

    except Exception as error:
        print(f"Vector retrieval failed: {error}")
        return retrieved_docs

    retrieved_docs = deduplicate_documents(retrieved_docs)

    return retrieved_docs[:k]


def create_prompt_template() -> PromptTemplate:
    """
    Prompt for pure RAG answer generation.
    """
    template = """
You are a retail sales analyst assistant.

Answer the user's question using ONLY the retrieved RAG context below.

The context may include:
- transaction-level sales records
- aggregate analysis summary documents
- tables with sales, profit, margin, category, region, month, or comparison data

Rules:
1. Do not invent numbers.
2. Use only numbers and facts present in the retrieved context.
3. Give a clear business insight answer, not only a raw table.
4. Include the most relevant numbers from the retrieved context.
5. If the retrieved context is insufficient, say that clearly.
6. Keep the answer concise and suitable for a project demo.

Retrieved RAG context:
{context}

User question:
{question}

Final answer:
"""

    return PromptTemplate(
        template=template,
        input_variables=["context", "question"],
    )


def generate_answer(
    prompt_template: PromptTemplate,
    context_docs: list[Document],
    question: str,
    model: str = config.OLLAMA_MODEL,
) -> str:
    """
    Generate the final answer using Ollama.
    """
    if not context_docs:
        return (
            "No relevant documents were retrieved from the vector database, "
            "so I cannot answer this question from the available RAG context."
        )

    context = "\n\n".join(
        [
            f"[Retrieved Document {i + 1}]\n"
            f"Metadata: {doc.metadata}\n"
            f"Content:\n{doc.page_content}"
            for i, doc in enumerate(context_docs)
        ]
    )

    prompt = prompt_template.format(
        context=context,
        question=question,
    )

    try:
        response = chat(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
        )

        return response["message"]["content"]

    except Exception as error:
        return (
            "LLM generation failed. Make sure Ollama is running and the model is installed.\n\n"
            f"Error: {error}\n\n"
            "You can install the model with:\n"
            f"ollama pull {model}"
        )


def retrieve_and_generate(
    vector_store,
    query: str,
    k: int = config.DEFAULT_K,
    model: str = config.OLLAMA_MODEL,
    verbose: bool = config.VERBOSE,
):
    """
    Full pure RAG query flow:
        query
        -> vector retrieval
        -> prompt construction
        -> LLM answer
    """
    retrieved_docs = retrieve_documents(
        vector_store=vector_store,
        query=query,
        k=k,
    )

    if verbose:
        print(f"\nRetrieved {len(retrieved_docs)} documents from ChromaDB.")

        for i, doc in enumerate(retrieved_docs, 1):
            print("\n" + "-" * 90)
            print(f"Retrieved document {i}")
            print(f"Metadata: {doc.metadata}")
            print("Preview:")
            print(doc.page_content[:600])
            print("-" * 90)

    prompt_template = create_prompt_template()

    answer = generate_answer(
        prompt_template=prompt_template,
        context_docs=retrieved_docs,
        question=query,
        model=model,
    )

    return answer, retrieved_docs