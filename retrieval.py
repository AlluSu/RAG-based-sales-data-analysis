from langchain_core.prompts import PromptTemplate
from ollama import chat


def retrieve_documents(vector_store, query, k=3):
    return vector_store.similarity_search(query, k=k)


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
    - Analytical questions -> chain-of-thought
    - Comparative questions -> few-shot
    - Simple factual questions -> zero-shot
    - Complex multi-step questions -> analytical
    """
    q_lower = question.lower()

    if any(word in q_lower for word in ["why", "how", "explain", "reason"]):
        return "chain-of-thought"

    if any(word in q_lower for word in ["compare", "vs", "versus", "difference", "similar"]):
        return "few-shot"

    if any(word in q_lower for word in ["trend", "pattern", "analysis", "performance", "growth", "decline"]):
        return "analytical"

    return "zero-shot"


def generate_answer(prompt_template, context_docs, question, model="llama3.2"):
    context = "\n\n".join(doc.page_content for doc in context_docs)
    prompt = prompt_template.format(context=context, question=question)

    response = chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
    )

    return response["message"]["content"]


def retrieve_and_generate(vector_store, query, k=3, model="llama3.2"):
    retrieved_docs = retrieve_documents(vector_store, query, k)

    print(f"\n--- Retrieved {len(retrieved_docs)} documents ---")
    for i, doc in enumerate(retrieved_docs, 1):
        print(f"\nDoc {i}: {doc.page_content[:200]}...")

    strategy = select_prompt_strategy(query)
    print(f"--- Using '{strategy}' strategy ---")

    prompt_template = create_prompt_template(strategy=strategy)
    answer = generate_answer(prompt_template, retrieved_docs, query, model)

    return answer, retrieved_docs
