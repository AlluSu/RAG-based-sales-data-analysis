from langchain_core.prompts import PromptTemplate
from ollama import chat
import pandas as pd
import config

# Retrieval function that takes a vector store, a query, and the number of top similar documents to retrieve (k).
# It uses the similarity_search method of the vector store to find the most relevant documents based on the query.
def retrieve_documents(vector_store, query, k=3):
    return vector_store.similarity_search(query, k=k)

# Create prompt templates based on different strategies to guide the language model in generating answers from the retrieved context.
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

# Select the best prompt strategy based on the question type to optimize the language model's response.
# It categorizes questions into analytical, comparative, simple factual, or complex multi-step and selects the appropriate strategy accordingly.
def select_prompt_strategy(question: str) -> str:
    """
    Selects the best prompt strategy based on the question type.
    - Analytical questions -> chain-of-thought
    - Comparative questions -> few-shot
    - Simple factual questions -> zero-shot
    - Complex multi-step questions -> analytical
    """
    if any(word in question.lower() for word in ["why", "how", "explain", "reason"]):
        return "chain-of-thought"

    if any(word in question.lower() for word in ["compare", "vs", "versus", "difference", "similar"]):
        return "few-shot"

    if any(word in question.lower() for word in ["trend", "pattern", "analysis", "performance", "growth", "decline"]):
        return "analytical"

    return "zero-shot"

def create_evidence_summary(question: str, exact_table: pd.DataFrame) -> str:
    """
    Dynamically extracts factual evidence from the exact analysis table.
    This does not hardcode answers. It reads whatever the table contains.
    """
    if exact_table is None or exact_table.empty:
        return "No exact evidence table was available."

    table = exact_table.copy()
    q = question.lower()

    lines = []

    numeric_cols = [
        col for col in [
            "Sales",
            "Profit",
            "Quantity",
            "Orders",
            "Profit Margin %",
            "Avg Discount %",
            "YoY Sales Growth %",
            "YoY Profit Growth %",
        ]
        if col in table.columns
    ]

    dimension_cols = [
        col for col in table.columns
        if col not in numeric_cols
    ]

    # Year trend evidence
    if "Year" in table.columns and "Sales" in table.columns:
        year_table = table.sort_values("Year")
        first = year_table.iloc[0]
        last = year_table.iloc[-1]

        sales_change = last["Sales"] - first["Sales"]
        sales_change_pct = (sales_change / first["Sales"]) * 100 if first["Sales"] != 0 else 0

        lines.append(
            f"Year range: {int(first['Year'])} to {int(last['Year'])}."
        )
        lines.append(
            f"Sales changed from ${first['Sales']:,.2f} to ${last['Sales']:,.2f}, "
            f"a change of ${sales_change:,.2f} ({sales_change_pct:.2f}%)."
        )

        if "Profit" in table.columns:
            profit_change = last["Profit"] - first["Profit"]
            profit_change_pct = (profit_change / first["Profit"]) * 100 if first["Profit"] != 0 else 0
            lines.append(
                f"Profit changed from ${first['Profit']:,.2f} to ${last['Profit']:,.2f}, "
                f"a change of ${profit_change:,.2f} ({profit_change_pct:.2f}%)."
            )

        if "YoY Sales Growth %" in table.columns:
            growth_table = year_table.dropna(subset=["YoY Sales Growth %"])
            if not growth_table.empty:
                best_growth = growth_table.loc[growth_table["YoY Sales Growth %"].idxmax()]
                weakest_growth = growth_table.loc[growth_table["YoY Sales Growth %"].idxmin()]

                lines.append(
                    f"Strongest YoY sales growth: {int(best_growth['Year'])} "
                    f"with {best_growth['YoY Sales Growth %']:.2f}%."
                )
                lines.append(
                    f"Weakest YoY sales growth: {int(weakest_growth['Year'])} "
                    f"with {weakest_growth['YoY Sales Growth %']:.2f}%."
                )

    # Generic ranking evidence
    ranking_dimension_cols = [
        col for col in dimension_cols
        if col not in ["Year", "Month"]
    ]

    if ranking_dimension_cols:
        main_dimension = ranking_dimension_cols[0]

        if "Sales" in table.columns:
            top_sales = table.sort_values("Sales", ascending=False).head(3)
            values = [
                f"{row[main_dimension]} (${row['Sales']:,.2f})"
                for _, row in top_sales.iterrows()
            ]
            lines.append(
                f"Top {main_dimension} by sales: " + ", ".join(values) + "."
            )

        if "Profit" in table.columns:
            top_profit = table.sort_values("Profit", ascending=False).head(3)
            values = [
                f"{row[main_dimension]} (${row['Profit']:,.2f})"
                for _, row in top_profit.iterrows()
            ]
            lines.append(
                f"Top {main_dimension} by profit: " + ", ".join(values) + "."
            )

        if "Profit Margin %" in table.columns:
            top_margin = table.sort_values("Profit Margin %", ascending=False).head(3)
            values = [
                f"{row[main_dimension]} ({row['Profit Margin %']:.2f}%)"
                for _, row in top_margin.iterrows()
            ]
            lines.append(
                f"Top {main_dimension} by profit margin: " + ", ".join(values) + "."
            )

    # Dynamic comparison evidence, e.g. Technology vs Furniture
    if "Category" in table.columns and "Sales" in table.columns:
        category_totals = (
            table.groupby("Category", as_index=False)
            .agg(
                Sales=("Sales", "sum"),
                Profit=("Profit", "sum") if "Profit" in table.columns else ("Sales", "sum"),
            )
            .sort_values("Sales", ascending=False)
        )

        values = [
            f"{row['Category']} sales ${row['Sales']:,.2f}, profit ${row['Profit']:,.2f}"
            for _, row in category_totals.iterrows()
        ]

        lines.append(
            "Category totals: " + "; ".join(values) + "."
        )

    return "\n".join(lines)


def create_exact_analysis_table(question: str, df: pd.DataFrame) -> pd.DataFrame:
    """
    Creates an exact pandas aggregation table based on the user's analytical question.
    This gives Ollama reliable numbers instead of asking it to calculate from retrieved chunks.
    """
    data = df.copy()

    data["Order Date"] = pd.to_datetime(data["Order Date"], errors="coerce")
    data = data.dropna(subset=["Order Date"])

    data["Year"] = data["Order Date"].dt.year
    data["Month"] = data["Order Date"].dt.month
    data["Month Name"] = data["Order Date"].dt.month_name()
    data["Year-Month"] = data["Order Date"].dt.to_period("M").astype(str)
    data["Discount Applied"] = data["Discount"] > 0

    q = question.lower()

    def aggregate(group_cols, sort_by="Sales", ascending=False, limit=None):
        table = (
            data.groupby(group_cols, dropna=False)
            .agg(
                Sales=("Sales", "sum"),
                Profit=("Profit", "sum"),
                Quantity=("Quantity", "sum"),
                Orders=("Order ID", "nunique"),
                Avg_Discount=("Discount", "mean"),
            )
            .reset_index()
        )

        table["Profit Margin %"] = (table["Profit"] / table["Sales"]) * 100
        table["Avg Discount %"] = table["Avg_Discount"] * 100
        table = table.drop(columns=["Avg_Discount"])

        table = table.sort_values(sort_by, ascending=ascending)

        if limit:
            table = table.head(limit)

        return table.round(2)

    # Technology vs Furniture comparison
    if "technology" in q and "furniture" in q:
        filtered = data[data["Category"].isin(["Technology", "Furniture"])]
        table = (
            filtered.groupby(["Year", "Category"], dropna=False)
            .agg(
                Sales=("Sales", "sum"),
                Profit=("Profit", "sum"),
                Quantity=("Quantity", "sum"),
                Orders=("Order ID", "nunique"),
                Avg_Discount=("Discount", "mean"),
            )
            .reset_index()
        )
        table["Profit Margin %"] = (table["Profit"] / table["Sales"]) * 100
        table["Avg Discount %"] = table["Avg_Discount"] * 100
        table = table.drop(columns=["Avg_Discount"])
        return table.sort_values(["Year", "Category"]).round(2)

    # West vs East comparison
    if "west" in q and "east" in q:
        filtered = data[data["Region"].isin(["West", "East"])]
        table = (
            filtered.groupby(["Region"], dropna=False)
            .agg(
                Sales=("Sales", "sum"),
                Profit=("Profit", "sum"),
                Quantity=("Quantity", "sum"),
                Orders=("Order ID", "nunique"),
                Avg_Discount=("Discount", "mean"),
            )
            .reset_index()
        )
        table["Profit Margin %"] = (table["Profit"] / table["Sales"]) * 100
        table["Avg Discount %"] = table["Avg_Discount"] * 100
        table = table.drop(columns=["Avg_Discount"])
        return table.sort_values("Profit", ascending=False).round(2)

    # Monthly seasonality
    if "month" in q or "seasonality" in q or "seasonal" in q:
        table = aggregate(["Month", "Month Name"], sort_by="Sales", ascending=False)
        return table

    # Profit margin over time
    if "profit margin" in q and ("time" in q or "changed" in q or "trend" in q):
        table = aggregate(["Year"], sort_by="Year", ascending=True)
        return table[["Year", "Sales", "Profit", "Profit Margin %", "Avg Discount %", "Orders"]]

    # Yearly sales trend
    if "trend" in q or "4-year" in q or "4 year" in q or "over time" in q:
        table = aggregate(["Year"], sort_by="Year", ascending=True)
        table["YoY Sales Growth %"] = table["Sales"].pct_change() * 100
        table["YoY Profit Growth %"] = table["Profit"].pct_change() * 100
        return table.round(2)

    # Category revenue
    if "category" in q and "sub" not in q:
        return aggregate(["Category"], sort_by="Sales", ascending=False)

    # Sub-category profitability
    if "sub-category" in q or "subcategories" in q or "sub-categories" in q:
        if "margin" in q:
            return aggregate(["Sub-Category"], sort_by="Profit Margin %", ascending=False, limit=15)
        return aggregate(["Sub-Category"], sort_by="Profit", ascending=False, limit=15)

    # Discounted products
    if "discount" in q and "product" in q:
        table = (
            data.groupby(["Product Name", "Category", "Sub-Category"], dropna=False)
            .agg(
                Sales=("Sales", "sum"),
                Profit=("Profit", "sum"),
                Transactions=("Order ID", "count"),
                Discounted_Transactions=("Discount Applied", "sum"),
                Avg_Discount=("Discount", "mean"),
            )
            .reset_index()
        )
        table["Discounted Transaction Share %"] = (
            table["Discounted_Transactions"] / table["Transactions"] * 100
        )
        table["Profit Margin %"] = (table["Profit"] / table["Sales"]) * 100
        table["Avg Discount %"] = table["Avg_Discount"] * 100
        table = table.drop(columns=["Avg_Discount"])
        return table.sort_values(
            ["Discounted Transaction Share %", "Transactions"],
            ascending=[False, False],
        ).head(15).round(2)

    # Region performance
    if "region" in q:
        return aggregate(["Region"], sort_by="Sales", ascending=False)

    # State performance
    if "state" in q:
        return aggregate(["State"], sort_by="Sales", ascending=False, limit=15)

    # City performance
    if "city" in q or "cities" in q:
        return aggregate(["City", "State"], sort_by="Sales", ascending=False, limit=15)

    # Default fallback
    table = aggregate(["Year"], sort_by="Year", ascending=True)
    table["YoY Sales Growth %"] = table["Sales"].pct_change() * 100
    return table.round(2)


def generate_answer(prompt_template, context_docs, question, model=config.OLLAMA_MODEL, exact_table=None):
    context = "\n\n".join(doc.page_content for doc in context_docs)

    if exact_table is not None:
        table_text = exact_table.to_string(index=False)
        evidence_summary = create_evidence_summary(question, exact_table)

        prompt = f"""
You are a senior retail sales analyst.

Question:
{question}

Exact evidence summary generated from pandas:
{evidence_summary}

Exact pandas analysis table:
{table_text}

Retrieved transaction context from vector database:
{context}

Critical rules:
- The exact evidence summary and pandas table are the source of truth for all numbers.
- Do not contradict the evidence summary or the pandas table.
- Do not invent years, categories, regions, cities, products, causes, market conditions, or numbers.
- Do not say values came from the vector database if they came from the pandas table.
- Do not make combined comparisons unless the evidence summary explicitly provides a combined comparison.
- Do not give causal explanations such as population, city effects, market demand, competition, or transportation unless directly supported by the provided evidence.
- Business insight must be based only on visible metrics such as sales, profit, profit margin, discount, quantity, orders, and growth.
- If the evidence does not explain why something happened, say that the data shows what happened but not the underlying cause.
- Use retrieved vector database context only as supporting examples, not as the numerical source of truth.
- If retrieved documents conflict with the pandas table, trust the pandas table.

Write the answer with these sections:
1. Direct answer
2. Evidence from the table
3. Trends, patterns, or comparison
4. Business insight
5. Confidence or limitation
"""
    else:
        prompt = prompt_template.format(context=context, question=question)

    response = chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        options={
            "temperature": 0,
            "top_p": 0.1,
        },
    )

    return response["message"]["content"]

def retrieve_and_generate(vector_store, query, k=3, model=config.OLLAMA_MODEL, df=None):
    retrieved_docs = retrieve_documents(vector_store, query, k)

    print(f"\n--- Retrieved {len(retrieved_docs)} documents ---")
    for i, doc in enumerate(retrieved_docs, 1):
        print(f"\nDoc {i}: {doc.page_content[:200]}...")

    strategy = select_prompt_strategy(query)
    print(f"--- Using '{strategy}' strategy ---")

    prompt_template = create_prompt_template(strategy=strategy)

    exact_table = None
    if df is not None:
        exact_table = create_exact_analysis_table(query, df)

    answer = generate_answer(
        prompt_template=prompt_template,
        context_docs=retrieved_docs,
        question=query,
        model=model,
        exact_table=exact_table,
    )

    return answer, retrieved_docs, exact_table
