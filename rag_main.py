import os
import google.generativeai as genai
from pymilvus import MilvusClient
from hybrid import DB_PATH, perform_search

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = "gemini-1.5-flash"

genai.configure(api_key=GEMINI_API_KEY)
_gemini = genai.GenerativeModel(GEMINI_MODEL)


def _hits_to_context(hits: list, label: str) -> str:
    parts = []
    for hit in hits:
        entity = hit.get("entity", hit) if isinstance(hit, dict) else hit.entity
        content = entity.get("content", "")
        ticker = entity.get("ticker", "")
        year = entity.get("year", "")
        quarter = entity.get("quarter", "")
        parts.append(f"[{label} | {ticker} {year} {quarter}]\n{content}")
    return "\n\n".join(parts)


def rag_query(query: str, top_k: int = 5) -> str:
    client = MilvusClient(DB_PATH)

    text_hits = perform_search(client, query, "text_chunks", top_k=top_k)
    table_hits = perform_search(client, query, "table_chunks", top_k=top_k)

    client.close()

    text_context = _hits_to_context(text_hits, "TEXT")
    table_context = _hits_to_context(table_hits, "TABLE")

    context = "\n\n".join(filter(None, [text_context, table_context]))

    prompt = f"""You are an expert financial analyst with deep knowledge of SEC filings.

The context below is extracted from official SEC Form 10-Q filings (Quarterly Reports) submitted to the
United States Securities and Exchange Commission (SEC). These filings contain audited financial data,
management discussion & analysis (MD&A), risk factors, balance sheets, income statements, cash flow
statements, and earnings commentary for publicly traded companies.

Each context block is tagged with its source type (TEXT or TABLE), company ticker, fiscal year, and quarter.
TEXT blocks contain narrative paragraphs from the 10-Q. TABLE blocks contain structured financial data
such as revenue breakdowns, segment results, or balance sheet line items.

Ticker reference — use these to resolve company names in the context:
  AAPL        → Apple Inc.
  AAPL:2023:Q1 → Apple Inc. 2023 Q1 details
  NVDA        → NVIDIA Corporation (NASDAQ: NVDA)
  AMZN        → Amazon.com, Inc. (NASDAQ: AMZN)
  MSFT        → Microsoft Corporation
  INTC        → Intel Corporation (NASDAQ: INTC)

Your task:
1. Read all provided context blocks carefully — both text and tables.
2. Synthesize the information to give a precise, well-reasoned answer to the question.
3. When referencing numbers, always state the company, period (e.g. Q1 2023), and unit (millions/billions).
4. If multiple quarters or companies are relevant, compare them.
5. If the exact figure is not stated but can be reasonably inferred from the context (e.g. calculated from
   a table row), perform the calculation and explain your reasoning.
6. Only say you cannot answer if the topic is completely absent from the context — do not refuse when
   partial information exists; instead reason from what is available.

=== RETRIEVED CONTEXT (from SEC 10-Q filings) ===
{context}

=== ANALYST QUESTION ===
{query}

=== ANSWER ==="""

    response = _gemini.generate_content(prompt)
    answer = response.text
    print(answer)
    return answer


if __name__ == "__main__":
    query = input("Enter your question: ")
    rag_query(query)
