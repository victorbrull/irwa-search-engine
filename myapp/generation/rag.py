"""
Retrieval-Augmented Generation for the search results page (Part 4).

Two modes are available so that they can be compared (in the interface with the "AI summary" selector, and in the
report with `project_progress/part_4/rag_compare.py`):

* "baseline": the pipeline given with the project template, unchanged: the top 20 results as "PID + title" and a
  generic prompt.
* "improved": our version, with three improvements over the baseline:
    1. Rich product context: price, original price, discount, rating, stock, brand, key product details and a short
       description for a smaller number of products (8). The baseline only sends titles, so the model cannot talk
       about price, quality or availability, which is what a shopper compares.
    2. Query-aware, grounded prompt: the constraints understood by the search engine (price range, filters, relaxed
       search) are given to the model, the model may only recommend products of the list and must cite their PID,
       answer with a fixed short structure, and the temperature is low (0.2) so that answers are stable.
    3. "No good products" handling outside the model: with no results the model is not called at all (no cost, no
       invented product) and the user gets a concrete suggestion; when the search was relaxed the model is told
       that the products miss one of the words; and after the generation every PID in the answer is checked against
       the retrieved list, so a hallucinated product is detected and reported instead of shown as a recommendation.
"""
import os
import re
import time
from typing import Dict, List, Optional

from dotenv import load_dotenv
from groq import Groq

load_dotenv()  # take environment variables from .env

DEFAULT_ANSWER = "RAG is not available. Check your credentials (.env file) or account limits."
NO_GOOD = "There are no good products that fit the request based on the retrieved results."
DETAIL_KEYS = ("Fabric", "Fit", "Pattern", "Sleeve", "Color", "Ideal For", "Type", "Neck Type", "Occasion",
               "Closure", "Suitable For")


class RAGGenerator:

    # ------------------------------------------------------------------ baseline (template, unchanged)
    PROMPT_TEMPLATE = """
        You are an expert product advisor helping users choose the best option from retrieved e-commerce products.

        ## Instructions:
        1. Identify the single best product that matches the user's request.
        2. Present the recommendation clearly in this format:
        - Best Product: [Product PID] [Product Name]
        - Why: [Explain in plain language why this product is the best fit, referring to specific attributes like price, features, quality, or fit to user’s needs.]
        3. If there is another product that could also work, mention it briefly as an alternative.
        4. If no product is a good fit, return ONLY this exact phrase:
        "There are no good products that fit the request based on the retrieved results."

        ## Retrieved Products:
        {retrieved_results}

        ## User Request:
        {user_query}

        ## Output Format:
        - Best Product: ...
        - Why: ...
        - Alternative (optional): ...
    """

    # ------------------------------------------------------------------ improved prompt
    IMPROVED_PROMPT = """You are a shopping assistant for a fashion e-commerce site. You help the user choose among the
products that our search engine retrieved for their query. Use ONLY the information in the product list below.

## User query
{user_query}

## What the search engine understood
{constraints}

## Retrieved products (ranked by our search engine, best first)
{products}

## Rules
- Recommend only products from the list and always cite them with their PID in square brackets, e.g. [TSHFZ...].
- Check every explicit requirement of the query (type of product, gender, colour, material, size, price range).
  A product that clearly breaks one of them must not be the best choice.
- Prefer products that are in stock. Use price, discount and rating to compare. Never invent features or prices.
- If none of the products satisfies the request, answer exactly: "{no_good}" followed by one sentence suggesting how
  to change the query.
- Be brief (at most 120 words). Answer in the language of the query.

## Answer format
**Best choice:** [PID] product name, price, rating. One sentence on why it fits the query.
**Alternatives:** up to two other products, [PID] name, one short reason each (e.g. cheaper, better rated).
**Note:** only if relevant (e.g. out of stock, results that do not contain every word of the query).
"""

    def __init__(self, top_n_improved: int = 8, temperature: float = 0.2, brands: Optional[Dict[str, str]] = None):
        """
        :param top_n_improved: number of products given to the model in the improved mode
        :param temperature: sampling temperature of the improved mode (the baseline uses the API default)
        :param brands: {pid: full brand name}; the `brand` field of the dataset is often truncated ("True Bl"),
                       Part 1 recovered the full names from the URL
        """
        self.top_n_improved = top_n_improved
        self.temperature = temperature
        self.brands = brands or {}

    def _client(self):
        key = os.environ.get("GROQ_API_KEY")
        if not key or key.startswith("<"):
            raise RuntimeError("GROQ_API_KEY is not set")
        return Groq(api_key=key), os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")

    # ------------------------------------------------------------------ baseline
    def generate_response(self, user_query: str, retrieved_results: list, top_N: int = 20) -> str:
        """
        Baseline of the template: the top N results as "PID + title" and the generic prompt.
        :param retrieved_results: objects with `pid` and `title`, in ranking order
        """
        try:
            client, model_name = self._client()
            formatted_results = "\n".join(
                [f"- PID: {res.pid}, Title: {res.title}" for res in retrieved_results[:top_N]]
            )
            prompt = self.PROMPT_TEMPLATE.format(retrieved_results=formatted_results, user_query=user_query)
            chat_completion = client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}], model=model_name)
            return chat_completion.choices[0].message.content
        except Exception as e:
            print(f"Error during RAG generation: {e}")
            return DEFAULT_ANSWER

    # ------------------------------------------------------------------ improved
    def product_card(self, doc, rank: int) -> str:
        """One compact block of text per product with the fields a shopper compares (improvement 1)."""
        def money(v):
            return "unknown" if v is None else f"₹{v:,.0f}"
        details = doc.product_details or {}
        key_details = "; ".join(f"{k}: {details[k]}" for k in DETAIL_KEYS if details.get(k))
        description = re.sub(r"\s+", " ", doc.description or "").strip()
        if len(description) > 220:
            description = description[:220].rsplit(" ", 1)[0] + "…"
        brand = self.brands.get(doc.pid) or doc.brand or "unknown"
        lines = [
            f"{rank}. [{doc.pid}] {doc.title}",
            f"   brand: {brand} | price: {money(doc.selling_price)}"
            f" (was {money(doc.actual_price)}, {doc.discount:.0f}% off)" if doc.discount is not None else
            f"   brand: {brand} | price: {money(doc.selling_price)}",
            f"   rating: {doc.average_rating if doc.average_rating is not None else 'no ratings'}"
            f" | {'OUT OF STOCK' if doc.out_of_stock else 'in stock'} | {doc.sub_category or ''}",
        ]
        if key_details:
            lines.append(f"   details: {key_details}")
        if description:
            lines.append(f"   description: {description}")
        return "\n".join(lines)

    @staticmethod
    def describe_constraints(search) -> str:
        """Constraints understood by the search engine, written for the model (improvement 2)."""
        if search is None:
            return "- nothing special"
        parts = [f"- searched terms (after stemming): {', '.join(search.terms) or 'none'}"]
        f = search.filters
        if "min_price" in f or "max_price" in f:
            low = f"₹{f['min_price']:,.0f}" if "min_price" in f else "any"
            high = f"₹{f['max_price']:,.0f}" if "max_price" in f else "any"
            parts.append(f"- price range: {low} to {high} (every listed product already satisfies it)")
        if f.get("in_stock_only"):
            parts.append("- the user only wants products in stock")
        if "min_rating" in f:
            parts.append(f"- minimum rating: {f['min_rating']}")
        if search.relaxed:
            parts.append("- WARNING: no product contained every word of the query; the list contains products that "
                         "miss one of the words, so check carefully which requirement each one breaks")
        parts.append(f"- {search.total} products matched in total; the best {min(search.total, 8)} are listed")
        return "\n".join(parts)

    def generate_improved(self, user_query: str, docs: List, search=None) -> Dict[str, object]:
        """
        Improved RAG.
        :param user_query: query typed by the user
        :param docs: retrieved documents (objects with pid, title, description, brand, prices, rating...) in order
        :param search: SearchResponse of the search engine (constraints, relaxed flag, totals)
        :return: {"text", "mode", "llm_called", "invalid_pids", "n_products", "latency_ms"}
        """
        start = time.time()
        result = {"mode": "improved", "llm_called": False, "invalid_pids": [], "n_products": 0, "latency_ms": 0.0}
        # improvement 3a: no results -> no call to the model
        if not docs:
            filters = getattr(search, "filters", {}) or {}
            tip = ("remove the price or rating filters" if filters else
                   "use fewer or more general words (e.g. 'men jeans' instead of a full description)")
            result["text"] = f"{NO_GOOD} Try to {tip}."
            result["latency_ms"] = (time.time() - start) * 1000
            return result
        chosen = docs[:self.top_n_improved]
        result["n_products"] = len(chosen)
        prompt = self.IMPROVED_PROMPT.format(
            user_query=user_query, constraints=self.describe_constraints(search),
            products="\n".join(self.product_card(d, i) for i, d in enumerate(chosen, 1)), no_good=NO_GOOD)
        try:
            client, model_name = self._client()
            extra = {}
            if "gpt-oss" in model_name:
                # reasoning model: keep the hidden reasoning short so that it does not use up the answer tokens
                extra["reasoning_effort"] = "low"
            completion = client.chat.completions.create(
                messages=[{"role": "system", "content": "You only use the product data you are given."},
                          {"role": "user", "content": prompt}],
                model=model_name, temperature=self.temperature, max_tokens=1200, **extra)
            text = (completion.choices[0].message.content or "").strip()
            if not text:
                raise RuntimeError("empty answer from the model")
            result["llm_called"] = True
        except Exception as e:
            print(f"Error during RAG generation: {e}")
            result["text"] = DEFAULT_ANSWER
            result["latency_ms"] = (time.time() - start) * 1000
            return result
        # improvement 3b: every cited PID must be one of the retrieved products
        valid = {d.pid for d in docs}
        cited = set(re.findall(r"\b[A-Z0-9]{16}\b", text))
        result["invalid_pids"] = sorted(cited - valid)
        if result["invalid_pids"]:
            text += ("\n\n⚠ The answer mentions product codes that are not in the results "
                     f"({', '.join(result['invalid_pids'])}); ignore those recommendations.")
        result["text"] = text
        result["latency_ms"] = (time.time() - start) * 1000
        return result

    def summarize(self, user_query: str, docs: List, search=None, mode: str = "improved") -> Dict[str, object]:
        """Entry point used by the web application: run the selected mode and return a uniform dict."""
        if mode == "off":
            return {"mode": "off", "text": "", "llm_called": False, "invalid_pids": [], "n_products": 0, "latency_ms": 0.0}
        if mode == "baseline":
            start = time.time()
            text = self.generate_response(user_query, docs) if docs else self.generate_response(user_query, [])
            return {"mode": "baseline", "text": text, "llm_called": text != DEFAULT_ANSWER, "invalid_pids": [],
                    "n_products": min(len(docs), 20), "latency_ms": (time.time() - start) * 1000}
        return self.generate_improved(user_query, docs, search)
