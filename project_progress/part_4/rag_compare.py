# Baseline vs improved RAG on the same queries and the same retrieved products (examples for the report).
#
#   python rag_compare.py                 # default queries, writes results/rag_comparison.md and .json
#   python rag_compare.py "red dress under 700" "men leather jacket"
#
# Needs GROQ_API_KEY in the .env file of the repository root (see README). Every query is searched once with our
# score (Part 3); both RAG modes receive exactly the same ranked results, so the differences come only from the
# generation step.

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)

from dotenv import load_dotenv  # noqa: E402

load_dotenv(os.path.join(ROOT, ".env"))

from myapp.generation.rag import RAGGenerator  # noqa: E402
from myapp.search.load_corpus import load_corpus  # noqa: E402
from myapp.search.search_engine import SearchEngine  # noqa: E402

DEFAULT_QUERIES = [
    "women full sleeve sweatshirt cotton",     # validation query 1 of the project
    "men slim jeans blue",                     # validation query 2 of the project
    "puma shoes under 1000",                   # price constraint written in the query
    "red silk saree",                          # no product has every word: relaxed search
    "waterproof hiking boots for snow",        # need the collection cannot satisfy well
    "xyzzy",                                   # no results at all
]


def main() -> None:
    queries = sys.argv[1:] or DEFAULT_QUERIES
    corpus = load_corpus(os.path.join(ROOT, "data", "fashion_products_dataset.json"))
    engine = SearchEngine()
    rag = RAGGenerator(brands=engine.corpus["brand_full"].to_dict())
    rows = []
    for query in queries:
        search = engine.search(query, top_k=20)
        docs = [corpus[h.pid] for h in search.hits]
        row = {"query": query, "n_results": search.total, "relaxed": search.relaxed, "filters": search.filters,
               "top5": [f"{d.pid} | {d.title} | ₹{d.selling_price} | rating {d.average_rating}" for d in docs[:5]]}
        for mode in ("baseline", "improved"):
            result = rag.summarize(query, docs, search, mode=mode)
            row[mode] = result
            time.sleep(1.5)            # stay below the free-tier rate limit
        rows.append(row)
        print(f"== {query} ({search.total} results{', relaxed' if search.relaxed else ''})")
        print("-- baseline:\n" + row["baseline"]["text"] + "\n-- improved:\n" + row["improved"]["text"] + "\n")

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "rag_comparison.json"), "w") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False, default=str)
    with open(os.path.join(HERE, "results", "rag_comparison.md"), "w") as f:
        f.write(f"# Baseline vs improved RAG\n\nModel: {os.getenv('GROQ_MODEL', 'openai/gpt-oss-20b')} (Groq)\n\n")
        for row in rows:
            f.write(f"## {row['query']}\n\n{row['n_results']} results"
                    f"{' (relaxed search)' if row['relaxed'] else ''}; filters: {row['filters'] or 'none'}\n\n"
                    "Top 5 retrieved:\n\n" + "\n".join(f"- {t}" for t in row["top5"]) + "\n\n")
            for mode in ("baseline", "improved"):
                r = row[mode]
                f.write(f"### {mode.capitalize()} ({'LLM called' if r['llm_called'] else 'no LLM call'}, "
                        f"{r['latency_ms']:.0f} ms)\n\n{r['text']}\n\n")
    print("written results/rag_comparison.md and results/rag_comparison.json")


if __name__ == "__main__":
    main()
