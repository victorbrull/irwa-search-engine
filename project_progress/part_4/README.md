# Part 4 – RAG, User Interface and Web Analytics

**Group:** U233738, U233436, U232597

**Repository:** https://github.com/victorbrull/irwa-search-engine — tag `IRWA-2026-part-4`

## Contents

The web application lives in the repository root (`web_app.py`, `myapp/`, `templates/`, `static/`), as the template asks.
This folder contains the scripts, results and report of Part 4.

| File | Content |
|---|---|
| `../../web_app.py` | Flask application: routes, analytics hooks, AI-summary endpoint |
| `../../myapp/search/search_engine.py` | `SearchEngine.search(query, method, top_k, in_stock_only, max_price, min_rating)`: Parts 1–3 pipeline + query understanding (price constraints), relaxed search and filters |
| `../../myapp/generation/rag.py` | RAG: the template baseline (unchanged) and our improved version (3 improvements) |
| `../../myapp/analytics/analytics_data.py` | Data collection, star-schema storage (in memory, optional JSON file), KPIs and charts of the dashboard |
| `../../templates/` | Pages: search (`index.html`), results, product details, dashboard, clicked products |
| `rag_compare.py` | Baseline vs improved RAG on the same queries → `results/rag_comparison.md` / `.json` (examples of the report) |
| `simulate_traffic.py` | Simulated visitors (different browsers/devices, missions, clicks with position bias, dwell time) to fill the dashboard |
| `test_part4.py` | Tests: query parsing, filters and ranking order, relaxed search, analytics (sessions, missions, dwell), RAG without results |
| `figures/` | Screenshots used in the report |
| `IRWA-2026-u233738-u233436-u232597-part-4.pdf`, `report.html` | Report (the PDF is the printed `report.html`) |

## How to run the web application

1. Environment, as in the previous parts (Python ≥ 3.12; we used **Python 3.13**, `scipy==1.18.1` does not install on 3.11):
   ```bash
   python3.13 -m venv irwa_venv
   source irwa_venv/bin/activate
   pip install -r requirements.txt
   ```
2. Data files in `data/` (not committed): `fashion_products_dataset.json` (and `validation_labels.csv` for the earlier parts).
   `data/processed_corpus.pkl` is created automatically the first time if it is missing (~40 s).
3. Configuration: copy `.env.example` to `.env` and put your **Groq API key** (free at https://console.groq.com/keys):
   ```bash
   cp .env.example .env      # then edit GROQ_API_KEY
   ```
   `.env` is in `.gitignore` and must never be committed. Model: `openai/gpt-oss-20b` (the template's
   `llama-3.1-8b-instant` is no longer served by Groq). Without a key everything works except the AI summary, which
   shows "RAG is not available".
4. Start the server from the repository root and open http://localhost:8088:
   ```bash
   python web_app.py
   ```
   Loading the corpus and building the index takes a few seconds; then each search takes ~10 ms.

## Using the application

| Page | URL | What it does |
|---|---|---|
| Search | `/` | Search box; **Options**: ranking method (our score, BM25, TF-IDF, word2vec), max price, min rating, only in stock, AI-summary mode (improved / baseline / off) |
| Results | `/search?search-query=...` | Ranked products (title, snippet, price, discount, rating, stock, brand, image, link to Flipkart, details) + AI summary (loaded after the page, so results appear immediately) |
| Product details | `/doc_details?pid=...` | Every field of the product; records the click (query, position) and the dwell time |
| Dashboard | `/dashboard` | KPIs and 13 charts with explanations |
| Clicked products | `/stats` | Simple list kept from the template |
| Raw analytics | `/api/analytics` | The four tables of the star schema as JSON |

Price limits can be written in the query: *"puma shoes under 1000"*, *"kurta between 300 and 800"*, *"jeans above 1500"*.

**Optional settings** (in `.env`): `ANALYTICS_FILE=data/analytics.json` keeps the analytics between runs (otherwise they
live in memory, as allowed by the statement); `GEOIP=1` looks up the country/city of public IP addresses with ip-api.com
(off by default because it sends the IP to a third party; local addresses are shown as "Local network").
With `DEBUG = True` Flask restarts when a source file changes, which empties the in-memory analytics.

## Reproducing the results of the report

```bash
cd project_progress/part_4
python test_part4.py                     # 7 tests, no API key needed
python rag_compare.py                    # needs GROQ_API_KEY; writes results/rag_comparison.md
python simulate_traffic.py --visitors 40 --seed 7     # with the server running; then open /dashboard
```

LLM answers can change slightly between runs (the improved mode uses temperature 0.2; the baseline uses the API default).
The dashboard figures of the report come from the simulated traffic (synthetic visitors), as explained in the report.
