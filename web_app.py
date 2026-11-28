import os
import re
import time
from json import JSONEncoder

from dotenv import load_dotenv
from flask import Flask, abort, g, jsonify, redirect, render_template, request, session, url_for

from myapp.analytics.analytics_data import AnalyticsData
from myapp.generation.rag import RAGGenerator
from myapp.search.load_corpus import load_corpus
from myapp.search.objects import StatsDocument
from myapp.search.search_engine import SearchEngine

load_dotenv()  # take environment variables from .env


# *** for using method to_json in objects ***
def _default(self, obj):
    return getattr(obj.__class__, "to_json", _default.default)(obj)
_default.default = JSONEncoder().default
JSONEncoder.default = _default
# end lines ***for using method to_json in objects ***


# instantiate the Flask application
app = Flask(__name__)
# random 'secret_key' is used for persisting data in secure cookie
app.secret_key = os.getenv("SECRET_KEY", "irwa-dev-secret")
app.config["SESSION_COOKIE_NAME"] = os.getenv("SESSION_COOKIE_NAME", "IRWA_SEARCH_ENGINE")

ROOT = os.path.dirname(os.path.realpath(__file__))
DATA_FILE = os.path.join(ROOT, os.getenv("DATA_FILE_PATH", "data/fashion_products_dataset.json"))
ANALYTICS_FILE = os.getenv("ANALYTICS_FILE")      # optional persistence of the analytics (JSON), off by default

# load the documents (for display) and build the search engine of Parts 1-3 (for retrieval and ranking)
corpus = load_corpus(DATA_FILE)
print("\nCorpus is loaded...", len(corpus), "documents")
search_engine = SearchEngine(data_path=DATA_FILE)
brand_full = search_engine.corpus["brand_full"].to_dict()
rag_generator = RAGGenerator(brands=brand_full)
analytics_data = AnalyticsData()
if ANALYTICS_FILE and os.path.exists(ANALYTICS_FILE):
    analytics_data.load(ANALYTICS_FILE)

# last searches, so that the AI summary can be computed after the results page is shown (query_id -> data)
search_cache = {}

RAG_MODES = {"improved": "Improved", "baseline": "Baseline", "off": "Off"}


# ---------------------------------------------------------------- helpers
def snippet(text: str, terms, length: int = 220) -> str:
    """
    Dynamic snippet: the window of the description with most query terms (stems matched as word prefixes),
    so that the user sees why the product was retrieved. Falls back to the beginning of the text.
    """
    text = re.sub(r"\s+", " ", text or "").strip()
    if len(text) <= length or not terms:
        return text[:length] + ("…" if len(text) > length else "")
    words = text.split(" ")
    stems = [t.lower() for t in terms]
    hits = [any(w.lower().strip(".,!?;:()").startswith(s) for s in stems) for w in words]
    best, best_i, window = -1, 0, 35
    for i in range(0, max(1, len(words) - window + 1)):
        score = sum(hits[i:i + window])
        if score > best:
            best, best_i = score, i
    chunk = " ".join(words[best_i:best_i + window])
    return ("…" if best_i > 0 else "") + chunk[:length] + ("…" if best_i + window < len(words) else "")


def result_view(hit, terms, query_id):
    """Everything the results page shows for one hit."""
    doc = corpus[hit.pid]
    return {
        "rank": hit.rank, "score": round(hit.score, 3), "pid": doc.pid, "title": doc.title,
        "snippet": snippet(doc.description, terms), "has_description": bool(doc.description),
        "brand": brand_full.get(doc.pid) or doc.brand, "sub_category": doc.sub_category,
        "price": doc.selling_price, "actual_price": doc.actual_price, "discount": doc.discount,
        "rating": doc.average_rating, "out_of_stock": doc.out_of_stock, "url": doc.url,
        "image": (doc.images or [None])[0],
        "details_url": url_for("doc_details", pid=doc.pid, qid=query_id, rank=hit.rank),
        "fabric": (doc.product_details or {}).get("Fabric"), "color": (doc.product_details or {}).get("Color"),
    }


def parse_float(value):
    try:
        return float(value) if value not in (None, "") else None
    except ValueError:
        return None


# ---------------------------------------------------------------- analytics hooks
@app.before_request
def before_request():
    g.start = time.time()
    # static files, unknown URLs (e.g. /favicon.ico, 404) and the raw data export are not usage of the site
    if request.endpoint in (None, "static", "analytics_export"):
        return
    session.permanent = True     # the visitor id survives browser restarts (research missions)
    ip = request.headers.get("X-Forwarded-For", request.remote_addr or "").split(",")[0].strip()
    g.session_id = analytics_data.get_session(session, request.headers.get("User-Agent", ""), ip)


@app.after_request
def after_request(response):
    if request.endpoint != "static" and getattr(g, "session_id", None):
        analytics_data.log_request(g.session_id, request.method, request.path, request.endpoint,
                                   response.status_code, request.referrer, (time.time() - g.start) * 1000)
        if ANALYTICS_FILE:
            analytics_data.save(ANALYTICS_FILE)
    return response


# ---------------------------------------------------------------- pages
@app.route('/')
def index():
    return render_template('index.html', page_title="Welcome", methods=SearchEngine.METHOD_NAMES,
                           rag_modes=RAG_MODES, form={})


@app.route('/search', methods=['GET', 'POST'])
def search_form_post():
    form = request.form if request.method == "POST" else request.args
    search_query = (form.get('search-query') or "").strip()
    if not search_query:
        return redirect(url_for("index"))
    method = form.get("method", "custom")
    rag_mode = form.get("rag", "improved")
    if rag_mode not in RAG_MODES:
        rag_mode = "improved"
    top_k = int(form.get("top") or 20)
    in_stock = form.get("in_stock") in ("1", "on", "true")
    max_price = parse_float(form.get("max_price"))
    min_rating = parse_float(form.get("min_rating"))

    response = search_engine.search(search_query, method=method, top_k=top_k, in_stock_only=in_stock,
                                    max_price=max_price, min_rating=min_rating)
    query_id = analytics_data.save_query(g.session_id, search_query, response.terms, response.method,
                                         response.filters, response.total, response.relaxed,
                                         response.elapsed_ms, rag_mode)
    results = [result_view(h, response.terms, query_id) for h in response.hits]
    search_cache[query_id] = {"query": search_query, "response": response, "rag_mode": rag_mode}
    session['last_search_query'] = search_query
    session['last_query_id'] = query_id

    form_state = {"q": search_query, "method": response.method, "rag": rag_mode, "in_stock": in_stock,
                  "max_price": form.get("max_price", ""), "min_rating": form.get("min_rating", ""), "top": top_k}
    more_url = url_for("search_form_post", **{"search-query": search_query, "method": response.method, "rag": "off",
                                               "in_stock": "1" if in_stock else "", "max_price": form.get("max_price", ""),
                                               "min_rating": form.get("min_rating", ""), "top": top_k + 20})
    return render_template('results.html', page_title="Results", results_list=results, found_counter=response.total,
                           search=response, query_id=query_id, rag_mode=rag_mode, form=form_state,
                           methods=SearchEngine.METHOD_NAMES, rag_modes=RAG_MODES, more_url=more_url)


@app.route('/api/rag/<int:query_id>')
def rag_summary(query_id):
    """AI summary of a search, requested by the results page after it is displayed."""
    cached = search_cache.get(query_id)
    if cached is None:
        abort(404)
    mode = request.args.get("mode", cached["rag_mode"])
    docs = [corpus[h.pid] for h in cached["response"].hits]
    result = rag_generator.summarize(cached["query"], docs, cached["response"], mode=mode)
    analytics_data.queries[query_id]["rag_latency_ms"] = round(result["latency_ms"], 1)
    analytics_data.queries[query_id]["rag_invalid_pids"] = len(result["invalid_pids"])
    return jsonify(result)


@app.route('/doc_details', methods=['GET'])
def doc_details():
    """Product page: every field of the document. Records the click (query, rank) for the analytics."""
    pid = request.args.get("pid")
    if pid not in corpus:
        abort(404)
    qid = request.args.get("qid", type=int)
    rank = request.args.get("rank", type=int)
    click_id = analytics_data.save_click(g.session_id, pid, qid, rank)
    doc = corpus[pid]
    query = analytics_data.queries.get(qid, {}).get("query") if qid else None
    back_url = url_for("search_form_post", **{"search-query": query}) if query else url_for("index")
    return render_template('doc_details.html', page_title=doc.title, doc=doc, brand_full=brand_full.get(pid),
                           click_id=click_id, query=query, rank=rank, back_url=back_url)


@app.route('/track/dwell', methods=['POST'])
def track_dwell():
    """Receives the dwell time sent by the product page (navigator.sendBeacon) when the user leaves it."""
    data = request.get_json(silent=True, force=True) or {}
    try:
        analytics_data.save_dwell(int(data.get("click_id")), float(data.get("seconds")))
    except (TypeError, ValueError):
        pass
    return ("", 204)


@app.route('/stats', methods=['GET'])
def stats():
    """Simple list of the clicked products (kept from the template)."""
    docs = []
    for doc_id, count in analytics_data.fact_clicks.items():
        row = corpus[doc_id]
        docs.append(StatsDocument(pid=row.pid, title=row.title, description=row.description, url=row.url, count=count))
    docs.sort(key=lambda doc: doc.count, reverse=True)
    return render_template('stats.html', page_title="Stats", clicks_data=docs)


@app.route('/dashboard', methods=['GET'])
def dashboard():
    """Analytics dashboard: key indicators, charts with explanations and the latest activity."""
    frames = analytics_data.frames()
    recent = frames["queries"].sort_values("ts", ascending=False).head(15) if len(frames["queries"]) else None
    recent_rows = [] if recent is None else [
        {"time": time.strftime("%H:%M:%S", time.localtime(r.ts)), "query": r.query, "method": r.method,
         "n_results": r.n_results, "relaxed": r.relaxed, "mission": r.mission_id.split("-")[-1],
         "session": r.session_id[:6]} for r in recent.itertuples()]
    return render_template('dashboard.html', page_title="Dashboard", kpis=analytics_data.kpis(),
                           charts=analytics_data.charts(corpus), recent=recent_rows,
                           persistence=bool(ANALYTICS_FILE))


@app.route('/api/analytics')
def analytics_export():
    """The four tables of the star schema as JSON (for checking the data model or analysing it elsewhere)."""
    frames = analytics_data.frames()
    return jsonify({name: df.astype(object).where(df.notna(), None).to_dict(orient="records")
                    for name, df in frames.items()})


if __name__ == "__main__":
    app.run(port=8088, host="0.0.0.0", threaded=False, debug=os.getenv("DEBUG") == "True")
