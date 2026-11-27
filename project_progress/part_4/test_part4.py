# Tests of Part 4 that do not need the API key or a running server.
#
#   python test_part4.py        # or: python -m pytest test_part4.py

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from myapp.analytics.analytics_data import AnalyticsData, parse_user_agent  # noqa: E402
from myapp.generation.rag import NO_GOOD, RAGGenerator  # noqa: E402
from myapp.search.search_engine import SearchEngine, parse_query  # noqa: E402

_ENGINE = None


def engine():
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = SearchEngine(data_path=os.path.join(ROOT, "data", "fashion_products_dataset.json"))
    return _ENGINE


def test_parse_query():
    assert parse_query("puma shoes under 500") == ("puma shoes", {"max_price": 500.0})
    assert parse_query("kurta between 800 and 300") == ("kurta", {"min_price": 300.0, "max_price": 800.0})
    assert parse_query("jeans above 1,000 rs") == ("jeans", {"min_price": 1000.0})
    assert parse_query("under armour tshirt") == ("under armour tshirt", {})   # no number: words are kept


def test_search_filters_and_order():
    r = engine().search("men slim jeans blue under 800", in_stock_only=True, min_rating=4, top_k=None)
    assert r.total > 0 and not r.relaxed
    for hit in r.hits:
        assert engine().price[hit.pid] <= 800 and engine().rating[hit.pid] >= 4
        assert not engine().out_of_stock[hit.pid]
    scores = [h.score for h in r.hits]
    assert scores == sorted(scores, reverse=True) and [h.rank for h in r.hits] == list(range(1, len(r.hits) + 1))


def test_relaxed_and_empty():
    assert engine().search("red silk saree").relaxed           # no product has the three words
    empty = engine().search("xyzzy")
    assert empty.total == 0 and empty.hits == []


def test_methods_share_the_matches():
    sets = {m: {h.pid for h in engine().search("women cotton kurta", method=m, top_k=None).hits}
            for m in SearchEngine.METHODS}
    assert len({frozenset(s) for s in sets.values()}) == 1     # AND retrieval: only the order changes


def test_analytics_session_mission_dwell():
    a = AnalyticsData()
    cookie = {}
    sid = a.get_session(cookie, "Mozilla/5.0 (iPhone; CPU iPhone OS 17_5 like Mac OS X) Mobile Safari", "127.0.0.1")
    assert a.sessions[sid]["device"] == "Mobile" and a.sessions[sid]["country"] == "Local network"
    q1 = a.save_query(sid, "men jeans", ["men", "jean"], "custom", {}, 10, False, 3.0, "improved")
    q2 = a.save_query(sid, "men slim jeans", ["men", "slim", "jean"], "custom", {}, 5, False, 3.0, "improved")
    q3 = a.save_query(sid, "red dress", ["red", "dress"], "custom", {}, 5, False, 3.0, "improved")
    assert a.queries[q1]["mission_id"] == a.queries[q2]["mission_id"] != a.queries[q3]["mission_id"]
    c1 = a.save_click(sid, "PID0000000000001", q2, 3)
    a.save_dwell(c1, 12.5)
    assert a.clicks[c1]["dwell_s"] == 12.5 and a.clicks[c1]["rank"] == 3
    k = a.kpis()
    assert k["sessions"] == 1 and k["queries"] == 3 and k["clicks"] == 1 and k["missions"] == 2
    assert sid == a.get_session(cookie, "same browser", "127.0.0.1")     # same cookie -> same session


def test_user_agent():
    assert parse_user_agent("Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/131.0 Safari/537.36")["os"] == "Windows"
    assert parse_user_agent("curl/8.7.1")["device"] == "Bot / script"


def test_rag_no_results_does_not_call_the_model():
    result = RAGGenerator().summarize("xyzzy", [], engine().search("xyzzy"), mode="improved")
    assert result["llm_called"] is False and result["text"].startswith(NO_GOOD)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} tests passed")
