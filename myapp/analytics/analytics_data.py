"""
Web analytics of the search engine (Part 4): data collection, storage and the indicators of the dashboard.

Data model (star schema, stored in memory; optionally saved to a JSON file, see `save` / `load`):

    dim_session  (session_id PK, visitor_id, started_at, last_seen, ip, country, city, user_agent,
                  browser, browser_version, os, device, n_requests)
    fact_request (request_id PK, session_id FK, ts, method, path, endpoint, status, referrer, latency_ms)
    fact_query   (query_id PK, session_id FK, mission_id, ts, query, n_words, n_terms, terms, method, filters,
                  n_results, relaxed, zero_results, latency_ms, rag_mode, hour, weekday)
    fact_click   (click_id PK, session_id FK, query_id FK, pid FK -> corpus, rank, ts, dwell_s)

The document dimension is the product corpus itself (pid -> title, brand, price, ...).

Sessions
    * physical session ("sit-down"): a new session_id starts after `session_timeout_min` minutes of inactivity;
    * visitor: a long-lived id kept in the (permanent) Flask session cookie, so a visitor can have several sessions
      (research missions span several sit-downs);
    * mission (logical session): consecutive queries of a session belong to the same mission while they share at
      least one pre-processed term with the previous query and are less than `mission_gap_min` minutes apart.

Dwell time
    time between the click on a result and the moment the user leaves the product page. The product page sends it
    with `navigator.sendBeacon` when it is hidden or closed; if the beacon never arrives, the time until the next
    request of the same session is used instead (the user came back and did something else).
"""
import ipaddress
import json
import os
import time
import urllib.request
import uuid
from collections import Counter
from datetime import datetime
from typing import Dict, List, Optional

import altair as alt
import httpagentparser
import pandas as pd

MOBILE_HINTS = ("mobile", "android", "iphone", "ipad", "ipod")


def _now() -> float:
    return time.time()


def parse_user_agent(user_agent: str) -> Dict[str, str]:
    """
    Browser, operating system and device type from the User-Agent header.
    :return: {"browser", "browser_version", "os", "device"}
    """
    info = httpagentparser.detect(user_agent or "")
    browser = info.get("browser", {}) or {}
    os_info = info.get("os", {}) or info.get("platform", {}) or {}
    ua = (user_agent or "").lower()
    if any(h in ua for h in ("bot", "crawler", "spider", "python-urllib", "curl")):
        device = "Bot / script"
    elif "ipad" in ua or "tablet" in ua:
        device = "Tablet"
    elif any(h in ua for h in MOBILE_HINTS):
        device = "Mobile"
    else:
        device = "Desktop"
    return {"browser": browser.get("name", "Unknown"), "browser_version": str(browser.get("version", "")),
            "os": os_info.get("name", "Unknown"), "device": device}


_GEO_CACHE: Dict[str, Dict[str, str]] = {}


def geolocate(ip: str) -> Dict[str, str]:
    """
    Country and city of an IP address (optional bonus). Private and local addresses are reported as such without
    any lookup. Public addresses are only looked up when the environment variable GEOIP=1 is set, because the
    lookup sends the IP to a third-party service (ip-api.com); otherwise they are reported as "Unknown".
    """
    try:
        addr = ipaddress.ip_address(ip)
        if addr.is_private or addr.is_loopback:
            return {"country": "Local network", "city": "Local network"}
    except ValueError:
        return {"country": "Unknown", "city": "Unknown"}
    if os.getenv("GEOIP") != "1":
        return {"country": "Unknown", "city": "Unknown"}
    if ip not in _GEO_CACHE:
        try:
            with urllib.request.urlopen(f"http://ip-api.com/json/{ip}?fields=country,city", timeout=1.5) as r:
                data = json.loads(r.read().decode())
            _GEO_CACHE[ip] = {"country": data.get("country") or "Unknown", "city": data.get("city") or "Unknown"}
        except Exception:
            _GEO_CACHE[ip] = {"country": "Unknown", "city": "Unknown"}
    return _GEO_CACHE[ip]


class AnalyticsData:
    """In-memory persistence of the usage data (star schema) and the computation of the dashboard."""

    def __init__(self, session_timeout_min: float = 30, mission_gap_min: float = 10):
        self.session_timeout = session_timeout_min * 60
        self.mission_gap = mission_gap_min * 60
        self.sessions: Dict[str, dict] = {}       # dim_session
        self.requests: List[dict] = []            # fact_request
        self.queries: Dict[int, dict] = {}        # fact_query
        self.clicks: Dict[int, dict] = {}         # fact_click
        self.fact_clicks: Dict[str, int] = {}     # pid -> number of clicks (kept from the template, used by /stats)
        self._open_click: Dict[str, int] = {}     # session_id -> last click still waiting for its dwell time

    # ------------------------------------------------------------------ collection
    def get_session(self, cookie: dict, user_agent: str, ip: str) -> str:
        """
        Return the current physical session of the visitor, creating a new one if there is none or if the previous
        one has been inactive for more than the timeout.
        :param cookie: the Flask `session` object (a dict stored in a signed cookie)
        :param user_agent: User-Agent header
        :param ip: remote address
        :return: session_id
        """
        now = _now()
        if "visitor_id" not in cookie:
            cookie["visitor_id"] = uuid.uuid4().hex[:12]
        sid = cookie.get("session_id")
        if sid not in self.sessions or now - self.sessions[sid]["last_seen"] > self.session_timeout:
            sid = uuid.uuid4().hex[:12]
            cookie["session_id"] = sid
            self.sessions[sid] = {"session_id": sid, "visitor_id": cookie["visitor_id"], "started_at": now,
                                  "last_seen": now, "ip": ip, **geolocate(ip), "user_agent": user_agent,
                                  **parse_user_agent(user_agent), "n_requests": 0}
        return sid

    def log_request(self, session_id: str, method: str, path: str, endpoint: Optional[str], status: int,
                    referrer: Optional[str], latency_ms: float) -> None:
        """Store one HTTP request (fact_request) and close the dwell time of a pending click if needed."""
        now = _now()
        session = self.sessions[session_id]
        if endpoint not in ("static", "track_dwell") and session_id in self._open_click and endpoint != "doc_details":
            click = self.clicks.get(self._open_click.pop(session_id))
            if click is not None and click["dwell_s"] is None:
                click["dwell_s"] = round(now - click["ts"], 1)
                click["dwell_source"] = "next request"
        session["last_seen"] = now
        session["n_requests"] += 1
        self.requests.append({"request_id": len(self.requests) + 1, "session_id": session_id, "ts": now,
                              "method": method, "path": path, "endpoint": endpoint or "unknown", "status": status,
                              "referrer": referrer or "", "latency_ms": round(latency_ms, 2)})

    def save_query(self, session_id: str, query: str, terms: List[str], method: str, filters: dict,
                   n_results: int, relaxed: bool, latency_ms: float, rag_mode: str) -> int:
        """
        Store one search (fact_query) and assign it to a mission.
        :return: query_id, passed in the result links so that clicks can be related to the query
        """
        now = _now()
        query_id = len(self.queries) + 1
        previous = [q for q in self.queries.values() if q["session_id"] == session_id]
        mission_id = None
        if previous:
            last = previous[-1]
            if set(last["terms"]) & set(terms) and now - last["ts"] <= self.mission_gap:
                mission_id = last["mission_id"]
        if mission_id is None:
            mission_id = f"{session_id}-m{len({q['mission_id'] for q in previous}) + 1}"
        moment = datetime.fromtimestamp(now)
        self.queries[query_id] = {
            "query_id": query_id, "session_id": session_id, "mission_id": mission_id, "ts": now,
            "query": query.strip(), "n_words": len(query.split()), "n_terms": len(terms), "terms": list(terms),
            "method": method, "filters": dict(filters), "n_results": n_results, "relaxed": relaxed,
            "zero_results": n_results == 0, "latency_ms": round(latency_ms, 2), "rag_mode": rag_mode,
            "hour": moment.hour, "weekday": moment.strftime("%A"),
        }
        return query_id

    def save_click(self, session_id: str, pid: str, query_id: Optional[int], rank: Optional[int]) -> int:
        """Store the click on a result (fact_click). Its dwell time is filled in later."""
        previous = self.clicks.get(self._open_click.get(session_id))
        if previous is not None and previous["dwell_s"] is None:     # the user came back and clicked another result
            previous["dwell_s"] = round(_now() - previous["ts"], 1)
            previous["dwell_source"] = "next click"
        click_id = len(self.clicks) + 1
        self.clicks[click_id] = {"click_id": click_id, "session_id": session_id,
                                 "query_id": query_id if query_id in self.queries else None,
                                 "pid": pid, "rank": rank, "ts": _now(), "dwell_s": None, "dwell_source": None}
        self.fact_clicks[pid] = self.fact_clicks.get(pid, 0) + 1
        self._open_click[session_id] = click_id
        return click_id

    def save_dwell(self, click_id: int, seconds: float) -> None:
        """Dwell time sent by the product page (sendBeacon) when the user leaves it."""
        click = self.clicks.get(click_id)
        if click is not None and click["dwell_s"] is None and 0 <= seconds < 6 * 3600:
            click["dwell_s"] = round(seconds, 1)
            click["dwell_source"] = "beacon"
            if self._open_click.get(click["session_id"]) == click_id:
                self._open_click.pop(click["session_id"])

    # ------------------------------------------------------------------ persistence (optional)
    def save(self, path: str) -> None:
        """Write the four tables to a JSON file (optional persistence, see README)."""
        with open(path, "w") as f:
            json.dump({"sessions": self.sessions, "requests": self.requests,
                       "queries": list(self.queries.values()), "clicks": list(self.clicks.values())}, f)

    def load(self, path: str) -> None:
        """Read the tables written by `save` (the data of previous runs of the application)."""
        with open(path) as f:
            data = json.load(f)
        self.sessions = data["sessions"]
        self.requests = data["requests"]
        self.queries = {q["query_id"]: q for q in data["queries"]}
        self.clicks = {c["click_id"]: c for c in data["clicks"]}
        self.fact_clicks = dict(Counter(c["pid"] for c in self.clicks.values()))

    # ------------------------------------------------------------------ analysis
    def frames(self) -> Dict[str, pd.DataFrame]:
        """The four tables as DataFrames (empty but with the right columns when there is no data yet)."""
        cols = {
            "sessions": ["session_id", "visitor_id", "started_at", "last_seen", "ip", "country", "city", "browser",
                         "os", "device", "n_requests"],
            "requests": ["request_id", "session_id", "ts", "method", "path", "endpoint", "status", "latency_ms"],
            "queries": ["query_id", "session_id", "mission_id", "ts", "query", "n_words", "n_terms", "method",
                        "n_results", "relaxed", "zero_results", "latency_ms", "rag_mode", "hour", "weekday"],
            "clicks": ["click_id", "session_id", "query_id", "pid", "rank", "ts", "dwell_s", "dwell_source"],
        }
        data = {"sessions": list(self.sessions.values()), "requests": self.requests,
                "queries": list(self.queries.values()), "clicks": list(self.clicks.values())}
        return {name: pd.DataFrame(rows) if rows else pd.DataFrame(columns=cols[name]) for name, rows in data.items()}

    def kpis(self) -> Dict[str, object]:
        """Key indicators shown at the top of the dashboard."""
        f = self.frames()
        s, q, c = f["sessions"], f["queries"], f["clicks"]
        n_q = len(q)
        clicked_queries = set(c["query_id"].dropna()) if len(c) else set()
        first_click = c.dropna(subset=["query_id", "rank"]).sort_values("ts").groupby("query_id")["rank"].first() \
            if len(c) else pd.Series(dtype=float)
        dwell = pd.to_numeric(c["dwell_s"], errors="coerce").dropna() if len(c) else pd.Series(dtype=float)
        duration = (s["last_seen"] - s["started_at"]) if len(s) else pd.Series(dtype=float)
        return {
            "visitors": int(s["visitor_id"].nunique()) if len(s) else 0,
            "sessions": len(s),
            "requests": len(f["requests"]),
            "queries": n_q,
            "missions": int(q["mission_id"].nunique()) if n_q else 0,
            "clicks": len(c),
            "ctr": round(100 * len(clicked_queries) / n_q, 1) if n_q else 0.0,
            "zero_rate": round(100 * q["zero_results"].mean(), 1) if n_q else 0.0,
            "relaxed_rate": round(100 * q["relaxed"].mean(), 1) if n_q else 0.0,
            "avg_terms": round(q["n_words"].mean(), 2) if n_q else 0.0,
            "mean_click_rank": round(pd.to_numeric(c["rank"], errors="coerce").mean(), 2) if len(c) else 0.0,
            "mrr": round((1 / first_click.astype(float)).sum() / n_q, 3) if n_q else 0.0,
            "avg_dwell": round(dwell.mean(), 1) if len(dwell) else 0.0,
            "avg_latency": round(q["latency_ms"].mean(), 1) if n_q else 0.0,
            "avg_session_min": round(duration.mean() / 60, 1) if len(duration) else 0.0,
            "queries_per_session": round(n_q / len(s), 2) if len(s) else 0.0,
        }

    def charts(self, corpus: Optional[dict] = None) -> List[Dict[str, str]]:
        """
        Charts of the dashboard as Vega-Lite specifications (rendered in the page with vega-embed), each with the
        explanation shown under it.
        :param corpus: {pid: Document}, used to show product titles instead of ids
        :return: [{"id", "title", "spec", "text"}]
        """
        f = self.frames()
        s, q, c, r = f["sessions"], f["queries"], f["clicks"], f["requests"]
        out = []

        def add(key, title, chart, text):
            out.append({"id": key, "title": title, "text": text,
                        "spec": chart.properties(width="container", height=240).to_json()})

        bar = dict(color="#c8102e")
        if len(q):
            hours = q.groupby("hour").size().reindex(range(24), fill_value=0).reset_index(name="queries")
            add("hours", "Searches by hour of the day",
                alt.Chart(hours).mark_bar(**bar).encode(x=alt.X("hour:O", title="Hour"), y=alt.Y("queries:Q", title="Searches"),
                                                        tooltip=["hour", "queries"]),
                "When people search. Useful to plan maintenance outside the busy hours and to see daily habits.")
            top = q.assign(query=q["query"].str.lower()).groupby("query").size().nlargest(10).reset_index(name="count")
            add("top_queries", "Most frequent queries",
                alt.Chart(top).mark_bar(**bar).encode(y=alt.Y("query:N", sort="-x", title=None), x=alt.X("count:Q", title="Times searched"),
                                                      tooltip=["query", "count"]),
                "What users look for most. Frequent queries are the first ones to check by hand and could be cached.")
            lengths = q.groupby("n_words").size().reset_index(name="queries")
            add("lengths", "Query length (words)",
                alt.Chart(lengths).mark_bar(**bar).encode(x=alt.X("n_words:O", title="Words in the query"),
                                                          y=alt.Y("queries:Q", title="Searches"), tooltip=["n_words", "queries"]),
                "Web queries are short (2–3 words). Longer queries are more specific and more often end with zero or relaxed results.")
            methods = q.groupby("method").agg(searches=("query_id", "count")).reset_index()
            clicked = set(c["query_id"].dropna()) if len(c) else set()
            methods["ctr"] = [round(100 * q[(q["method"] == m) & q["query_id"].isin(clicked)].shape[0] / n, 1)
                              for m, n in zip(methods["method"], methods["searches"])]
            add("methods", "Click-through rate by ranking method",
                alt.Chart(methods).mark_bar(**bar).encode(x=alt.X("method:N", title="Ranking method"), y=alt.Y("ctr:Q", title="% of searches with a click"),
                                                          tooltip=["method", "searches", "ctr"]),
                "Share of searches that led to at least one click, for each ranking method chosen in the search box. An online signal to compare rankers (compare only methods with enough searches).")
            outcome = pd.DataFrame({"outcome": ["Results (all terms)", "Relaxed (all terms but one)", "No results"],
                                    "searches": [int((~q["relaxed"] & ~q["zero_results"]).sum()), int(q["relaxed"].sum()),
                                                 int(q["zero_results"].sum())]})
            add("outcome", "Outcome of the searches",
                alt.Chart(outcome).mark_arc(innerRadius=50).encode(theta="searches:Q", color=alt.Color("outcome:N", scale=alt.Scale(range=["#2e8b57", "#e8833a", "#c8102e"])),
                                                                   tooltip=["outcome", "searches"]),
                "How many searches found products with every query term, needed the relaxed search, or found nothing. Zero-result queries point to vocabulary the collection does not cover.")
        if len(c):
            ranks = pd.to_numeric(c["rank"], errors="coerce").dropna().astype(int)
            rk = ranks.value_counts().sort_index().reset_index()
            rk.columns = ["rank", "clicks"]
            add("ranks", "Clicks by position in the results",
                alt.Chart(rk).mark_bar(**bar).encode(x=alt.X("rank:O", title="Position of the clicked result"), y=alt.Y("clicks:Q", title="Clicks"),
                                                     tooltip=["rank", "clicks"]),
                "Position bias: users click mostly the first results. If many clicks go to low positions, the ranking is putting the best products too far down.")
            dwell = pd.to_numeric(c["dwell_s"], errors="coerce").dropna()
            if len(dwell):
                bins = pd.cut(dwell, [-0.1, 5, 15, 30, 60, 120, 1e9], labels=["<5 s", "5–15 s", "15–30 s", "30–60 s", "1–2 min", ">2 min"])
                dw = bins.value_counts().sort_index().reset_index()
                dw.columns = ["dwell", "clicks"]
                add("dwell", "Dwell time on the product page",
                    alt.Chart(dw).mark_bar(**bar).encode(x=alt.X("dwell:N", sort=None, title="Time on the product page"), y=alt.Y("clicks:Q", title="Clicks"),
                                                         tooltip=["dwell", "clicks"]),
                    "Very short visits (< 5 s) usually mean the product was not what the user wanted (a 'bad click'); long visits suggest the result was useful.")
            top_docs = c.groupby("pid").size().nlargest(10).reset_index(name="clicks")
            top_docs["product"] = [((corpus[p].title[:45] + "…") if corpus and p in corpus else p) for p in top_docs["pid"]]
            add("top_docs", "Most clicked products",
                alt.Chart(top_docs).mark_bar(**bar).encode(y=alt.Y("product:N", sort="-x", title=None), x=alt.X("clicks:Q", title="Clicks"),
                                                           tooltip=["pid", "product", "clicks"]),
                "Products that attract most interest from the result lists.")
        if len(s):
            for key, column, title, text in [
                ("browsers", "browser", "Browsers", "Which browsers the visitors use (one count per session)."),
                ("os", "os", "Operating systems", "Operating system of each session."),
                ("devices", "device", "Device type", "Desktop vs mobile vs tablet, from the User-Agent. Decides which layout matters most."),
            ]:
                data = s.groupby(column).size().reset_index(name="sessions")
                add(key, title, alt.Chart(data).mark_bar(**bar).encode(y=alt.Y(f"{column}:N", sort="-x", title=None),
                                                                        x=alt.X("sessions:Q", title="Sessions"),
                                                                        tooltip=[column, "sessions"]), text)
            if len(q):
                per = q.groupby("session_id").agg(queries=("query_id", "count"), missions=("mission_id", "nunique")).reset_index()
                per = per.melt(id_vars="session_id", value_vars=["queries", "missions"], var_name="kind", value_name="n")
                add("sessions", "Queries and missions per session",
                    alt.Chart(per).mark_bar().encode(x=alt.X("n:O", title="Number per session"), y=alt.Y("count():Q", title="Sessions"),
                                                     color=alt.Color("kind:N", scale=alt.Scale(range=["#1e2761", "#c8102e"])),
                                                     xOffset="kind:N", tooltip=["kind", "n", "count()"]),
                    "A physical session (sit-down) ends after 30 minutes without activity; a mission groups consecutive queries that share a term (the user is refining the same need).")
        if len(r):
            # local clock time of the server, as text (Vega would otherwise convert the timestamps to the viewer's zone)
            minutes = [datetime.fromtimestamp(t).strftime("%d/%m %H:%M") for t in r["ts"]]
            per_min = r.assign(minute=minutes).groupby(["minute", "endpoint"]).size().reset_index(name="requests")
            add("traffic", "Traffic over time",
                alt.Chart(per_min).mark_line(point=True).encode(x=alt.X("minute:O", title="Time (server clock)", sort=None), y=alt.Y("requests:Q", title="Requests per minute"),
                                                                color=alt.Color("endpoint:N", title="Page"), tooltip=["minute", "endpoint", "requests"]),
                "HTTP requests per minute and page (home, search, product details, dashboard...). Shows peaks of use.")
        return out
