"""
Search engine used by the web application (Part 4).

It reuses the pipeline of Parts 1-3 without changing it:
    query -> preprocess_text (Part 1) -> conjunctive (AND) retrieval on the inverted index (Part 2)
          -> ranking with one of the Part 3 methods (our score by default)

and adds what a real user needs on top of it:
    * query understanding: price constraints written in the query ("under 500", "between 300 and 800", "above 1000")
      are turned into filters instead of being searched as words;
    * a relaxed retrieval when the AND finds nothing (documents that contain all the terms but one), flagged so that
      the interface and the RAG can tell the user;
    * filters chosen in the interface (only products in stock, maximum price, minimum rating);
    * everything is built once when the application starts (about 1 s) and every search takes a few milliseconds.
"""
import os
import re
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PART3 = os.path.join(ROOT, "project_progress", "part_3")
if PART3 not in sys.path:
    sys.path.insert(0, PART3)

import ranking as rk  # noqa: E402  (Part 3; also makes the Part 1 and Part 2 modules importable)
import preprocessing as pp  # noqa: E402  (Part 1)

DEFAULT_CORPUS_PICKLE = os.path.join(ROOT, "data", "processed_corpus.pkl")
DEFAULT_WORD2VEC = os.path.join(PART3, "models", "word2vec_fashion.bin")
DEFAULT_METHOD = "custom"

_NUM = r"(\d+(?:[.,]\d+)?)"
# price expressions that are removed from the text and become filters (₹ is the currency of the dataset)
_PRICE_PATTERNS = [
    (re.compile(rf"\bbetween\s*(?:rs\.?|₹)?\s*{_NUM}\s*(?:and|-|to)\s*(?:rs\.?|₹)?\s*{_NUM}\b", re.I), "range"),
    (re.compile(rf"\b(?:under|below|less than|cheaper than|max(?:imum)?|up to|upto|within)\s*(?:rs\.?|₹)?\s*{_NUM}\b|<\s*{_NUM}", re.I), "max"),
    (re.compile(rf"\b(?:over|above|more than|min(?:imum)?|from)\s*(?:rs\.?|₹)?\s*{_NUM}\b|>\s*{_NUM}", re.I), "min"),
]


def _num(value: str) -> float:
    return float(value.replace(",", ""))


def parse_query(query: str) -> Tuple[str, Dict[str, float]]:
    """
    Separate the price constraints from the words of the query.

        parse_query("puma shoes under 500")        -> ("puma shoes", {"max_price": 500.0})
        parse_query("kurta between 300 and 800")   -> ("kurta", {"min_price": 300.0, "max_price": 800.0})

    :param query: raw query typed by the user
    :return: (text to search, {"min_price": .., "max_price": ..} with only the constraints found)
    """
    constraints: Dict[str, float] = {}
    text = query
    for pattern, kind in _PRICE_PATTERNS:
        match = pattern.search(text)
        if not match:
            continue
        values = [_num(g) for g in match.groups() if g]
        if kind == "range" and len(values) == 2:
            constraints["min_price"], constraints["max_price"] = min(values), max(values)
        elif kind == "max" and values:
            constraints["max_price"] = values[0]
        elif kind == "min" and values:
            constraints["min_price"] = values[0]
        text = text[:match.start()] + " " + text[match.end():]
    text = re.sub(r"\b(?:rs\.?|rupees?|inr)\b|₹", " ", text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip(), constraints


@dataclass
class SearchHit:
    """One ranked result: the document id, its score and its position (1 = best)."""
    pid: str
    score: float
    rank: int


@dataclass
class SearchResponse:
    """Everything the interface, the RAG and the analytics need to know about one search."""
    query: str
    text: str                                   # query without the price constraints
    terms: List[str]                            # pre-processed terms that were searched
    method: str
    hits: List[SearchHit] = field(default_factory=list)
    total: int = 0                              # number of matching documents before cutting to top_k
    relaxed: bool = False                       # True if no document contained all the terms (soft AND used)
    filters: Dict[str, object] = field(default_factory=dict)
    elapsed_ms: float = 0.0


class SearchEngine:
    """Class that implements the search engine logic for the web application."""

    METHODS = rk.METHODS
    METHOD_NAMES = rk.METHOD_NAMES

    def __init__(self, corpus_pickle: str = DEFAULT_CORPUS_PICKLE, data_path: Optional[str] = None,
                 word2vec_path: str = DEFAULT_WORD2VEC):
        """
        Load the processed corpus of Part 1 (created from the raw dataset if the pickle is missing) and build one
        engine per ranking method of Part 3, sharing the same inverted index.
        :param corpus_pickle: processed corpus written by the Part 1 notebook
        :param data_path: raw dataset, only used if the pickle does not exist
        :param word2vec_path: word vectors of Part 3
        """
        start = time.time()
        if os.path.exists(corpus_pickle):
            self.corpus = pd.read_pickle(corpus_pickle)
        else:
            if data_path is None or not os.path.exists(data_path):
                raise FileNotFoundError(f"neither {corpus_pickle} nor the raw dataset were found")
            self.corpus = pp.preprocess_corpus(pd.read_json(data_path))
            self.corpus.to_pickle(corpus_pickle)
        self.engines = rk.build_engines(self.corpus, pp.preprocess_text, word2vec_path)
        self.index = next(iter(self.engines.values())).index
        self.price = self.corpus["selling_price"].to_dict()
        self.rating = self.corpus["average_rating"].to_dict()
        self.out_of_stock = self.corpus["out_of_stock"].to_dict()
        print(f"Search engine ready: {len(self.corpus)} documents, methods {list(self.engines)} "
              f"({time.time() - start:.1f} s)")

    def _passes(self, pid: str, filters: Dict[str, object]) -> bool:
        price, rating = self.price.get(pid), self.rating.get(pid)
        if filters.get("in_stock_only") and self.out_of_stock.get(pid):
            return False
        if "max_price" in filters and (price is None or pd.isna(price) or price > filters["max_price"]):
            return False
        if "min_price" in filters and (price is None or pd.isna(price) or price < filters["min_price"]):
            return False
        if "min_rating" in filters and (rating is None or pd.isna(rating) or rating < filters["min_rating"]):
            return False
        return True

    def search(self, query: str, method: str = DEFAULT_METHOD, top_k: Optional[int] = 20,
               in_stock_only: bool = False, max_price: Optional[float] = None,
               min_rating: Optional[float] = None) -> SearchResponse:
        """
        General search function used by the web application.
        :param query: text typed by the user (may contain price constraints such as "under 500")
        :param method: ranking method of Part 3: "custom" (our score), "bm25", "tfidf" or "word2vec"
        :param top_k: number of results to return (None = all the matching documents)
        :param in_stock_only: hide the products that are out of stock
        :param max_price: maximum selling price chosen in the interface (overrides the one written in the query)
        :param min_rating: minimum average rating (products without rating are excluded when it is set)
        :return: SearchResponse with the ranked hits and how the query was interpreted
        """
        start = time.time()
        if method not in self.engines:
            method = DEFAULT_METHOD
        text, filters = parse_query(query)
        if in_stock_only:
            filters["in_stock_only"] = True
        if max_price is not None:
            filters["max_price"] = float(max_price)
        if min_rating is not None:
            filters["min_rating"] = float(min_rating)

        engine = self.engines[method]
        terms = pp.preprocess_text(text)
        response = SearchResponse(query=query, text=text, terms=terms, method=method, filters=filters)
        if not terms:
            response.elapsed_ms = (time.time() - start) * 1000
            return response

        ranked = engine.search(text)
        if not ranked and len(set(terms)) > 1:
            # nobody contains every term: accept the documents that miss one of them, and say so
            ranked = engine.search(text, min_match=len(set(terms)) - 1)
            response.relaxed = bool(ranked)
        ranked = [(pid, score) for pid, score in ranked if self._passes(pid, filters)]
        response.total = len(ranked)
        if top_k is not None:
            ranked = ranked[:top_k]
        response.hits = [SearchHit(pid=pid, score=float(score), rank=i) for i, (pid, score) in enumerate(ranked, 1)]
        response.elapsed_ms = (time.time() - start) * 1000
        return response
