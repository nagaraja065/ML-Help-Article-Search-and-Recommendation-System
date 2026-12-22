"""
bm25_search.py
===============
Version 3: BM25 (Okapi BM25) search engine.

Implements the BM25 probabilistic ranking function with:
- Term frequency saturation
- Document length normalization
- IDF weighting
- Aggressive query cleaning (filler phrase removal)
"""

import math
import pandas as pd
from collections import Counter
from src.preprocessing import preprocess_text, clean_query


class BM25Search:
    """
    Okapi BM25 search engine.

    Parameters
    ----------
    k1 : float, default=1.5
        Term frequency saturation parameter. Higher values make
        repeated words count more.
    b : float, default=0.75
        Document length normalization parameter.
        0 = no normalization, 1 = full normalization.
    use_query_cleaning : bool, default=True
        Whether to strip filler phrases from queries.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75,
                 use_query_cleaning: bool = True):
        self.k1 = k1
        self.b = b
        self.use_query_cleaning = use_query_cleaning
        self.docs = {}           # article_id → Counter of tokens
        self.doc_len = {}        # article_id → document length
        self.df = Counter()      # term → document frequency
        self.avgdl = 0           # average document length
        self.N = 0               # total number of documents
        self.article_ids = []
        self.fitted = False

    def fit(self, articles_df: pd.DataFrame):
        """
        Build the BM25 index from articles.

        Parameters
        ----------
        articles_df : DataFrame with columns [article_id, title, body]
        """
        self.docs = {}
        self.doc_len = {}
        self.df = Counter()
        self.article_ids = []
        total_len = 0

        for _, row in articles_df.iterrows():
            aid = row["article_id"]
            text = str(row["title"]) + " " + str(row["body"])
            tokens = preprocess_text(text)

            tf = Counter(tokens)
            self.docs[aid] = tf
            self.doc_len[aid] = len(tokens)
            self.article_ids.append(aid)
            total_len += len(tokens)

            for term in set(tokens):
                self.df[term] += 1

        self.N = len(self.article_ids)
        self.avgdl = total_len / self.N if self.N > 0 else 1
        self.fitted = True
        return self

    def _score_document(self, query_tokens: list, article_id: str) -> float:
        """Calculate BM25 score for a single document."""
        dtf = self.docs[article_id]
        dl = self.doc_len[article_id]
        score = 0.0

        for term in query_tokens:
            if term not in dtf:
                continue

            # IDF component
            n = self.df[term]
            idf = math.log((self.N - n + 0.5) / (n + 0.5) + 1.0)

            # TF component with length normalization
            tf = dtf[term]
            tf_norm = (tf * (self.k1 + 1)) / (
                tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            )

            score += idf * tf_norm

        return score

    def _get_query_tokens(self, query: str) -> list:
        """Process query text into tokens."""
        if self.use_query_cleaning:
            return clean_query(query)
        return preprocess_text(query)

    def search(self, query: str, top_k: int = 3) -> list:
        """
        Search for the most relevant articles.

        Parameters
        ----------
        query : customer question text
        top_k : number of results to return

        Returns
        -------
        list of tuples: [(article_id, score), ...]
        """
        if not self.fitted:
            raise RuntimeError("Call fit() before search()")

        q_tokens = self._get_query_tokens(query)

        scores = []
        for aid in self.article_ids:
            s = self._score_document(q_tokens, aid)
            scores.append((aid, s))

        scores.sort(key=lambda x: (-x[1], x[0]))
        return scores[:top_k]

    def rank_all(self, query: str) -> list:
        """Return all articles ranked by relevance (for evaluation)."""
        if not self.fitted:
            raise RuntimeError("Call fit() before rank_all()")

        q_tokens = self._get_query_tokens(query)

        scores = []
        for aid in self.article_ids:
            s = self._score_document(q_tokens, aid)
            scores.append((aid, s))

        scores.sort(key=lambda x: (-x[1], x[0]))
        return [aid for aid, _ in scores]

    def get_name(self) -> str:
        return "V3: BM25 (Okapi)"
