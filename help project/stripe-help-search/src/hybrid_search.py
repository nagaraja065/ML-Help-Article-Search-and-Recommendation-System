"""
hybrid_search.py
=================
Version 4: Advanced Hybrid Search Engine.

Combines BM25 with:
1. Title boost (×3) — title tokens repeated in document representation
2. Synonym expansion — learns customer vocabulary from training queries
3. Aggressive query cleaning — strips conversational noise

This is the highest-performing version.
"""

import math
import pandas as pd
from collections import Counter, defaultdict
from src.preprocessing import (
    preprocess_text, clean_query, build_synonym_map
)


class HybridSearch:
    """
    Advanced BM25 search with title boosting and synonym expansion.

    Parameters
    ----------
    k1 : float, default=1.5
        BM25 term frequency saturation parameter.
    b : float, default=0.75
        BM25 document length normalization parameter.
    title_weight : int, default=3
        How many times to repeat title tokens in the document representation.
    synonym_repeat : int, default=2
        How many times to repeat synonym terms in the document representation.
    min_synonym_count : int, default=2
        Minimum number of training queries a synonym must appear in.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75,
                 title_weight: int = 3, synonym_repeat: int = 2,
                 min_synonym_count: int = 2):
        self.k1 = k1
        self.b = b
        self.title_weight = title_weight
        self.synonym_repeat = synonym_repeat
        self.min_synonym_count = min_synonym_count

        # Index state
        self.docs = {}           # article_id → Counter of tokens
        self.doc_len = {}        # article_id → document length
        self.df = Counter()      # term → document frequency
        self.avgdl = 0
        self.N = 0
        self.article_ids = []
        self.synonym_map = {}
        self.articles_df = None
        self.fitted = False

    def _build_document_tokens(self, row: pd.Series,
                                synonym_map: dict = None) -> list:
        """
        Build enriched token list for one article.

        1. Title tokens are repeated title_weight times
        2. Body tokens added once
        3. Synonym terms added synonym_repeat times
        """
        title = str(row["title"]) if pd.notna(row["title"]) else ""
        body = str(row["body"]) if pd.notna(row["body"]) else ""

        title_tokens = preprocess_text(title)
        body_tokens = preprocess_text(body)

        # Title boost: repeat title tokens
        tokens = title_tokens * self.title_weight + body_tokens

        # Synonym expansion: add customer vocabulary
        smap = synonym_map if synonym_map is not None else self.synonym_map
        aid = row["article_id"]
        if aid in smap and smap[aid]:
            tokens = tokens + list(smap[aid]) * self.synonym_repeat

        return tokens

    def fit(self, articles_df: pd.DataFrame,
            train_df: pd.DataFrame = None,
            synonym_map: dict = None):
        """
        Build the hybrid search index.

        Parameters
        ----------
        articles_df : DataFrame with columns [article_id, title, body]
        train_df    : DataFrame with training queries (for synonym expansion)
        synonym_map : pre-built synonym map (overrides train_df construction)
        """
        self.articles_df = articles_df.copy()
        self.docs = {}
        self.doc_len = {}
        self.df = Counter()
        self.article_ids = []
        total_len = 0

        # Build synonym map from training data
        if synonym_map is not None:
            self.synonym_map = synonym_map
        elif train_df is not None and len(train_df) > 0:
            self.synonym_map = build_synonym_map(
                articles_df, train_df, min_count=self.min_synonym_count
            )
        else:
            self.synonym_map = {}

        # Build index with enriched document representations
        for _, row in articles_df.iterrows():
            aid = row["article_id"]
            tokens = self._build_document_tokens(row, self.synonym_map)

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

            # IDF
            n = self.df[term]
            idf = math.log((self.N - n + 0.5) / (n + 0.5) + 1.0)

            # Normalized TF
            tf = dtf[term]
            tf_norm = (tf * (self.k1 + 1)) / (
                tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            )

            score += idf * tf_norm

        return score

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

        q_tokens = clean_query(query)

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

        q_tokens = clean_query(query)
        scores = []
        for aid in self.article_ids:
            s = self._score_document(q_tokens, aid)
            scores.append((aid, s))

        scores.sort(key=lambda x: (-x[1], x[0]))
        return [aid for aid, _ in scores]

    def get_name(self) -> str:
        return "V4: Hybrid (BM25 + Title Boost + Synonyms)"
