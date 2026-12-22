"""
baseline_search.py
===================
Version 1: Keyword-matching baseline search engine.

Ranks articles by counting how many words they share with the query.
No stop-word removal, no weighting — the simplest possible approach.
"""

import pandas as pd
from src.preprocessing import tokenize


class BaselineSearch:
    """
    Word-overlap search engine.

    For each article, counts the number of unique tokens shared
    between the query and the article text (title + body).
    Ranks articles by this overlap count.
    """

    def __init__(self):
        self.articles = {}       # article_id → set of tokens
        self.article_ids = []
        self.fitted = False

    def fit(self, articles_df: pd.DataFrame):
        """
        Index all articles.

        Parameters
        ----------
        articles_df : DataFrame with columns [article_id, title, body]
        """
        self.articles = {}
        self.article_ids = []

        for _, row in articles_df.iterrows():
            aid = row["article_id"]
            text = str(row["title"]) + " " + str(row["body"])
            tokens = set(tokenize(text))
            self.articles[aid] = tokens
            self.article_ids.append(aid)

        self.fitted = True
        return self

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

        q_tokens = set(tokenize(query))

        scores = []
        for aid in self.article_ids:
            overlap = len(q_tokens & self.articles[aid])
            scores.append((aid, overlap))

        # Sort by score descending, then by article_id for tie-breaking
        scores.sort(key=lambda x: (-x[1], x[0]))
        return scores[:top_k]

    def rank_all(self, query: str) -> list:
        """Return all articles ranked by relevance (for evaluation)."""
        if not self.fitted:
            raise RuntimeError("Call fit() before rank_all()")

        q_tokens = set(tokenize(query))
        scores = []
        for aid in self.article_ids:
            overlap = len(q_tokens & self.articles[aid])
            scores.append((aid, overlap))

        scores.sort(key=lambda x: (-x[1], x[0]))
        return [aid for aid, _ in scores]

    def get_name(self) -> str:
        return "V1: Keyword Matching (Word Overlap)"
