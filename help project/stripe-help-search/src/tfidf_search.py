"""
tfidf_search.py
================
Version 2: TF-IDF search engine with cosine similarity.

Uses scikit-learn's TfidfVectorizer to convert articles and queries
into TF-IDF vectors, then ranks articles by cosine similarity.
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.preprocessing import preprocess_text


class TFIDFSearch:
    """
    TF-IDF search engine using cosine similarity.

    Articles are vectorized using TF-IDF. Each query is transformed
    into the same vector space and scored against all articles.
    """

    def __init__(self):
        self.vectorizer = None
        self.article_vectors = None
        self.article_ids = []
        self.fitted = False

    def fit(self, articles_df: pd.DataFrame):
        """
        Build the TF-IDF index from articles.

        Parameters
        ----------
        articles_df : DataFrame with columns [article_id, title, body]
        """
        self.article_ids = articles_df["article_id"].tolist()

        # Combine title + body, preprocess to remove stop words
        documents = []
        for _, row in articles_df.iterrows():
            text = str(row["title"]) + " " + str(row["body"])
            tokens = preprocess_text(text)
            documents.append(" ".join(tokens))

        # Build TF-IDF matrix
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            token_pattern=r"[a-z0-9]+",
            norm="l2",
            use_idf=True,
            smooth_idf=True,
            sublinear_tf=True,       # apply log normalization to TF
        )
        self.article_vectors = self.vectorizer.fit_transform(documents)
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

        # Preprocess query the same way as documents
        q_tokens = preprocess_text(query)
        q_text = " ".join(q_tokens)
        q_vector = self.vectorizer.transform([q_text])

        # Compute cosine similarity
        similarities = cosine_similarity(q_vector, self.article_vectors).flatten()

        # Rank by similarity
        ranked_indices = np.argsort(-similarities)
        results = [
            (self.article_ids[i], float(similarities[i]))
            for i in ranked_indices[:top_k]
        ]
        return results

    def rank_all(self, query: str) -> list:
        """Return all articles ranked by relevance (for evaluation)."""
        if not self.fitted:
            raise RuntimeError("Call fit() before rank_all()")

        q_tokens = preprocess_text(query)
        q_text = " ".join(q_tokens)
        q_vector = self.vectorizer.transform([q_text])

        similarities = cosine_similarity(q_vector, self.article_vectors).flatten()
        ranked_indices = np.argsort(-similarities)
        return [self.article_ids[i] for i in ranked_indices]

    def get_name(self) -> str:
        return "V2: TF-IDF Cosine Similarity"
