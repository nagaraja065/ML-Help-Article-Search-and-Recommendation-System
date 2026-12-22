"""
evaluation.py
==============
Evaluation utilities for the Stripe Help Center Search Engine.

Implements:
- Recall@K metric
- Mean Reciprocal Rank (MRR)
- Straight evaluation (no data leakage for V1-V3)
- K-Fold cross-validation (required for V4 which uses training data)
- Failure analysis
"""

import random
import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
# Retrieval Metrics
# ─────────────────────────────────────────────────────────────────────────────
def recall_at_k(ranked_ids: list, relevant_id: str, k: int = 3) -> float:
    """
    Recall@K: 1 if the relevant article is in the top-K results, else 0.

    Parameters
    ----------
    ranked_ids  : list of article IDs in ranked order
    relevant_id : the correct article ID
    k           : cutoff rank

    Returns
    -------
    float : 1.0 or 0.0
    """
    return 1.0 if relevant_id in ranked_ids[:k] else 0.0


def reciprocal_rank(ranked_ids: list, relevant_id: str) -> float:
    """
    Reciprocal Rank: 1/rank of the first correct article.

    If correct article is at rank 1 → RR = 1.0
    If correct article is at rank 2 → RR = 0.5
    If correct article is at rank 3 → RR = 0.333
    If not found → RR = 0.0
    """
    for i, aid in enumerate(ranked_ids):
        if aid == relevant_id:
            return 1.0 / (i + 1)
    return 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Full Evaluation
# ─────────────────────────────────────────────────────────────────────────────
def evaluate_model(search_engine, queries_df: pd.DataFrame,
                   k: int = 3) -> dict:
    """
    Evaluate a search engine on labelled queries.

    Parameters
    ----------
    search_engine : search engine object with rank_all(query) method
    queries_df    : DataFrame with columns [query_id, query, relevant_article_id]
    k             : cutoff for Recall@K

    Returns
    -------
    dict with keys: recall_at_k, mrr, n_queries, per_query (list of dicts)
    """
    recalls = []
    mrrs = []
    per_query = []

    for _, row in queries_df.iterrows():
        query = row["query"]
        relevant = row["relevant_article_id"]
        ranked = search_engine.rank_all(query)

        r = recall_at_k(ranked, relevant, k)
        rr = reciprocal_rank(ranked, relevant)

        recalls.append(r)
        mrrs.append(rr)

        per_query.append({
            "query_id": row["query_id"],
            "query": query,
            "relevant": relevant,
            "top_3": ranked[:k],
            "recall": r,
            "rr": rr,
            "rank": ranked.index(relevant) + 1 if relevant in ranked else -1,
        })

    return {
        "recall_at_k": sum(recalls) / len(recalls) if recalls else 0.0,
        "mrr": sum(mrrs) / len(mrrs) if mrrs else 0.0,
        "n_queries": len(queries_df),
        "per_query": per_query,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Cross-Validation
# ─────────────────────────────────────────────────────────────────────────────
def cross_validate(search_factory, queries_df: pd.DataFrame,
                   n_folds: int = 5, k: int = 3, seed: int = 42) -> dict:
    """
    K-Fold cross-validation for search engines that use training data.

    For each fold:
    1. Split queries into train (80%) and test (20%)
    2. Build search engine using only train fold via search_factory
    3. Evaluate on the held-out test fold

    Parameters
    ----------
    search_factory : callable(train_df) → search engine with rank_all()
        Factory function that builds a search engine from training data.
        For V1-V3 (no training data in index), it can ignore the argument.
        For V4, it rebuilds the synonym map using only the train fold.
    queries_df : DataFrame with training queries
    n_folds    : number of folds
    k          : cutoff for Recall@K
    seed       : random seed for reproducibility

    Returns
    -------
    dict with keys: recall_at_k, mrr, n_queries, n_folds, per_query
    """
    rng = random.Random(seed)
    indices = list(range(len(queries_df)))
    rng.shuffle(indices)
    fold_size = len(indices) // n_folds

    all_recalls = []
    all_mrrs = []
    all_per_query = []

    for fold in range(n_folds):
        start = fold * fold_size
        end = start + fold_size if fold < n_folds - 1 else len(indices)
        test_idxs = set(indices[start:end])

        test_df = queries_df.iloc[[i for i in range(len(queries_df))
                                    if i in test_idxs]].reset_index(drop=True)
        train_df = queries_df.iloc[[i for i in range(len(queries_df))
                                     if i not in test_idxs]].reset_index(drop=True)

        # Build search engine using only train fold
        search_engine = search_factory(train_df)

        # Evaluate on held-out test fold
        for _, row in test_df.iterrows():
            query = row["query"]
            relevant = row["relevant_article_id"]
            ranked = search_engine.rank_all(query)

            r = recall_at_k(ranked, relevant, k)
            rr = reciprocal_rank(ranked, relevant)

            all_recalls.append(r)
            all_mrrs.append(rr)

            all_per_query.append({
                "query_id": row["query_id"],
                "query": query,
                "relevant": relevant,
                "top_3": ranked[:k],
                "recall": r,
                "rr": rr,
                "rank": ranked.index(relevant) + 1 if relevant in ranked else -1,
                "fold": fold,
            })

    return {
        "recall_at_k": sum(all_recalls) / len(all_recalls) if all_recalls else 0.0,
        "mrr": sum(all_mrrs) / len(all_mrrs) if all_mrrs else 0.0,
        "n_queries": len(queries_df),
        "n_folds": n_folds,
        "per_query": all_per_query,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Failure Analysis
# ─────────────────────────────────────────────────────────────────────────────
def find_failures(search_engine, queries_df: pd.DataFrame,
                  k: int = 3) -> list:
    """
    Find queries where the correct article is NOT in the top-K.

    Returns a list of failure dicts with detailed information.
    """
    failures = []
    for _, row in queries_df.iterrows():
        query = row["query"]
        relevant = row["relevant_article_id"]
        ranked = search_engine.rank_all(query)

        if relevant not in ranked[:k]:
            actual_rank = ranked.index(relevant) + 1 if relevant in ranked else -1
            failures.append({
                "query_id": row["query_id"],
                "query": query,
                "relevant": relevant,
                "predicted_top3": ranked[:k],
                "actual_rank": actual_rank,
            })

    return failures


def find_cv_failures(search_factory, queries_df: pd.DataFrame,
                     n_folds: int = 5, k: int = 3, seed: int = 42) -> list:
    """
    Find failures under cross-validation (for V4).

    Returns failures where the correct article isn't in top-K
    when the query is in the held-out fold.
    """
    rng = random.Random(seed)
    indices = list(range(len(queries_df)))
    rng.shuffle(indices)
    fold_size = len(indices) // n_folds

    failures = []

    for fold in range(n_folds):
        start = fold * fold_size
        end = start + fold_size if fold < n_folds - 1 else len(indices)
        test_idxs = set(indices[start:end])

        test_df = queries_df.iloc[[i for i in range(len(queries_df))
                                    if i in test_idxs]].reset_index(drop=True)
        train_df = queries_df.iloc[[i for i in range(len(queries_df))
                                     if i not in test_idxs]].reset_index(drop=True)

        search_engine = search_factory(train_df)

        for _, row in test_df.iterrows():
            query = row["query"]
            relevant = row["relevant_article_id"]
            ranked = search_engine.rank_all(query)

            if relevant not in ranked[:k]:
                actual_rank = (ranked.index(relevant) + 1
                               if relevant in ranked else -1)
                failures.append({
                    "query_id": row["query_id"],
                    "query": query,
                    "relevant": relevant,
                    "predicted_top3": ranked[:k],
                    "actual_rank": actual_rank,
                    "fold": fold,
                })

    return failures
