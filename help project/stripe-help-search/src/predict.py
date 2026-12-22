"""
predict.py
===========
Generate predictions for the test set.

Loads the best search engine (V4 Hybrid), ranks articles for every
test query, and saves predictions.csv with columns:
query_id, rank_1, rank_2, rank_3
"""

import csv
import pandas as pd


def generate_predictions(search_engine, test_df: pd.DataFrame,
                         output_path: str, top_k: int = 3):
    """
    Generate and save predictions for the test set.

    Parameters
    ----------
    search_engine : fitted search engine with search() method
    test_df       : DataFrame with columns [query_id, query]
    output_path   : path to save predictions.csv
    top_k         : number of predictions per query (default 3)
    """
    rows = []

    for _, row in test_df.iterrows():
        query_id = row["query_id"]
        query = row["query"]
        results = search_engine.search(query, top_k=top_k)

        # Extract article IDs
        article_ids = [aid for aid, _ in results]

        # Pad if fewer than top_k results
        while len(article_ids) < top_k:
            article_ids.append("")

        rows.append({
            "query_id": query_id,
            "rank_1": article_ids[0],
            "rank_2": article_ids[1],
            "rank_3": article_ids[2],
        })

    # Save to CSV
    pred_df = pd.DataFrame(rows)
    pred_df.to_csv(output_path, index=False)

    return pred_df


def validate_predictions(pred_df: pd.DataFrame, test_df: pd.DataFrame,
                         articles_df: pd.DataFrame) -> dict:
    """
    Validate that predictions are complete and valid.

    Checks:
    - Every test query has a prediction
    - All predicted article IDs exist
    - No duplicate predictions within a single query
    - Exactly 3 ranks per query
    """
    valid_aids = set(articles_df["article_id"].tolist())
    test_qids = set(test_df["query_id"].tolist())
    pred_qids = set(pred_df["query_id"].tolist())

    issues = []

    # Check coverage
    missing = test_qids - pred_qids
    if missing:
        issues.append(f"Missing predictions for {len(missing)} queries: {missing}")

    extra = pred_qids - test_qids
    if extra:
        issues.append(f"Extra predictions for {len(extra)} unknown queries: {extra}")

    # Check each prediction row
    for _, row in pred_df.iterrows():
        qid = row["query_id"]
        ranks = [row["rank_1"], row["rank_2"], row["rank_3"]]

        # Check all IDs are valid
        for i, aid in enumerate(ranks, 1):
            if aid and aid not in valid_aids:
                issues.append(f"{qid}: rank_{i} = '{aid}' is not a valid article ID")

        # Check for duplicates within a query
        non_empty = [r for r in ranks if r]
        if len(non_empty) != len(set(non_empty)):
            issues.append(f"{qid}: duplicate article IDs in predictions")

    return {
        "valid": len(issues) == 0,
        "n_predictions": len(pred_df),
        "n_expected": len(test_df),
        "issues": issues,
    }
