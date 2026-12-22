"""
main.py
========
Master orchestrator for the Stripe Help Center Search Engine.

Runs the complete pipeline:
1. Load and analyze data
2. Build and evaluate all 4 search versions
3. Cross-validate with leakage prevention
4. Perform error analysis
5. Generate test predictions
6. Create performance comparison charts
7. Save all outputs
"""

import sys
import os
import json
import pandas as pd
import numpy as np

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src.preprocessing import (
    load_articles, load_queries, get_dataset_stats, build_synonym_map,
    preprocess_text, clean_query
)
from src.baseline_search import BaselineSearch
from src.tfidf_search import TFIDFSearch
from src.bm25_search import BM25Search
from src.hybrid_search import HybridSearch
from src.evaluation import (
    evaluate_model, cross_validate, find_failures, find_cv_failures
)
from src.predict import generate_predictions, validate_predictions


def print_header(title: str):
    """Print a formatted section header."""
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def print_subheader(title: str):
    print(f"\n── {title} {'─' * max(0, 60 - len(title))}")


def main():
    # ══════════════════════════════════════════════════════════════════════
    #  STEP 1: Load Data
    # ══════════════════════════════════════════════════════════════════════
    print_header("STEP 1: Loading Datasets")

    data_dir = os.path.join(PROJECT_ROOT, "data")
    articles_df = load_articles(os.path.join(data_dir, "articles.csv"))
    train_df = load_queries(os.path.join(data_dir, "queries_train.csv"))
    test_df = load_queries(os.path.join(data_dir, "queries_test.csv"))

    print(f"  Articles:        {len(articles_df)} articles across "
          f"{articles_df['category'].nunique()} categories")
    print(f"  Training queries: {len(train_df)} labelled queries")
    print(f"  Test queries:     {len(test_df)} unlabelled queries")

    # Dataset statistics
    stats = get_dataset_stats(articles_df, train_df, test_df)
    print_subheader("Category Distribution")
    for cat, count in stats["articles"]["category_counts"].items():
        print(f"    {cat:20s} {count} articles")

    print_subheader("Vocabulary Gap Examples")
    examples = [
        ("fight a chargeback", "responding to a dispute", "A105"),
        ("money didn't reach my bank", "payout delayed", "A102"),
        ("1099 form", "tax documents", "A115"),
        ("2fa / two factor login", "two-step authentication", "A118"),
    ]
    for customer, article, aid in examples:
        print(f"    Customer: \"{customer}\"")
        print(f"    Article:  \"{article}\" ({aid})")
        print()

    # ══════════════════════════════════════════════════════════════════════
    #  STEP 2: Build and Evaluate All Search Versions
    # ══════════════════════════════════════════════════════════════════════
    print_header("STEP 2: Building Search Engines")

    # --- V1: Baseline ---
    print_subheader("V1: Keyword Matching (Word Overlap)")
    v1 = BaselineSearch()
    v1.fit(articles_df)
    v1_results = evaluate_model(v1, train_df)
    print(f"  Recall@3 = {v1_results['recall_at_k']:.4f}")
    print(f"  MRR      = {v1_results['mrr']:.4f}")

    # --- V2: TF-IDF ---
    print_subheader("V2: TF-IDF Cosine Similarity")
    v2 = TFIDFSearch()
    v2.fit(articles_df)
    v2_results = evaluate_model(v2, train_df)
    print(f"  Recall@3 = {v2_results['recall_at_k']:.4f}")
    print(f"  MRR      = {v2_results['mrr']:.4f}")

    # --- V3: BM25 ---
    print_subheader("V3: BM25 (Okapi)")
    v3 = BM25Search(k1=1.5, b=0.75)
    v3.fit(articles_df)
    v3_results = evaluate_model(v3, train_df)
    print(f"  Recall@3 = {v3_results['recall_at_k']:.4f}")
    print(f"  MRR      = {v3_results['mrr']:.4f}")

    # --- V4: Hybrid ---
    print_subheader("V4: Hybrid (BM25 + Title Boost + Synonyms)")
    v4 = HybridSearch(k1=1.5, b=0.75, title_weight=3)
    v4.fit(articles_df, train_df)
    v4_results = evaluate_model(v4, train_df)
    print(f"  Recall@3 = {v4_results['recall_at_k']:.4f}  (full training, may overfit)")
    print(f"  MRR      = {v4_results['mrr']:.4f}")

    # ══════════════════════════════════════════════════════════════════════
    #  STEP 3: Cross-Validated Evaluation (Leakage-Free)
    # ══════════════════════════════════════════════════════════════════════
    print_header("STEP 3: 5-Fold Cross-Validated Evaluation")

    # Factory functions for CV
    def v1_factory(_train_fold):
        engine = BaselineSearch()
        engine.fit(articles_df)
        return engine

    def v2_factory(_train_fold):
        engine = TFIDFSearch()
        engine.fit(articles_df)
        return engine

    def v3_factory(_train_fold):
        engine = BM25Search(k1=1.5, b=0.75)
        engine.fit(articles_df)
        return engine

    def v4_factory(train_fold):
        engine = HybridSearch(k1=1.5, b=0.75, title_weight=3)
        engine.fit(articles_df, train_fold)
        return engine

    cv_results = {}
    for name, factory in [("V1: Keyword Matching", v1_factory),
                          ("V2: TF-IDF", v2_factory),
                          ("V3: BM25", v3_factory),
                          ("V4: Hybrid", v4_factory)]:
        result = cross_validate(factory, train_df, n_folds=5)
        cv_results[name] = result
        print(f"  {name:30s}  Recall@3={result['recall_at_k']:.4f}  "
              f"MRR={result['mrr']:.4f}")

    # ══════════════════════════════════════════════════════════════════════
    #  STEP 4: Error Analysis
    # ══════════════════════════════════════════════════════════════════════
    print_header("STEP 4: Error Analysis (V4, Cross-Validated)")

    cv_failures = find_cv_failures(v4_factory, train_df, n_folds=5)
    print(f"  Total CV failures: {len(cv_failures)} / {len(train_df)}")

    # Pick 3 distinct failures (by target article)
    seen_articles = set()
    selected_failures = []
    for f in cv_failures:
        if f["relevant"] not in seen_articles:
            seen_articles.add(f["relevant"])
            selected_failures.append(f)
            if len(selected_failures) >= 3:
                break

    # If not enough from V4 CV, supplement with V3 failures
    if len(selected_failures) < 3:
        v3_failures = find_failures(v3, train_df)
        for f in v3_failures:
            if f["relevant"] not in seen_articles:
                seen_articles.add(f["relevant"])
                selected_failures.append(f)
                if len(selected_failures) >= 3:
                    break

    error_rows = []
    for i, f in enumerate(selected_failures, 1):
        art = articles_df[articles_df["article_id"] == f["relevant"]].iloc[0]
        pred_titles = []
        for aid in f["predicted_top3"]:
            match = articles_df[articles_df["article_id"] == aid]
            pred_titles.append(match.iloc[0]["title"] if len(match) > 0 else "?")

        q_clean = " ".join(clean_query(f["query"]))
        art_tokens = set(preprocess_text(art["title"] + " " + art["body"]))
        query_tokens = set(clean_query(f["query"]))
        overlap = query_tokens & art_tokens

        # Determine failure reason
        if len(overlap) == 0:
            reason = (f"Zero word overlap between cleaned query [{q_clean}] "
                      f"and article. Customer vocabulary completely diverges "
                      f"from article text. Synonym bridge unavailable in "
                      f"held-out CV fold.")
        else:
            reason = (f"Only {len(overlap)} shared word(s) {overlap}. "
                      f"Key query terms missing from article vocabulary.")

        print(f"\n  Failure {i}:")
        print(f"    Query:    \"{f['query']}\"")
        print(f"    Expected: {f['relevant']} — {art['title']}")
        print(f"    Got:      {f['predicted_top3']} (rank {f['actual_rank']})")
        print(f"    Reason:   {reason}")

        error_rows.append({
            "failure_num": i,
            "query_id": f["query_id"],
            "query": f["query"],
            "expected_article": f["relevant"],
            "expected_title": art["title"],
            "predicted_rank_1": f["predicted_top3"][0],
            "predicted_rank_2": f["predicted_top3"][1],
            "predicted_rank_3": f["predicted_top3"][2],
            "actual_rank": f["actual_rank"],
            "reason": reason,
        })

    # Save error analysis
    error_df = pd.DataFrame(error_rows)
    error_path = os.path.join(PROJECT_ROOT, "outputs", "error_analysis.csv")
    error_df.to_csv(error_path, index=False)
    print(f"\n  Saved error analysis → {error_path}")

    # ══════════════════════════════════════════════════════════════════════
    #  STEP 5: Generate Test Predictions
    # ══════════════════════════════════════════════════════════════════════
    print_header("STEP 5: Generating Test Predictions")

    pred_path = os.path.join(PROJECT_ROOT, "outputs", "predictions.csv")
    pred_df = generate_predictions(v4, test_df, pred_path)

    # Validate
    validation = validate_predictions(pred_df, test_df, articles_df)
    print(f"  Predictions generated: {validation['n_predictions']}")
    print(f"  Expected queries:      {validation['n_expected']}")
    print(f"  Valid: {validation['valid']}")
    if validation['issues']:
        for issue in validation['issues']:
            print(f"    ⚠ {issue}")
    print(f"  Saved → {pred_path}")

    # ══════════════════════════════════════════════════════════════════════
    #  STEP 6: Save Evaluation Results
    # ══════════════════════════════════════════════════════════════════════
    print_header("STEP 6: Saving Evaluation Results")

    eval_rows = []
    for name, result in cv_results.items():
        eval_rows.append({
            "version": name,
            "recall_at_3": round(result["recall_at_k"], 4),
            "mrr": round(result["mrr"], 4),
            "n_queries": result["n_queries"],
            "n_folds": result["n_folds"],
        })

    eval_df = pd.DataFrame(eval_rows)
    eval_path = os.path.join(PROJECT_ROOT, "outputs", "evaluation_results.csv")
    eval_df.to_csv(eval_path, index=False)
    print(f"  Saved → {eval_path}")
    print()
    print(eval_df.to_string(index=False))

    # ══════════════════════════════════════════════════════════════════════
    #  STEP 7: Generate Performance Charts
    # ══════════════════════════════════════════════════════════════════════
    print_header("STEP 7: Generating Performance Charts")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.ticker as mticker

        versions = [r["version"] for r in eval_rows]
        recalls = [r["recall_at_3"] for r in eval_rows]
        mrrs = [r["mrr"] for r in eval_rows]

        # --- Chart 1: Recall@3 Comparison ---
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        colors = ["#636EFA", "#EF553B", "#00CC96", "#AB63FA"]

        # Recall@3 bar chart
        ax = axes[0]
        bars = ax.bar(versions, recalls, color=colors, edgecolor="white",
                      linewidth=1.5, width=0.6)
        ax.set_title("Recall@3 by Search Version", fontsize=14, fontweight="bold")
        ax.set_ylabel("Recall@3", fontsize=12)
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
        ax.grid(axis="y", alpha=0.3)
        for bar, val in zip(bars, recalls):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                    f"{val:.1%}", ha="center", fontsize=11, fontweight="bold")
        ax.tick_params(axis="x", rotation=15)

        # MRR bar chart
        ax = axes[1]
        bars = ax.bar(versions, mrrs, color=colors, edgecolor="white",
                      linewidth=1.5, width=0.6)
        ax.set_title("MRR by Search Version", fontsize=14, fontweight="bold")
        ax.set_ylabel("Mean Reciprocal Rank", fontsize=12)
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
        ax.grid(axis="y", alpha=0.3)
        for bar, val in zip(bars, mrrs):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                    f"{val:.1%}", ha="center", fontsize=11, fontweight="bold")
        ax.tick_params(axis="x", rotation=15)

        plt.tight_layout()
        chart1_path = os.path.join(PROJECT_ROOT, "outputs", "metrics_comparison.png")
        plt.savefig(chart1_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved metrics chart → {chart1_path}")

        # --- Chart 2: Improvement progression ---
        fig, ax = plt.subplots(figsize=(10, 5))
        x = range(len(versions))
        ax.plot(x, recalls, "o-", color="#636EFA", linewidth=2.5,
                markersize=10, label="Recall@3", zorder=5)
        ax.plot(x, mrrs, "s--", color="#EF553B", linewidth=2.5,
                markersize=10, label="MRR", zorder=5)

        for i in range(len(versions)):
            ax.annotate(f"{recalls[i]:.1%}", (i, recalls[i]),
                        textcoords="offset points", xytext=(0, 12),
                        ha="center", fontsize=10, fontweight="bold",
                        color="#636EFA")
            ax.annotate(f"{mrrs[i]:.1%}", (i, mrrs[i]),
                        textcoords="offset points", xytext=(0, -18),
                        ha="center", fontsize=10, fontweight="bold",
                        color="#EF553B")

        ax.set_xticks(x)
        ax.set_xticklabels(versions, fontsize=10)
        ax.set_ylabel("Score", fontsize=12)
        ax.set_title("Search Performance Progression", fontsize=14,
                      fontweight="bold")
        ax.set_ylim(0.3, 1.05)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
        ax.legend(fontsize=11, loc="lower right")
        ax.grid(axis="y", alpha=0.3)

        plt.tight_layout()
        chart2_path = os.path.join(PROJECT_ROOT, "outputs",
                                   "performance_progression.png")
        plt.savefig(chart2_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved progression chart → {chart2_path}")

        # --- Chart 3: Category-level performance (V4) ---
        fig, ax = plt.subplots(figsize=(10, 5))
        # Merge train queries with article categories
        merged = train_df.merge(
            articles_df[["article_id", "category"]],
            left_on="relevant_article_id",
            right_on="article_id",
            how="left"
        )
        cat_recall = {}
        for cat in merged["category"].unique():
            cat_queries = merged[merged["category"] == cat]
            correct = 0
            total = 0
            for _, row in cat_queries.iterrows():
                ranked = v4.rank_all(row["query"])
                if row["relevant_article_id"] in ranked[:3]:
                    correct += 1
                total += 1
            cat_recall[cat] = correct / total if total > 0 else 0

        cats = sorted(cat_recall.keys())
        cat_vals = [cat_recall[c] for c in cats]
        bar_colors = plt.cm.Set2(np.linspace(0, 1, len(cats)))

        bars = ax.barh(cats, cat_vals, color=bar_colors, edgecolor="white",
                       linewidth=1.5)
        ax.set_xlabel("Recall@3", fontsize=12)
        ax.set_title("V4 Recall@3 by Article Category", fontsize=14,
                      fontweight="bold")
        ax.set_xlim(0, 1.1)
        ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
        for bar, val in zip(bars, cat_vals):
            ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
                    f"{val:.0%}", va="center", fontsize=11, fontweight="bold")
        ax.grid(axis="x", alpha=0.3)

        plt.tight_layout()
        chart3_path = os.path.join(PROJECT_ROOT, "outputs",
                                   "category_performance.png")
        plt.savefig(chart3_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved category chart → {chart3_path}")

    except ImportError:
        print("  ⚠ matplotlib not available — skipping charts")

    # ══════════════════════════════════════════════════════════════════════
    #  FINAL SUMMARY
    # ══════════════════════════════════════════════════════════════════════
    print_header("FINAL SUMMARY")

    print(f"""
  ┌─────────────────────────────────────────────────────────┐
  │  Stripe Intelligent Help Center Search Engine           │
  ├─────────────────────────────────────────────────────────┤
  │  Articles indexed:   {len(articles_df):>4}                              │
  │  Training queries:   {len(train_df):>4}                              │
  │  Test predictions:   {len(test_df):>4}                              │
  ├─────────────────────────────────────────────────────────┤
  │  Best Model: V4 Hybrid (BM25 + Title Boost + Synonyms) │
  │  Recall@3 (CV):  {cv_results['V4: Hybrid']['recall_at_k']:.4f}                             │
  │  MRR (CV):       {cv_results['V4: Hybrid']['mrr']:.4f}                             │
  │  CV Failures:    {len(cv_failures):>4} / {len(train_df)}                          │
  └─────────────────────────────────────────────────────────┘

  Output files:
    • outputs/predictions.csv        — test set predictions
    • outputs/evaluation_results.csv — metrics comparison
    • outputs/error_analysis.csv     — failure case details
    • outputs/metrics_comparison.png — bar chart
    • outputs/performance_progression.png — line chart
    • outputs/category_performance.png — per-category chart
""")

    # Return results for use by other scripts
    return {
        "cv_results": cv_results,
        "cv_failures": cv_failures,
        "selected_failures": selected_failures,
        "v4_engine": v4,
        "articles_df": articles_df,
        "train_df": train_df,
        "test_df": test_df,
    }


if __name__ == "__main__":
    main()
