"""
data_analysis.py
=================
Dataset analysis script for the Stripe Help Center Search Engine.

Generates:
- Dataset statistics and summaries
- Vocabulary gap analysis
- Query noise pattern analysis
- Article category distribution
- Visualizations saved to outputs/
"""

import sys
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import pandas as pd
import numpy as np
from collections import Counter

from src.preprocessing import (
    load_articles, load_queries, tokenize, preprocess_text,
    clean_query, get_dataset_stats
)


def main():
    print("=" * 70)
    print("  Stripe Help Center — Dataset Analysis")
    print("=" * 70)

    # ── Load Data ─────────────────────────────────────────────────────────
    data_dir = os.path.join(PROJECT_ROOT, "data")
    articles_df = load_articles(os.path.join(data_dir, "articles.csv"))
    train_df = load_queries(os.path.join(data_dir, "queries_train.csv"))
    test_df = load_queries(os.path.join(data_dir, "queries_test.csv"))

    # ── Basic Statistics ──────────────────────────────────────────────────
    print("\n1. DATASET OVERVIEW")
    print(f"   Articles:         {len(articles_df)}")
    print(f"   Categories:       {articles_df['category'].nunique()}")
    print(f"   Training queries: {len(train_df)}")
    print(f"   Test queries:     {len(test_df)}")

    print("\n2. ARTICLE SCHEMA")
    print(f"   Columns: {list(articles_df.columns)}")
    print(f"   Article IDs: {articles_df['article_id'].min()} to "
          f"{articles_df['article_id'].max()}")
    print(f"   Missing values:\n{articles_df.isnull().sum().to_string()}")

    print("\n3. QUERY SCHEMA")
    print(f"   Train columns: {list(train_df.columns)}")
    print(f"   Test columns:  {list(test_df.columns)}")

    # ── Category Distribution ─────────────────────────────────────────────
    print("\n4. ARTICLES PER CATEGORY")
    cat_counts = articles_df["category"].value_counts()
    for cat, count in cat_counts.items():
        bar = "█" * (count * 4)
        print(f"   {cat:15s} {count:2d}  {bar}")

    # ── Queries Per Article ───────────────────────────────────────────────
    print("\n5. TRAINING QUERIES PER ARTICLE")
    q_per_article = train_df["relevant_article_id"].value_counts().sort_index()
    for aid, count in q_per_article.items():
        title = articles_df[articles_df["article_id"] == aid].iloc[0]["title"]
        bar = "█" * count
        print(f"   {aid} ({count:2d}) {title[:40]:40s} {bar}")

    # ── Article Text Lengths ──────────────────────────────────────────────
    print("\n6. ARTICLE TEXT LENGTHS (words)")
    articles_df["title_len"] = articles_df["title"].str.split().str.len()
    articles_df["body_len"] = articles_df["body"].str.split().str.len()
    print(f"   Title: min={articles_df['title_len'].min()}, "
          f"max={articles_df['title_len'].max()}, "
          f"avg={articles_df['title_len'].mean():.1f}")
    print(f"   Body:  min={articles_df['body_len'].min()}, "
          f"max={articles_df['body_len'].max()}, "
          f"avg={articles_df['body_len'].mean():.1f}")

    # ── Query Length Analysis ─────────────────────────────────────────────
    print("\n7. QUERY LENGTHS (words)")
    train_df["query_len"] = train_df["query"].str.split().str.len()
    test_df["query_len"] = test_df["query"].str.split().str.len()
    print(f"   Train: min={train_df['query_len'].min()}, "
          f"max={train_df['query_len'].max()}, "
          f"avg={train_df['query_len'].mean():.1f}")
    print(f"   Test:  min={test_df['query_len'].min()}, "
          f"max={test_df['query_len'].max()}, "
          f"avg={test_df['query_len'].mean():.1f}")

    # ── Vocabulary Gap Analysis ───────────────────────────────────────────
    print("\n8. VOCABULARY GAP ANALYSIS")
    print("   Words customers use vs. words in articles:\n")

    gap_examples = []
    for _, row in train_df.iterrows():
        aid = row["relevant_article_id"]
        art_match = articles_df[articles_df["article_id"] == aid]
        if len(art_match) == 0:
            continue
        art = art_match.iloc[0]
        q_tokens = set(clean_query(row["query"]))
        a_tokens = set(preprocess_text(art["title"] + " " + art["body"]))
        novel = q_tokens - a_tokens
        if len(novel) > 0 and len(novel) <= 4:
            gap_examples.append({
                "query": row["query"],
                "article": aid,
                "title": art["title"],
                "novel_words": novel,
            })

    # Show top 10 interesting examples
    for ex in gap_examples[:10]:
        print(f"   Query:  \"{ex['query']}\"")
        print(f"   Article: {ex['article']} — {ex['title']}")
        print(f"   Novel words: {ex['novel_words']}")
        print()

    # ── Noise Pattern Analysis ────────────────────────────────────────────
    print("\n9. NOISE PATTERNS IN QUERIES")
    noise_patterns = {
        "starts with 'can you tell me'": 0,
        "starts with 'need help'": 0,
        "starts with 'question:'": 0,
        "starts with 'hi,'": 0,
        "starts with 'how do i'": 0,
        "contains 'asap'": 0,
        "contains 'please'": 0,
        "contains 'on my account'": 0,
        "contains 'for my shop'": 0,
    }
    for _, row in train_df.iterrows():
        q = row["query"].lower()
        if q.startswith("can you tell me"):
            noise_patterns["starts with 'can you tell me'"] += 1
        if q.startswith("need help"):
            noise_patterns["starts with 'need help'"] += 1
        if q.startswith("question:") or q.startswith("question "):
            noise_patterns["starts with 'question:'"] += 1
        if q.startswith("hi,") or q.startswith("hi "):
            noise_patterns["starts with 'hi,'"] += 1
        if q.startswith("how do i"):
            noise_patterns["starts with 'how do i'"] += 1
        if "asap" in q:
            noise_patterns["contains 'asap'"] += 1
        if "please" in q:
            noise_patterns["contains 'please'"] += 1
        if "on my account" in q:
            noise_patterns["contains 'on my account'"] += 1
        if "for my shop" in q:
            noise_patterns["contains 'for my shop'"] += 1

    for pattern, count in sorted(noise_patterns.items(),
                                  key=lambda x: -x[1]):
        pct = count / len(train_df) * 100
        print(f"   {pattern:40s} {count:3d} ({pct:.1f}%)")

    # ── Typo Detection ────────────────────────────────────────────────────
    print("\n10. TYPOS DETECTED IN QUERIES")
    # Build vocabulary from articles
    article_vocab = set()
    for _, row in articles_df.iterrows():
        article_vocab.update(tokenize(row["title"] + " " + row["body"]))

    # Find query words not in article vocab or standard English
    typo_candidates = Counter()
    for _, row in train_df.iterrows():
        for token in clean_query(row["query"]):
            if (token not in article_vocab and len(token) > 3
                    and not token.isdigit()):
                typo_candidates[token] += 1

    print("   Likely typos (words not in any article):")
    for word, count in typo_candidates.most_common(15):
        print(f"     \"{word}\" — appeared {count} time(s)")

    # ── Generate Charts ───────────────────────────────────────────────────
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        output_dir = os.path.join(PROJECT_ROOT, "outputs")

        # Category distribution
        fig, ax = plt.subplots(figsize=(8, 5))
        cat_counts.plot(kind="barh", color=plt.cm.Set2(
            np.linspace(0, 1, len(cat_counts))), ax=ax, edgecolor="white")
        ax.set_xlabel("Number of Articles")
        ax.set_title("Articles per Category", fontsize=14, fontweight="bold")
        ax.grid(axis="x", alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "category_distribution.png"),
                    dpi=150, bbox_inches="tight")
        plt.close()

        # Query length distribution
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].hist(train_df["query_len"], bins=15, color="#636EFA",
                     edgecolor="white", alpha=0.8)
        axes[0].set_title("Training Query Lengths", fontsize=12,
                           fontweight="bold")
        axes[0].set_xlabel("Words per query")
        axes[0].set_ylabel("Count")

        axes[1].hist(test_df["query_len"], bins=15, color="#EF553B",
                     edgecolor="white", alpha=0.8)
        axes[1].set_title("Test Query Lengths", fontsize=12, fontweight="bold")
        axes[1].set_xlabel("Words per query")
        axes[1].set_ylabel("Count")

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "query_length_distribution.png"),
                    dpi=150, bbox_inches="tight")
        plt.close()

        # Queries per article
        fig, ax = plt.subplots(figsize=(10, 6))
        q_per_article.plot(kind="bar", color="#00CC96", ax=ax,
                           edgecolor="white")
        ax.set_title("Training Queries per Article", fontsize=14,
                      fontweight="bold")
        ax.set_xlabel("Article ID")
        ax.set_ylabel("Number of Queries")
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "queries_per_article.png"),
                    dpi=150, bbox_inches="tight")
        plt.close()

        print("\n   Saved analysis charts to outputs/")

    except ImportError:
        print("\n   ⚠ matplotlib not available — skipping charts")

    print("\n" + "=" * 70)
    print("  Analysis complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
