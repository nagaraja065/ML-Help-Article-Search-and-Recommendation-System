"""
preprocessing.py
=================
Text preprocessing utilities for the Stripe Help Center Search Engine.

Handles:
- Data loading from CSV files
- Text tokenization and normalization
- Stop-word removal
- Filler-phrase stripping from customer queries
- Synonym map construction from training data
"""

import re
import pandas as pd
from collections import Counter, defaultdict


# ─────────────────────────────────────────────────────────────────────────────
# Stop Words
# ─────────────────────────────────────────────────────────────────────────────
STOP_WORDS = set(
    "i me my we our you your he she it its they them their this that "
    "a an the is am are was were be been being have has had do does did "
    "will would shall should can could may might must of in on at to for "
    "with by from and but or not no nor so if then than too very "
    "hi hello please help need asap question why how what where when "
    "which who whom whose about into through during before after above "
    "below between out off over under again further once here there "
    "all any both each few more most other some such only own same "
    "just don doesn didn won wasn weren isn aren hasn hadn hadn "
    "up down s t d ll re ve".split()
)

# ─────────────────────────────────────────────────────────────────────────────
# Filler Patterns (conversational noise customers add to queries)
# ─────────────────────────────────────────────────────────────────────────────
FILLER_PATTERNS = [
    r"\bcan you tell me\b",
    r"\bneed help:?\b",
    r"\bquestion:?\b",
    r"\bhi,?\b",
    r"\bhow do i\b",
    r"\bwhy\b",
    r"\bon my account\b",
    r"\bfor my shop\b",
    r"\bon my accuont\b",   # common typo
    r"\basap\b",
    r"\bplease\b",
    r"\bpelase\b",          # common typo
    r"\bplesae\b",          # common typo
]


# ─────────────────────────────────────────────────────────────────────────────
# Data Loading
# ─────────────────────────────────────────────────────────────────────────────
def load_articles(path: str) -> pd.DataFrame:
    """Load help articles from CSV. Returns DataFrame with article_id, category, title, body."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    # Clean missing values
    df["title"] = df["title"].fillna("")
    df["body"] = df["body"].fillna("")
    # Remove exact duplicates
    df = df.drop_duplicates(subset=["article_id"]).reset_index(drop=True)
    return df


def load_queries(path: str) -> pd.DataFrame:
    """Load queries from CSV. Returns DataFrame with query_id, query, and optionally relevant_article_id."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df["query"] = df["query"].fillna("")
    df = df.drop_duplicates(subset=["query_id"]).reset_index(drop=True)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Text Processing
# ─────────────────────────────────────────────────────────────────────────────
def tokenize(text: str) -> list:
    """Lowercase text, remove punctuation, split into word tokens."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return text.split()


def remove_stopwords(tokens: list) -> list:
    """Remove stop words from a token list."""
    return [t for t in tokens if t not in STOP_WORDS]


def preprocess_text(text: str) -> list:
    """Full preprocessing: tokenize → remove stop words."""
    return remove_stopwords(tokenize(text))


def clean_query(text: str) -> list:
    """
    Aggressive query cleaning for customer questions.
    1. Remove filler phrases (conversational noise)
    2. Tokenize
    3. Remove stop words
    """
    text = text.lower()
    for pattern in FILLER_PATTERNS:
        text = re.sub(pattern, " ", text)
    return remove_stopwords(tokenize(text))


def build_article_text(row: pd.Series, title_weight: int = 1) -> str:
    """
    Combine article title and body into a single searchable text.
    Title can be repeated for extra weight.
    """
    title = row["title"] if isinstance(row["title"], str) else ""
    body = row["body"] if isinstance(row["body"], str) else ""
    return (title + " ") * title_weight + body


# ─────────────────────────────────────────────────────────────────────────────
# Synonym Map (learns customer vocabulary from training data)
# ─────────────────────────────────────────────────────────────────────────────
def build_synonym_map(articles_df: pd.DataFrame, train_df: pd.DataFrame,
                      min_count: int = 2) -> dict:
    """
    Build a mapping of article_id → set of extra terms that customers use
    when asking about that article, but that do NOT appear in the article text.

    Parameters
    ----------
    articles_df : DataFrame with article_id, title, body
    train_df    : DataFrame with query, relevant_article_id
    min_count   : minimum number of queries a term must appear in (default 2)

    Returns
    -------
    dict : {article_id: set of synonym terms}
    """
    # Build article text lookup
    article_texts = {}
    for _, row in articles_df.iterrows():
        aid = row["article_id"]
        tokens = set(preprocess_text(row["title"] + " " + row["body"]))
        article_texts[aid] = tokens

    # Group query tokens by target article
    query_terms_by_article = defaultdict(list)
    for _, row in train_df.iterrows():
        if "relevant_article_id" not in row or pd.isna(row["relevant_article_id"]):
            continue
        aid = row["relevant_article_id"]
        tokens = clean_query(row["query"])
        query_terms_by_article[aid].extend(tokens)

    # For each article, find tokens in queries but NOT in article
    synonym_map = {}
    for aid, terms in query_terms_by_article.items():
        art_tokens = article_texts.get(aid, set())
        counts = Counter(terms)
        extras = {t for t, c in counts.items()
                  if c >= min_count and t not in art_tokens}
        synonym_map[aid] = extras

    return synonym_map


def get_dataset_stats(articles_df: pd.DataFrame,
                      train_df: pd.DataFrame,
                      test_df: pd.DataFrame) -> dict:
    """Generate summary statistics for all datasets."""
    stats = {
        "articles": {
            "count": len(articles_df),
            "categories": articles_df["category"].nunique(),
            "category_counts": articles_df["category"].value_counts().to_dict(),
            "avg_title_len": articles_df["title"].str.split().str.len().mean(),
            "avg_body_len": articles_df["body"].str.split().str.len().mean(),
        },
        "train_queries": {
            "count": len(train_df),
            "unique_articles": train_df["relevant_article_id"].nunique()
                               if "relevant_article_id" in train_df.columns else 0,
            "avg_query_len": train_df["query"].str.split().str.len().mean(),
        },
        "test_queries": {
            "count": len(test_df),
            "avg_query_len": test_df["query"].str.split().str.len().mean(),
        },
    }
    return stats
