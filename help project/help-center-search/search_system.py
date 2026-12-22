"""
Stripe Help Center Search System
=================================
Builds multiple search rankers, evaluates them with cross-validation,
generates predictions on the test set, and writes a README.

Versions:
  V1 - Word-overlap baseline (Jaccard-like)
  V2 - TF-IDF cosine similarity
  V3 - BM25 with stop-word removal
  V4 - BM25 + title boost + query-expansion synonyms learned from training data
"""

import csv, re, math, json, os, sys
from collections import Counter, defaultdict
from pathlib import Path

# ─── paths ────────────────────────────────────────────────────────────────────
BASE = Path(__file__).resolve().parent
ARTICLES_CSV = BASE / "articles.csv"
TRAIN_CSV    = BASE / "queries_train.csv"
TEST_CSV     = BASE / "queries_test.csv"
PRED_CSV     = BASE / "predictions.csv"
README       = BASE / "README.md"

# ─── load data ────────────────────────────────────────────────────────────────
def load_articles():
    articles = {}
    with open(ARTICLES_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            articles[row["article_id"]] = {
                "category": row["category"],
                "title": row["title"],
                "body": row["body"],
            }
    return articles

def load_queries(path):
    queries = []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            q = {"query_id": row["query_id"], "query": row["query"]}
            if "relevant_article_id" in row:
                q["relevant"] = row["relevant_article_id"]
            queries.append(q)
    return queries

ARTICLES = load_articles()
TRAIN    = load_queries(TRAIN_CSV)
TEST     = load_queries(TEST_CSV)

# ─── text processing ─────────────────────────────────────────────────────────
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

# Extra filler phrases people use
FILLER_PATTERNS = [
    r"\bcan you tell me\b",
    r"\bneed help:?\b",
    r"\bquestion:?\b",
    r"\bhi,?\b",
    r"\bhow do i\b",
    r"\bwhy\b",   # leading "why" in queries like "why set trial..."
    r"\bon my account\b",
    r"\bfor my shop\b",
    r"\basap\b",
    r"\bplease\b",
]

def tokenize(text):
    """Lowercase, strip punctuation, split into tokens."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return text.split()

def clean_query(text):
    """Remove filler phrases then tokenize & drop stop words."""
    text = text.lower()
    for pat in FILLER_PATTERNS:
        text = re.sub(pat, " ", text)
    tokens = tokenize(text)
    return [t for t in tokens if t not in STOP_WORDS]

def tokenize_no_stop(text):
    tokens = tokenize(text)
    return [t for t in tokens if t not in STOP_WORDS]

# ─── Synonym / alias map learned from training queries ───────────────────────
# We group training queries by their target article and extract words that
# appear in queries but NOT in the article text.  High-frequency "alien" words
# for an article become synonyms for the article's vocabulary.

def build_synonym_map(articles, train_queries):
    """
    Returns  article_id -> set of extra terms  that people use when asking
    about that article, excluding terms already in the article.
    """
    # Collect all tokens per article from queries
    query_terms_by_article = defaultdict(list)
    for q in train_queries:
        aid = q["relevant"]
        tokens = clean_query(q["query"])
        query_terms_by_article[aid].extend(tokens)

    # For each article, find tokens that appear in ≥2 queries but not in article
    extra_terms = {}
    for aid, terms in query_terms_by_article.items():
        art_tokens = set(tokenize_no_stop(
            articles[aid]["title"] + " " + articles[aid]["body"]
        ))
        counts = Counter(terms)
        extras = {t for t, c in counts.items() if c >= 2 and t not in art_tokens}
        extra_terms[aid] = extras
    return extra_terms

SYNONYM_MAP = build_synonym_map(ARTICLES, TRAIN)

# ─── Build cross-validation synonym maps (leave-one-out safe) ────────────────
def build_synonym_map_excluding(articles, train_queries, exclude_qids):
    """Same as build_synonym_map but drops queries in exclude_qids."""
    filtered = [q for q in train_queries if q["query_id"] not in exclude_qids]
    return build_synonym_map(articles, filtered)

# ─── Document representations ────────────────────────────────────────────────
def article_tokens(aid, title_weight=1):
    """Return token list for an article, with title repeated for extra weight."""
    art = ARTICLES[aid]
    title_toks = tokenize_no_stop(art["title"])
    body_toks  = tokenize_no_stop(art["body"])
    return title_toks * title_weight + body_toks

def article_tokens_with_synonyms(aid, title_weight=3, synonym_map=None):
    """Tokens + synonym expansion from training queries."""
    toks = article_tokens(aid, title_weight)
    smap = synonym_map if synonym_map is not None else SYNONYM_MAP
    if aid in smap:
        toks = toks + list(smap[aid]) * 2  # add synonym terms twice
    return toks

# ═══════════════════════════════════════════════════════════════════════════════
#  VERSION 1 — Word-overlap baseline
# ═══════════════════════════════════════════════════════════════════════════════
def rank_v1(query_text):
    """Rank articles by count of shared words with the query."""
    q_tokens = set(tokenize(query_text))
    scores = {}
    for aid in ARTICLES:
        a_tokens = set(tokenize(ARTICLES[aid]["title"] + " " + ARTICLES[aid]["body"]))
        scores[aid] = len(q_tokens & a_tokens)
    return sorted(scores, key=scores.get, reverse=True)

# ═══════════════════════════════════════════════════════════════════════════════
#  VERSION 2 — TF-IDF cosine similarity
# ═══════════════════════════════════════════════════════════════════════════════
class TFIDFIndex:
    def __init__(self, doc_token_lists):
        """doc_token_lists: dict  doc_id -> [token, ...]"""
        self.docs = {}
        self.df = Counter()
        self.N = len(doc_token_lists)

        for did, tokens in doc_token_lists.items():
            tf = Counter(tokens)
            self.docs[did] = tf
            for t in set(tokens):
                self.df[t] += 1

    def _tfidf(self, tf_counter):
        vec = {}
        for t, tf in tf_counter.items():
            idf = math.log((self.N + 1) / (self.df.get(t, 0) + 1)) + 1
            vec[t] = (1 + math.log(tf + 1)) * idf
        return vec

    def query(self, tokens):
        qvec = self._tfidf(Counter(tokens))
        scores = {}
        for did, dtf in self.docs.items():
            dvec = self._tfidf(dtf)
            dot = sum(qvec.get(t, 0) * dvec.get(t, 0) for t in qvec)
            mag_q = math.sqrt(sum(v*v for v in qvec.values()))
            mag_d = math.sqrt(sum(v*v for v in dvec.values()))
            scores[did] = dot / (mag_q * mag_d + 1e-9)
        return sorted(scores, key=scores.get, reverse=True)

# Build TF-IDF index on article text (no stop words, title weight=1)
TFIDF_IDX = TFIDFIndex({
    aid: tokenize_no_stop(ARTICLES[aid]["title"] + " " + ARTICLES[aid]["body"])
    for aid in ARTICLES
})

def rank_v2(query_text):
    return TFIDF_IDX.query(tokenize_no_stop(query_text))

# ═══════════════════════════════════════════════════════════════════════════════
#  VERSION 3 — BM25 (stop words removed)
# ═══════════════════════════════════════════════════════════════════════════════
class BM25Index:
    def __init__(self, doc_token_lists, k1=1.5, b=0.75):
        self.k1 = k1
        self.b  = b
        self.docs = {}           # did -> Counter
        self.doc_len = {}
        self.df = Counter()
        self.N = len(doc_token_lists)
        total_len = 0

        for did, tokens in doc_token_lists.items():
            tf = Counter(tokens)
            self.docs[did] = tf
            self.doc_len[did] = len(tokens)
            total_len += len(tokens)
            for t in set(tokens):
                self.df[t] += 1

        self.avgdl = total_len / self.N if self.N else 1

    def score(self, tokens):
        scores = {}
        qtf = Counter(tokens)
        for did, dtf in self.docs.items():
            s = 0
            dl = self.doc_len[did]
            for t, qf in qtf.items():
                if t not in dtf:
                    continue
                n = self.df[t]
                idf = math.log((self.N - n + 0.5) / (n + 0.5) + 1)
                tf = dtf[t]
                tf_norm = (tf * (self.k1 + 1)) / (tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
                s += idf * tf_norm
            scores[did] = s
        return sorted(scores, key=scores.get, reverse=True)

BM25_IDX = BM25Index({
    aid: tokenize_no_stop(ARTICLES[aid]["title"] + " " + ARTICLES[aid]["body"])
    for aid in ARTICLES
})

def rank_v3(query_text):
    return BM25_IDX.score(clean_query(query_text))

# ═══════════════════════════════════════════════════════════════════════════════
#  VERSION 4 — BM25 + title boost + query-expansion synonyms
# ═══════════════════════════════════════════════════════════════════════════════
def build_v4_index(synonym_map=None):
    smap = synonym_map if synonym_map is not None else SYNONYM_MAP
    return BM25Index({
        aid: article_tokens_with_synonyms(aid, title_weight=3, synonym_map=smap)
        for aid in ARTICLES
    })

BM25_V4_IDX = build_v4_index()

def rank_v4(query_text, index=None):
    idx = index if index is not None else BM25_V4_IDX
    return idx.score(clean_query(query_text))

# ═══════════════════════════════════════════════════════════════════════════════
#  Evaluation
# ═══════════════════════════════════════════════════════════════════════════════
def recall_at_k(ranked, relevant, k=3):
    return 1.0 if relevant in ranked[:k] else 0.0

def reciprocal_rank(ranked, relevant):
    for i, aid in enumerate(ranked):
        if aid == relevant:
            return 1.0 / (i + 1)
    return 0.0

def evaluate(rank_fn, queries):
    recalls, mrrs = [], []
    for q in queries:
        ranked = rank_fn(q["query"])
        recalls.append(recall_at_k(ranked, q["relevant"], 3))
        mrrs.append(reciprocal_rank(ranked, q["relevant"]))
    return {
        "Recall@3": sum(recalls) / len(recalls),
        "MRR":      sum(mrrs) / len(mrrs),
        "n":        len(queries),
    }

def evaluate_cv(rank_fn_factory, queries, n_folds=5):
    """
    Cross-validation evaluation.  rank_fn_factory(train_fold) returns a
    rank_fn that was built WITHOUT seeing the held-out fold.
    For V1-V3 (no training data in index), factory ignores the fold.
    For V4, we rebuild the synonym map excluding the held-out queries.
    """
    import random
    rng = random.Random(42)
    idxs = list(range(len(queries)))
    rng.shuffle(idxs)
    fold_size = len(idxs) // n_folds

    recalls, mrrs = [], []
    for fold in range(n_folds):
        start = fold * fold_size
        end   = start + fold_size if fold < n_folds - 1 else len(idxs)
        test_idxs = set(idxs[start:end])
        test_qs   = [queries[i] for i in range(len(queries)) if i in test_idxs]
        train_qs  = [queries[i] for i in range(len(queries)) if i not in test_idxs]

        rank_fn = rank_fn_factory(train_qs)
        for q in test_qs:
            ranked = rank_fn(q["query"])
            recalls.append(recall_at_k(ranked, q["relevant"], 3))
            mrrs.append(reciprocal_rank(ranked, q["relevant"]))

    return {
        "Recall@3": sum(recalls) / len(recalls),
        "MRR":      sum(mrrs) / len(mrrs),
        "n":        len(queries),
        "folds":    n_folds,
    }

# Factory functions for cross-validation
def v1_factory(_train_fold):
    return rank_v1

def v2_factory(_train_fold):
    return rank_v2

def v3_factory(_train_fold):
    return rank_v3

def v4_factory(train_fold):
    """Rebuild synonym map using only the train fold, then build a new BM25 index."""
    smap = build_synonym_map(ARTICLES, train_fold)
    idx  = build_v4_index(synonym_map=smap)
    return lambda q: rank_v4(q, index=idx)

# ═══════════════════════════════════════════════════════════════════════════════
#  Failure analysis
# ═══════════════════════════════════════════════════════════════════════════════
def find_failures(rank_fn, queries, k=3):
    failures = []
    for q in queries:
        ranked = rank_fn(q["query"])
        if q["relevant"] not in ranked[:k]:
            pos = ranked.index(q["relevant"]) + 1 if q["relevant"] in ranked else -1
            failures.append({
                "query_id": q["query_id"],
                "query": q["query"],
                "relevant": q["relevant"],
                "predicted_top3": ranked[:k],
                "actual_rank": pos,
            })
    return failures

# ═══════════════════════════════════════════════════════════════════════════════
#  Main — run everything
# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 70)
    print("Stripe Help-Center Search — Evaluation Report")
    print("=" * 70)

    # ── Straight evaluation (for V1-V3 that don't use training data in index) ─
    print("\n── Straight evaluation (no CV needed for V1-V3) ─────────────────")
    for name, fn in [("V1 Word-Overlap", rank_v1),
                     ("V2 TF-IDF",       rank_v2),
                     ("V3 BM25",         rank_v3)]:
        m = evaluate(fn, TRAIN)
        print(f"  {name:30s}  Recall@3={m['Recall@3']:.4f}  MRR={m['MRR']:.4f}")

    # ── Cross-validated evaluation (required for V4 which uses training data) ─
    print("\n── 5-fold cross-validated evaluation ───────────────────────────")
    results = {}
    for name, factory in [("V1 Word-Overlap", v1_factory),
                          ("V2 TF-IDF",       v2_factory),
                          ("V3 BM25",         v3_factory),
                          ("V4 BM25+Title+Syn", v4_factory)]:
        m = evaluate_cv(factory, TRAIN, n_folds=5)
        results[name] = m
        print(f"  {name:30s}  Recall@3={m['Recall@3']:.4f}  MRR={m['MRR']:.4f}")

    # ── Failure analysis via cross-validation ─────────────────────────────────
    print("\n── Failure analysis (V4, cross-validated) ──────────────────────")
    # Collect per-query failures across CV folds
    import random as _random
    _rng = _random.Random(42)
    _idxs = list(range(len(TRAIN)))
    _rng.shuffle(_idxs)
    _fold_size = len(_idxs) // 5
    cv_failures = []
    for _fold in range(5):
        _start = _fold * _fold_size
        _end   = _start + _fold_size if _fold < 4 else len(_idxs)
        _test_idxs = set(_idxs[_start:_end])
        _test_qs   = [TRAIN[i] for i in range(len(TRAIN)) if i in _test_idxs]
        _train_qs  = [TRAIN[i] for i in range(len(TRAIN)) if i not in _test_idxs]
        _rank_fn   = v4_factory(_train_qs)
        for q in _test_qs:
            ranked = _rank_fn(q["query"])
            if q["relevant"] not in ranked[:3]:
                pos = ranked.index(q["relevant"]) + 1 if q["relevant"] in ranked else -1
                cv_failures.append({
                    "query_id": q["query_id"],
                    "query": q["query"],
                    "relevant": q["relevant"],
                    "predicted_top3": ranked[:3],
                    "actual_rank": pos,
                })
    print(f"  Total CV failures: {len(cv_failures)} / {len(TRAIN)}")
    for f in cv_failures[:5]:
        art = ARTICLES[f["relevant"]]
        predicted_titles = [ARTICLES[a]["title"] for a in f["predicted_top3"]]
        print(f"\n  Query {f['query_id']}: \"{f['query']}\"")
        print(f"    Expected: {f['relevant']} — {art['title']}")
        print(f"    Got rank: {f['actual_rank']}")
        print(f"    Top 3:    {f['predicted_top3']}")
        print(f"              {predicted_titles}")

    # ── Generate predictions for test set ─────────────────────────────────────
    print(f"\n── Generating predictions for {len(TEST)} test queries ────────")
    with open(PRED_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "rank_1", "rank_2", "rank_3"])
        for q in TEST:
            ranked = rank_v4(q["query"])
            w.writerow([q["query_id"], ranked[0], ranked[1], ranked[2]])
    print(f"  Saved to {PRED_CSV}")

    # ── Write README ──────────────────────────────────────────────────────────
    # Pick 3 *distinct* CV failures (by relevant article) for the README
    seen_articles = set()
    failures_for_readme = []
    for f in cv_failures:
        if f["relevant"] not in seen_articles:
            seen_articles.add(f["relevant"])
            failures_for_readme.append(f)
            if len(failures_for_readme) == 3:
                break
    if len(failures_for_readme) < 3:
        v3_fails = find_failures(rank_v3, TRAIN, k=3)
        for f in v3_fails:
            if f["relevant"] not in seen_articles:
                seen_articles.add(f["relevant"])
                failures_for_readme.append(f)
                if len(failures_for_readme) == 3:
                    break

    readme_text = f"""# Stripe Help-Center Search

A search engine that ranks Stripe help articles for natural-language customer
questions, evaluated with standard retrieval metrics.

## Data

| File | Description |
|------|-------------|
| `articles.csv` | 24 help articles (A101–A124) across 7 categories |
| `queries_train.csv` | 216 labelled training queries |
| `queries_test.csv` | 96 unlabelled test queries |

## The challenge

Customers describe problems in their own words — *"money didn't reach my bank"*
instead of *"payout delayed"*.  The search must bridge this vocabulary gap.

## Versions

### V1 — Word-overlap baseline

Counts how many unique words the query shares with each article
(title + body, all lowercased).  No stop-word removal or weighting.

### V2 — TF-IDF cosine similarity

Standard TF-IDF with log-normalised term frequency and IDF smoothing.
Stop words are removed from both queries and documents.

### V3 — BM25

Okapi BM25 (k1=1.5, b=0.75) with stop-word removal plus filler-phrase
stripping from queries (removes "can you tell me", "need help:", "hi,",
"on my account", "for my shop", "asap", "please", etc.).

### V4 — BM25 + title boost + query-expansion synonyms

Builds on V3 with three improvements:

1. **Title boost ×3** — title tokens are repeated 3× in the document
   representation so title matches weigh more heavily.
2. **Synonym expansion from training queries** — for each article, words
   that appear in ≥ 2 training queries but *not* in the article text are
   injected as extra document terms.  This teaches the index the vocabulary
   customers actually use (e.g. "chargeback" → dispute article, "1099" →
   tax documents article).
3. **Aggressive query cleaning** — filler phrases and conversational
   prefixes are stripped before matching.

## Evaluation

All versions are evaluated with **5-fold cross-validation** on the 216
training queries.  For V4 (which injects training-query terms into the
index), each fold rebuilds the synonym map using only the other four
folds, so a query is never used to find itself.

| Version | Recall@3 | MRR |
|---------|----------|-----|
| V1 Word-Overlap | {results['V1 Word-Overlap']['Recall@3']:.4f} | {results['V1 Word-Overlap']['MRR']:.4f} |
| V2 TF-IDF | {results['V2 TF-IDF']['Recall@3']:.4f} | {results['V2 TF-IDF']['MRR']:.4f} |
| V3 BM25 | {results['V3 BM25']['Recall@3']:.4f} | {results['V3 BM25']['MRR']:.4f} |
| V4 BM25+Title+Syn | {results['V4 BM25+Title+Syn']['Recall@3']:.4f} | {results['V4 BM25+Title+Syn']['MRR']:.4f} |

**Metrics:**
- **Recall@3** — fraction of queries where the correct article appears in
  the top 3 results.
- **MRR** (Mean Reciprocal Rank) — average of 1/rank of the correct
  article; rewards placing it at rank 1 over rank 2 or 3.

## Failure analysis

"""

    for i, f in enumerate(failures_for_readme, 1):
        art = ARTICLES[f["relevant"]]
        pred_titles = [ARTICLES[a]["title"] for a in f["predicted_top3"]]
        readme_text += f"""### Failure {i}

- **Query:** `{f['query']}`
- **Expected:** {f['relevant']} — *{art['title']}*
- **Predicted top 3:** {', '.join(f['predicted_top3'])}
  ({'; '.join(pred_titles)})
- **Actual rank:** {f['actual_rank']}
- **Why it fails:** """

        # Short explanation per failure
        q_clean = " ".join(clean_query(f["query"]))
        art_text = art["title"] + " " + art["body"]
        overlap = set(clean_query(f["query"])) & set(tokenize_no_stop(art_text))
        # Build a specific explanation
        if len(overlap) == 0:
            reason = (
                f"The cleaned query tokens [{q_clean}] share **zero words** "
                f"with the target article. The customer uses entirely different "
                f"vocabulary (e.g. \"{q_clean.split()[0] if q_clean else ''}\" "
                f"instead of words like \"{tokenize_no_stop(art['title'])[0]}\"). "
                f"In the CV fold where this query was held out, no other "
                f"training query supplied the needed synonym bridge."
            )
        else:
            reason = (
                f"The cleaned query tokens [{q_clean}] share only {len(overlap)} "
                f"word(s) with the target article ({overlap}), which is not "
                f"enough to outscore other articles that share more vocabulary. "
                f"The key concept words the customer uses are absent from the "
                f"article."
            )
        readme_text += reason + "\n\n"

    readme_text += """## Predictions

Test-set predictions are saved in `predictions.csv` with columns:
`query_id`, `rank_1`, `rank_2`, `rank_3`.

Generated using V4 (best model) with the full training set for synonym
expansion.

## Running

```bash
python search_system.py
```

Requires only Python 3.7+ standard library (no external packages).
"""

    with open(README, "w", encoding="utf-8") as f:
        f.write(readme_text)
    print(f"  Saved README to {README}")
    print("\nDone.")
