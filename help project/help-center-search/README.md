# Stripe Help-Center Search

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
| V1 Word-Overlap | 0.5648 | 0.4956 |
| V2 TF-IDF | 0.7500 | 0.7165 |
| V3 BM25 | 0.7500 | 0.7102 |
| V4 BM25+Title+Syn | 0.9028 | 0.8746 |

**Metrics:**
- **Recall@3** — fraction of queries where the correct article appears in
  the top 3 results.
- **MRR** (Mean Reciprocal Rank) — average of 1/rank of the correct
  article; rewards placing it at rank 1 over rank 2 or 3.

## Failure analysis

### Failure 1

- **Query:** `pamyent failed at checkout for my shop`
- **Expected:** A108 — *Why was a payment declined?*
- **Predicted top 3:** A122, A113, A101
  (Retrying failed subscription payments; Why did a refund fail?; When will I receive my payout?)
- **Actual rank:** 10
- **Why it fails:** The cleaned query tokens [pamyent failed checkout] share **zero words** with the target article. The customer uses entirely different vocabulary (e.g. "pamyent" instead of words like "payment"). In the CV fold where this query was held out, no other training query supplied the needed synonym bridge.

### Failure 2

- **Query:** `get money faster same day asap`
- **Expected:** A104 — *Instant payouts to a debit card*
- **Predicted top 3:** A115, A124, A101
  (Downloading invoices and tax documents; Setting up webhooks; When will I receive my payout?)
- **Actual rank:** 11
- **Why it fails:** The cleaned query tokens [get money faster day] share **zero words** with the target article. The customer uses entirely different vocabulary (e.g. "get" instead of words like "instant"). In the CV fold where this query was held out, no other training query supplied the needed synonym bridge.

### Failure 3

- **Query:** `can you tell me charge customers in eruos please`
- **Expected:** A109 — *Accepting payments in another currency*
- **Predicted top 3:** A108, A122, A112
  (Why was a payment declined?; Retrying failed subscription payments; Refunding a customer)
- **Actual rank:** 12
- **Why it fails:** The cleaned query tokens [charge customers eruos] share **zero words** with the target article. The customer uses entirely different vocabulary (e.g. "charge" instead of words like "accepting"). In the CV fold where this query was held out, no other training query supplied the needed synonym bridge.

## Predictions

Test-set predictions are saved in `predictions.csv` with columns:
`query_id`, `rank_1`, `rank_2`, `rank_3`.

Generated using V4 (best model) with the full training set for synonym
expansion.

## Running

```bash
python search_system.py
```

Requires only Python 3.7+ standard library (no external packages).
