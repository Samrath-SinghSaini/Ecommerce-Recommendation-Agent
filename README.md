# AII501 – Product Recommendation Agent (USB-C wall chargers)

Team : Krish Nileshbhai Falakiya, Samrath Singh Saini, Yekta Rahbari.
Jira: KAN-4.

## Dataset

Amazon Reviews 2023, McAuley Lab (UCSD), Electronics category:
https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023
Cite in the report:

> Hou, Y., Li, J., He, Z., Yan, A., Chen, X., & McAuley, J. (2024).
> *Bridging Language and Items for Retrieval and Recommendation.* arXiv:2403.03952.

The raw files are huge (products ≈ 5 GB, reviews ≈ 23 GB), so the pipeline
**streams** them from Hugging Face line by line and keeps only what it needs.
Nothing large is saved to disk.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

## Build the data (Phase 1, steps 2–7)

```bash
python build_dataset.py products   # steps 2,3,4,5,7  (~5 GB stream, then fast)
python build_dataset.py reviews    # step 6           (~23 GB stream, slow)
# or both:  python build_dataset.py
```

After the first run, `data/interim/charger_candidates.jsonl` is cached, so
re-running `products` (for example after changing a filter rule in
`config.py`) takes seconds.

## Build the features (Phase 2, steps 8–15)

```bash
python build_features.py           # about 10 seconds, needs products.csv and reviews.csv
python -m pytest                   # runs the tests in tests/
```

The first run downloads NLTK's small sentence-splitter model.

## Run the agent (Phase 3, steps 16–24)

```bash
streamlit run app.py               # opens the demo in the browser
```

## Evaluate (Phase 4, steps 25–26)

```bash
python run_evaluation.py           # 6 personas, agent vs rating sort; writes reports/persona_*
```

In the app, the sidebar's persona picker fills in every input for one of
the 6 personas, which is handy for the live demo.

## Project structure

```
config.py              all settings: seed (42), paths, filter rules, sample size
build_dataset.py       the script to run; calls the data pipeline in order
pipeline/
  data_source.py       streams a remote JSONL file one line at a time
  products.py          filter -> usable listings -> sample -> synthetic delivery
  reviews.py           collects + cleans reviews of the sampled products
  attributes.py        Phase 2: wattage, GaN, cable from the listing text
  sentences.py         Phase 2: sentence splitting and aspect tagging
  sentiment.py         Phase 2: VADER scores and the star-rating check
  features.py          Phase 2: aspect scores, Bayesian rating, product text
build_features.py      the script to run for Phase 2
agent/
  shopper.py           ShopperRequest: budget, watts, delivery, priorities, need text
  hard_filter.py       budget / delivery / wattage filters with removal counts
  need_match.py        TF-IDF cosine similarity between need text and products
  scoring.py           the utility score (the agent)
  ranking.py           top picks and the star-rating baseline
  explanations.py      template explanations with an evidence sentence
  recommender.py       runs the steps above for one request
app.py                 Streamlit demo
evaluation/
  personas.py          the 6 evaluation personas
  comparison.py        agent vs rating-sort measurements
run_evaluation.py      the script to run for Phase 4
tests/                 pytest tests
data/interim/          cached "charger" listings (not committed)
data/processed/        products.csv, reviews.csv, review_sentences.csv, features.csv
reports/               coverage, aspect counts, VADER check, spot-check sheet

```

## Current numbers (seed 42)

| Stage | Count |
|---|---|
| Electronics products streamed | 1,610,012 |
| Titles containing "charger" | 78,522 |
| Wall USB-C chargers after the rule filter | 3,472 |
| With a price and ≥ 20 ratings | 1,258 |
| Sampled products | 400 |
| Review lines streamed | 43,886,944 |
| Reviews kept (after removing 43 empty, 413 duplicates) | 20,220 |

The filter rules were tuned over 3 rounds of eyeballing (see `config.py`).
Some non-chargers still slip through: before the final round, 9 of 50
sampled kept titles were wrong. The rate after the final round has not been
measured yet; the Step 9 hand-check will do that properly.

## Phase 2 results

| Measure | Result |
|---|---|
| Wattage found | 371 of 400 (93%): 327 from the title, 44 from the features |
| GaN mentioned | 24 of 400 (6%) |
| Review sentences | 51,608, of which 17,198 mention an aspect |
| Sentences per aspect | compatibility 6,630 · speed 5,495 · durability 4,101 · size 2,329 · heat/safety 1,142 |
| VADER vs star ratings (weak labels) | accuracy 0.649, macro-F1 0.693 (all); 0.817 / 0.783 on sentences VADER does not call neutral |
| Effect of charger words in VADER | accuracy 0.543 → 0.649, macro-F1 0.617 → 0.693; heat sentences 0.47 → 0.63 |
| Bayesian rating range | 3.74 to 4.69 (overall average 4.43, prior strength 50) |

## Outputs

**products.csv** — one row per product: `parent_asin, title, store, price,
average_rating, rating_count, features, description, delivery_days_synthetic`

**reviews.csv** — one row per review: `review_id, parent_asin, rating, text,
helpful_vote, verified_purchase` (no reviewer ids are kept).

**review_sentences.csv**: one row per aspect-tagged sentence: `sentence_id,
review_id, parent_asin, rating, verified_purchase, helpful_vote, sentence,
aspects, vader_compound, sentiment`.

**features.csv**: products.csv plus `wattage, wattage_source, is_gan`, for
each aspect `<aspect>_positive / _negative / _neutral /
_mentions / _score`, `bayesian_rating, review_count, verified_review_count,
product_document`. Empty means "not found", never "no".

> ⚠️ `delivery_days_synthetic` is **randomly generated** (1–7 days, seed 42).
> The dataset has no delivery data; this column only demonstrates the filter.
