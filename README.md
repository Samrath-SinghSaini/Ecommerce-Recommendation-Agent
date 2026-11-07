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

## Project structure

```
config.py              all settings: seed (42), paths, filter rules, sample size
build_dataset.py       the script to run; calls the data pipeline in order
pipeline/
  data_source.py       streams a remote JSONL file one line at a time
  products.py          filter -> usable listings -> sample -> synthetic delivery
  reviews.py           collects + cleans reviews of the sampled products
data/interim/          cached "charger" listings 
data/processed/        products.csv, reviews.csv 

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

## Outputs

**products.csv** — one row per product: `parent_asin, title, store, price,
average_rating, rating_count, features, description, delivery_days_synthetic`

**reviews.csv** — one row per review: `review_id, parent_asin, rating, text,
helpful_vote, verified_purchase` (no reviewer ids are kept).

> ⚠️ `delivery_days_synthetic` is **randomly generated** (1–7 days, seed 42).
> The dataset has no delivery data; this column only demonstrates the filter.
