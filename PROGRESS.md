# Progress Report – Product Recommendation Agent

**Last updated:** 2026-12-05
**Scope so far:** Phase 1 (Data), Steps 1–7, and Phase 2 (Features), Steps 8–15. Step numbers follow the revised Jira ticket KAN-4 (after the milestone scope cut).
**Dataset:** [Amazon Reviews 2023 (McAuley Lab), Electronics](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023)

**Legend:** ✅ Done · 🟡 Partial · ⬜ To do

## Summary

| Step | Task | Status |
|---|---|---|
| 1 | Repo and global seed | ✅ Done |
| 2 | Download Electronics metadata | ✅ Done |
| 3 | Filter to wall USB-C chargers | ✅ Done |
| 4 | Keep usable listings | ✅ Done |
| 5 | Sample products | ✅ Done |
| 6 | Join reviews | ✅ Done |
| 7 | Synthetic delivery time | ✅ Done |
| 8 | Regex attributes | ✅ Done |
| 9 | Filter spot check (optional) | 🟡 Sheet ready, needs a person |
| 10 | Sentences and aspects | ✅ Done |
| 11 | VADER sentiment | ✅ Done |
| 12 | Weak-label check | ✅ Done |
| 13 | Aspect scores | ✅ Done |
| 14 | Bayesian rating | ✅ Done |
| 15 | Product documents | ✅ Done |

---

## Phase 1: Data

### Step 1. Repo — ✅ Done

**Required:** Create the GitHub repo. Agree one global random seed and use it in every script.

**Done:**
- GitHub repo created and Phase 1 pushed to the `dev` branch (no `main` branch on GitHub yet).
- `SEED = 42` in `config.py`, used for sampling (Step 5) and the synthetic delivery days (Step 7).
- `.gitignore` (excludes `.venv` and data files), `requirements.txt` (pandas, requests, numpy), `README.md`.

**Still to do:** merge `dev` into `main` before submission.

### Step 2. Download — ✅ Done

**Required:** Download the Electronics metadata.

**Done:**
- The 5.25 GB `meta_Electronics.jsonl` file is streamed from Hugging Face line by line (`pipeline/data_source.py`), because the review file (22.6 GB) does not fit on the available disk.
- 1,610,012 products read; 78,522 listings with "charger" in the title cached to `data/interim/charger_candidates.jsonl`, so the filter can be re-tuned without downloading again.

> **Note:** Raw JSONL files are read directly instead of through `load_dataset()`.

### Step 3. Filter to wall USB-C chargers — ✅ Done

**Required:** Keep titles with "charger" + "USB-C"/"PD"/"GaN". Exclude cables, power banks, car and wireless chargers. Eyeball ~50 kept and ~50 dropped titles and tune. Do not drop "cable" outright.

**Done:**
- Rules live in `config.py`; `classify_title()` in `pipeline/products.py` returns keep/drop plus a reason.
- Exclusions: car, wireless, power bank, solar, hubs/docks, audio adapters, female adapters, power strips/surge protectors, camera battery chargers, cases, etc.
- Cable rule: a title mentioning a cable is only dropped when it has no wall-charger word (wall, block, plug, power adapter…), so "charger with cable" listings are kept.
- 3 rounds of eyeballing 50 kept + 50 dropped titles.
- 2026-12-05 code tidy-up: clearer names and comments; the Step 2 cache is now written to a `.partial` file and renamed only when the download completes, so a broken download is never mistaken for a full cache. Rebuilding `products.csv` from the cache gives a byte-identical file.
- **Result:** 3,472 wall USB-C chargers kept.

**Known issues:**
- Dropped samples were always correct; kept samples still contain some non-chargers. Before the final round, 9 of 50 kept titles were wrong; the rate after the final round is not measured yet (to be measured in the Step 9 hand-check).
- Category boundaries (confirmed fine by the instructor): power strips and multi-outlet wall taps with USB-C are **excluded**; laptop USB-C power adapters and travel plug adapters with USB-C are **kept**.

### Step 4. Keep usable listings — ✅ Done

**Required:** Keep listings with a price and at least 20 reviews.

**Done:**
- `parse_price()` handles numbers, `None` and text prices.
- At least 20 ratings, using the dataset's `rating_number` field.
- **Result:** 1,258 usable listings.

> **Note:** The dataset has no separate "number of written reviews" field, so `rating_number` (number of star ratings) is used.

### Step 5. Sample — ✅ Done

**Required:** Sample 300–500 products with the fixed seed.

**Done:** 400 products sampled with seed 42 → `data/processed/products.csv`

| Field | Min | Median / Mean | Max |
|---|---|---|---|
| Price | $5.00 | $16.99 (median) | $329.00 |
| Average rating | 2.8 | 4.35 (mean) | 5.0 |
| Rating count | 20 | 92 (median) | 15,704 |

### Step 6. Join reviews — ✅ Done

**Required:** Stream the review file once, keep only reviews of sampled products (match on `parent_asin`). Drop empty and duplicate reviews.

**Done:**
- Streamed all 43,886,944 review lines once (22.6 GB).
- 20,676 matching reviews found; 43 empty and 413 duplicate reviews removed → **20,220 reviews** in `data/processed/reviews.csv`.
- Fields kept: `review_id`, `parent_asin`, `rating`, `text`, `helpful_vote`, `verified_purchase`.
- Reviewer IDs are **not** kept (privacy).
- Every one of the 400 products has at least 1 review; 91% of reviews are verified purchases.

**Known issues:**
- Reviews per product are uneven: min 1, median 17, max 2,137 (many star ratings have no written review). Step 13's smoothing is meant to handle this. 134 of the 400 products have fewer than 10 written reviews.
- Star ratings are skewed toward 5 stars, with few 2–4 star reviews. This matters for the Step 12 weak-label check (VADER vs stars).

| Stars | Reviews |
|---|---|
| 1 | 4,045 |
| 2 | 871 |
| 3 | 742 |
| 4 | 1,317 |
| 5 | 13,245 |

### Step 7. Synthetic delivery time — ✅ Done

**Required:** Add a random 1–7 day field with the fixed seed, labelled synthetic everywhere.

**Done:**
- Column `delivery_days_synthetic` (1–7, seed 42) in `products.csv`; the name itself marks it as synthetic, and the README says so.

**Still to do later:** label it as synthetic in the Streamlit app (Step 23) and in the report.

---

## Phase 1 outputs

| Output | Status |
|---|---|
| `data/processed/products.csv` (400 rows) | ✅ Done |
| `data/processed/reviews.csv` (20,220 rows) | ✅ Done |

---

## Phase 2: Feature extraction and review mining

Run with `python build_features.py` (about 10 seconds). Code: `pipeline/attributes.py`, `sentences.py`, `sentiment.py`, `features.py`. Tests: `python -m pytest` (12 pass).

### Step 8. Regex attributes — ✅ Done
- Wattage: the highest wattage in the title, otherwise in the features. Wattages that describe an included cable ("with 100W cable") are skipped, and volts × amps ("20V 3.25A") is used when no W figure is given. Values outside 5–300 W are ignored.
- GaN and cable included are stored as True or empty (unknown), because a listing that does not mention GaN might still be GaN.
- **Coverage:** wattage 371/400 (93%), GaN 24/400 (6%), cable included 83/400 (21%). File: `reports/attribute_coverage.csv`.
- **Known issue:** two of the highest wattages come from filter mistakes (a 240W cable and a 250W travel plug adapter), not from extraction errors.

### Step 9. Filter spot check — 🟡 Sheet ready
- `reports/filter_spot_check.csv` lists 20 sampled titles (seed 42) with an empty `is_wall_charger` column. A team member marks yes/no; the share of "no" goes in the report. If skipped, quote the earlier 9 of 50.

### Step 10. Sentences and aspects — ✅ Done
- NLTK splits 20,220 reviews into 51,608 sentences; 17,242 mention at least one aspect (keyword lists in `config.ASPECT_KEYWORDS`).
- Sentences per aspect: compatibility 6,630, speed 5,495, durability/build 4,101, size 2,329, heat/safety 1,203. File: `reports/aspect_summary.csv`.

### Step 11. VADER sentiment — ✅ Done
- Labels with ±0.05: 9,024 positive, 4,654 negative, 3,564 neutral.
- 27 charger words added to the lexicon (`config.VADER_LEXICON_ADDITIONS`): VADER did not know "hot", "slow", "overheats", "flimsy" and others, and scored "warm" as positive.
- Curly apostrophes are straightened before scoring, so VADER recognises negations such as "doesn’t overheat".

### Step 12. Weak-label check — ✅ Done
| | Accuracy | Macro-F1 |
|---|---|---|
| All 16,440 checked sentences (neutral counts as a miss) | 0.649 | 0.694 |
| 13,058 sentences VADER does not call neutral | 0.817 | 0.783 |
| Plain VADER, no charger words (all sentences) | 0.543 | 0.616 |

On heat sentences alone the charger words raise accuracy from 0.49 to 0.63. Files: `reports/sentiment_weak_label_check.txt` and `reports/sentiment_disagreements_sample.csv` (30 examples for the error discussion).

### Step 13. Aspect scores — ✅ Done
- Verified-purchase sentences only. Score = (positive + 5 × average share) / (positive + negative + 5); raw positive, negative, neutral and mention counts are kept for the explanations.
- Average positive share: speed 0.84, size 0.79, compatibility 0.68, heat/safety 0.42, durability 0.32. Heat and durability are low because people mostly mention them when something goes wrong. Scores are therefore only meaningful relative to other products, which is how the agent uses them.

### Step 14. Bayesian rating — ✅ Done
- Prior of 50 ratings at the overall average (4.43). Range 3.74 to 4.69.

### Step 15. Product documents — ✅ Done
- Title, feature bullets and description joined per product (median 245 words), stored in `features.csv` as `product_document`.

### Phase 2 outputs
| Output | Status |
|---|---|
| `data/processed/review_sentences.csv` (17,242 rows) | ✅ Done |
| `data/processed/features.csv` (400 rows, 42 columns) | ✅ Done |

---

## Code structure (organised by program flow)

```
config.py                all settings (seed, URLs, filter rules, sizes)
build_dataset.py         entry point; runs the pipeline in order
pipeline/data_source.py  stream_lines(): reads remote JSONL line by line
pipeline/products.py     Steps 2, 3, 4, 5, 7
pipeline/reviews.py      Step 6
build_features.py        Phase 2 entry point
pipeline/attributes.py   Steps 8, 9
pipeline/sentences.py    Step 10
pipeline/sentiment.py    Steps 11, 12
pipeline/features.py     Steps 13, 14, 15
tests/test_phase2.py     pytest tests for Phase 2
```

**Run:**
```bash
python build_dataset.py products   # Steps 2-5, 7
python build_dataset.py reviews    # Step 6, slow: ~23 GB stream
```

---

## Remaining work (revised scope, KAN-4)

The instructor cut the scope at the milestone: pretrained VADER instead of a trained model, TF-IDF only, no 200-sentence hand-labelling, a per-persona comparison instead of NDCG and blind ratings, and no brand diversification.

| Phase | Step | Task | Status |
|---|---|---|---|
| 2 | 8 | Regex attributes (wattage, GaN; cable optional) with coverage | ✅ |
| 2 | 9 | Optional 20-title filter spot check | 🟡 sheet ready |
| 2 | 10 | NLTK sentence splitting, keyword aspect tagging (lists in `config.py`) | ✅ |
| 2 | 11 | VADER on tagged sentences (±0.05), charger words added to the lexicon | ✅ |
| 2 | 12 | Weak-label check vs star ratings: accuracy, macro-F1 | ✅ |
| 2 | 13 | Smoothed per-aspect positive share (verified reviews), keep raw counts | ✅ |
| 2 | 14 | Bayesian-smoothed rating | ✅ |
| 2 | 15 | One text document per product, then save `features.csv` | ✅ |
| 3 | 16 | Shopper input (budget, min watts, max delivery days, aspect weights, free text) | ⬜ |
| 3 | 17 | Hard filter with per-filter removal counts and the "fewer than 5 left" case | ⬜ |
| 3 | 18 | Utility scoring (0–1 components, weights sum to 1) | ⬜ |
| 3 | 19 | TF-IDF need match | ⬜ |
| 3 | 20 | Top 5–10, ties broken by rating then id | ⬜ |
| 3 | 21 | Rating-sort baseline with the same filters | ⬜ |
| 3 | 22 | Template explanations with evidence sentence | ⬜ |
| 3 | 23 | Streamlit app (synthetic-delivery and not-a-safety-certification notes) | ⬜ |
| 3 | 24 | Basic tests: filter rules, price parsing, scoring | ⬜ |
| 4 | 25 | 4–6 personas | ⬜ |
| 4 | 26 | Agent top 5 vs rating-sort top 5 comparison table | ⬜ |
| 5 | 27 | Final report (~10 pages, PDF, 1.5 spacing; page 1 = revised proposal in past tense) | ⬜ |
| 5 | 28 | Presentation (≤15 min, live demo, all members speak) | ⬜ |

## Immediate action items for the team

- [ ] Final report deadline is **Dec 5** in the guidelines: confirm with the instructor whether an extension applies
- [ ] Fill in `reports/filter_spot_check.csv` (Step 9, 5 minutes)
- [ ] Build Phase 3 (Steps 16–24): agent, baseline, explanations, Streamlit app
- [ ] Merge `dev` into `main` on GitHub
- [ ] Update KAN-4: it lists Step 1 as done (now true) but its status is still "To Do"
