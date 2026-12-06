# Progress Report – Product Recommendation Agent

**Last updated:** 2026-12-05
**Scope so far:** Phase 1 (Data), Steps 1–7; Phase 2 (Features), Steps 8–15; Phase 3 (Agent and demo), Steps 16–24; Phase 4 (Evaluation), Steps 25–26. Step numbers follow the team's project plan, as revised after the instructor's milestone feedback (see "Remaining work" for what was cut).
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
| 16–24 | Agent, baseline, explanations, Streamlit app, tests | ✅ Done |
| 25–26 | Personas and agent vs rating-sort comparison | ✅ Done |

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
- GaN is stored as True or empty (unknown), because a listing that does not mention GaN might still be GaN. It is shown as a "GaN" tag on the app's result cards.
- The optional "cable included" attribute was removed in the 2026-12-05 clean-up: nothing used it.
- **Coverage:** wattage 371/400 (93%), GaN 24/400 (6%). File: `reports/attribute_coverage.csv`.
- **Known issue:** two of the highest wattages come from filter mistakes (a 240W cable and a 250W travel plug adapter), not from extraction errors.

### Step 9. Filter spot check — 🟡 Sheet ready
- `reports/filter_spot_check.csv` lists 20 sampled titles (seed 42) with an empty `is_wall_charger` column. A team member marks yes/no; the share of "no" goes in the report. If skipped, quote the earlier 9 of 50.

### Step 10. Sentences and aspects — ✅ Done
- NLTK splits 20,220 reviews into 51,608 sentences; 17,198 mention at least one aspect (keyword lists in `config.ASPECT_KEYWORDS`).
- "cool" counts as a heat word only in "stays cool", "runs cool" and similar, because "looks cool" was being tagged as heat.
- Sentences per aspect: compatibility 6,630, speed 5,495, durability/build 4,101, size 2,329, heat/safety 1,142. File: `reports/aspect_summary.csv`.

### Step 11. VADER sentiment — ✅ Done
- Labels with ±0.05: 9,226 positive, 4,347 negative, 3,625 neutral.
- 28 lexicon changes (`config.VADER_LEXICON_ADDITIONS`): 26 charger words added or re-scored (VADER did not know "hot", "slow", "overheats", "flimsy" and others, and scored "warm" as positive), and "charges" / "charged" set to neutral, because VADER scores them as negative (criminal charges) and about 22% of tagged sentences contain a "charge" word.
- Curly apostrophes are straightened before scoring, so VADER recognises negations such as "doesn’t overheat".

### Step 12. Weak-label check — ✅ Done
| | Accuracy | Macro-F1 |
|---|---|---|
| All checked sentences (neutral counts as a miss) | 0.661 | 0.707 |
| Sentences VADER does not call neutral | 0.836 | 0.801 |
| Plain VADER, no lexicon changes (all sentences) | 0.543 | 0.617 |

On heat sentences alone the lexicon changes raise accuracy from 0.47 to 0.64. Files: `reports/sentiment_weak_label_check.txt` and `reports/sentiment_disagreements_sample.csv` (30 examples for the error discussion).

### Step 13. Aspect scores — ✅ Done
- Verified-purchase sentences only. Score = (positive + 5 × average share) / (positive + negative + 5); raw positive, negative, neutral and mention counts are kept for the explanations.
- Average positive share: speed 0.87, size 0.79, compatibility 0.71, heat/safety 0.39, durability 0.32. Heat and durability are low because people mostly mention them when something goes wrong. Scores are therefore only meaningful relative to other products, which is how the agent uses them.

### Step 14. Bayesian rating — ✅ Done
- Prior of 50 ratings at the overall average (4.43). Range 3.74 to 4.69.

### Step 15. Product documents — ✅ Done
- Title, feature bullets and description joined per product (median 245 words), stored in `features.csv` as `product_document`.

### Phase 2 outputs
| Output | Status |
|---|---|
| `data/processed/review_sentences.csv` (17,198 rows) | ✅ Done |
| `data/processed/features.csv` (400 rows, 42 columns) | ✅ Done |

---

## Phase 3: Agent and demo

Run with `streamlit run app.py`. Code: the `agent/` package and `app.py`. Tests: `tests/test_phase3.py`.

### Step 16. Shopper input — ✅ Done
- `ShopperRequest`: budget, minimum wattage (optional), maximum delivery days (optional), free-text need, top N (5–10), and a 0–5 priority for each of the 9 score components. Priorities are divided by their total so the weights sum to 1. Need match is switched off when no text is given, and wattage fit when a minimum wattage is set (the filter already guarantees it, so it would score every product 1.0).

### Step 17. Hard filter — ✅ Done
- Budget, then delivery days (synthetic), then minimum wattage; removal counts per filter are shown in the app. Unknown wattage is removed only when a minimum is set.
- Fewer than 5 survivors: the app names the filter that removed the most products and suggests relaxing it.

### Step 18. Utility scoring — ✅ Done
- Components on 0–1: rating and each aspect as **percentiles** across all 400 products; price value = 1 − price/budget; wattage fit = min(1, watts/reference) (reference = shopper minimum, else 30 W; unknown = 0.5); need match = TF-IDF similarity divided by the best candidate's.
- Why percentiles: raw aspect scores are bunched (heat ≈ 0.40 ± 0.07) while price value spans 0–1, so raw values would let price decide almost every ranking.

### Step 19. Need match — ✅ Done
- TF-IDF (English stop words, words and two-word phrases, in at least 2 documents, sublinear term frequency) fitted once on the 400 product documents; cosine similarity per request. The shared terms are quoted in the explanations.

### Steps 20–21. Top picks and baseline — ✅ Done
- Agent: utility, ties broken by Bayesian rating then id. Baseline: average stars, then rating count, then id, on the same filtered products.
- Early observation: with a $30 budget and default priorities, the two top-5 lists share no product; the baseline's picks have few ratings (4.9★ from 37 ratings tops several lists).

### Step 22. Explanations — ✅ Done
- Up to 3 reasons from the largest score contributions, each quoting feature-table values. Aspect reasons need at least 5 opinions and show the typical share ("92% of 13 compatibility opinions are positive (typical charger: 71%)"), because heat and durability are mostly mentioned when something goes wrong.
- Cautions: an aspect the shopper cares about whose negative share is at least 10 points above typical (max 2 per pick), and products with fewer than 10 written reviews.
- Evidence: the most helpful verified sentence about the pick's strongest aspect that is positive by VADER **and** from a 4–5 star review.
- **Known issue:** a few evidence sentences are still mixed ("I love the look... BUT it was super hot!"), because VADER scores the whole sentence. Mention as a VADER limitation.

### Step 23. Streamlit app — ✅ Done
- Sidebar inputs, filter summary, agent cards with reasons, cautions and evidence quote, rating-sort list side by side with an "also in the agent's list" marker, comparison metrics (mean price, median ratings, mean Bayesian rating, overlap), and notes: delivery days are synthetic, data is a 2023 snapshot, not a safety certification.
- Checked with Streamlit's test runner (`AppTest`): renders without errors, reacts to the inputs, and shows the warning when no product passes.

### Step 24. Tests — ✅ Done
- `tests/test_phase3.py`: title filter rules, price parsing, weights, every hard filter, component ranges, utility = sum of contributions, priorities changing the winner, tie-breaking, baseline order, and explanation numbers.

---

## Phase 4: Evaluation

Run with `python run_evaluation.py`. Code: the `evaluation/` package. Tests: `tests/test_phase4.py`. All 44 tests pass (`python -m pytest`).

### Step 25. Personas — ✅ Done
Six personas in `evaluation/personas.py`, also selectable in the app's sidebar for the demo:

| Persona | Budget | Min watts | Delivery | Priority aspects | Need text |
|---|---|---|---|---|---|
| Laptop traveller | $50 | 65 W | any | size, compatibility | one compact charger for my MacBook and my phone when I travel |
| Safety-first parent | $30 | none | any | heat/safety, durability | safe charger for my kid's iPad that does not get hot |
| Student on $15 | $15 | 20 W | any | durability (price priority 5) | cheap fast charger for my iPhone |
| Fast-charging Android user | $35 | 25 W | any | speed, compatibility | super fast charging for my Samsung Galaxy phone |
| Office laptop replacement | $60 | 45 W | any | durability, heat/safety (rating 4) | reliable replacement charger for my Dell laptop at work |
| Needs it in 2 days | $25 | none | ≤ 2 days (synthetic) | compatibility | charger that works with my Samsung Galaxy tablet |

### Step 26. Comparison — ✅ Done
Same hard filters for both methods; top 5 each. Priority score = mean smoothed aspect score on the persona's priority aspects (0–1).

| Persona | Priority score (agent / sort) | Raw positive share (agent / sort) | Opinions per pick (agent / sort) | Mean price (agent / sort) | Median ratings (agent / sort) | Overlap |
|---|---|---|---|---|---|---|
| Laptop traveller | **0.834** / 0.744 | 84% / 50% | 78.6 / 0.4 | $27.93 / $25.32 | 903 / 27 | 0 |
| Safety-first parent | **0.505** / 0.401 | 67% / 100% | 9.8 / 1.2 | $20.64 / $16.58 | 403 / 68 | 1 |
| Student on $15 | **0.451** / 0.388 | 71% / 100% | 2.8 / 1.0 | $8.24 / $12.48 | 75 / 56 | 1 |
| Fast-charging Android user | **0.878** / 0.802 | 97% / 90% | 12.0 / 4.2 | $14.36 / $21.68 | 113 / 37 | 1 |
| Office laptop replacement | **0.478** / 0.402 | 63% / 100% | 30.0 / 1.2 | $26.58 / $23.04 | 440 / 28 | 0 |
| Needs it in 2 days | **0.791** / 0.714 | 90% / 79% | 4.0 / 2.8 | $11.35 / $17.08 | 78 / 25 | 1 |

**Result:** the agent has the higher priority score for 6 of 6 personas, and every pick of both methods respects the hard filters. **This is expected by design**, because the agent ranks with the same aspect scores, so it must not be presented as proof on its own: the raw positive share and the opinions per pick are the fairer view (see below). Full lists: `reports/persona_comparison.md`, `reports/persona_top5_lists.csv`.

**Discussion points for the report:**
- **Evidence, not just averages.** For the parent, student and office personas, the rating-sort list has a *higher raw* positive share (100%), but on about 1 opinion per product; the agent's picks have 3 to 30. The smoothed score discounts that thin evidence, which is the reason it exists. The rating-sort lists are led by products with few ratings (median 25 to 68 ratings vs 75 to 903 for the agent).
- **Student: thin evidence (0.451 vs 0.388).** Price has priority 5, so the agent mostly picks the cheapest chargers (mean $8.24 vs $12.48), which have very few durability opinions (2.8 per pick).
- **The agent trades some overall rating for fit.** The baseline's mean Bayesian rating is slightly higher for 5 of 6 personas (e.g. parent 4.65 vs 4.59). That is the intended trade-off, but it should be stated.
- **The measure partly favours the agent,** because the agent optimises the same aspect scores. The project plan already lists this as a consideration; say it explicitly and present the comparison as indicative.
- **Filter errors show up in both lists** (a cable in the student agent list; a 240 W cable and a travel plug adapter in the student baseline). This links to the Step 9 spot check.
- The two lists rarely overlap (4 shared products in 30), so the agent changes what the shopper sees.

**Optional team rating:** dropped in the 2026-12-05 clean-up. The sheet showed star ratings (so it was not blind to the baseline) and nothing turned the ratings into a metric. The report can list blind human rating as future work.

---

## Clean-up after code review (2026-12-05)

- Evaluation: "agent wins" renamed to "higher priority score", with a note that the agent optimises that measure; raw positive share and opinions per pick reported next to it; summary table cut from 11 to 6 columns; empty result lists no longer crash it.
- Blind rating sheet removed (not blind, never scored).
- Weights: wattage fit switched off when a minimum wattage is set; the equal-weight fallback no longer gives weight to a switched-off need match.
- Explanations: aspect shares below 50% now read "Fewer … complaints than usual: 40% of 5 opinions are positive, against 32% for the typical charger".
- Removed the unused `cable_included` attribute; GaN is shown as a tag on result cards.
- VADER: "charges" and "charged" set to neutral (VADER scored them as criminal charges); accuracy 0.649 to 0.661, macro-F1 0.693 to 0.707. All results in this file were refreshed.
- Removed `PROGRESS.txt` (outdated copy of this file); `*.pdf` added to `.gitignore` so course documents stay out of the repo.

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
agent/shopper.py         Step 16
agent/hard_filter.py     Step 17
agent/scoring.py         Step 18
agent/need_match.py      Step 19
agent/ranking.py         Steps 20, 21
agent/explanations.py    Step 22
agent/recommender.py     runs Steps 17 to 22 for one request
app.py                   Step 23 (streamlit run app.py)
tests/test_phase3.py     Step 24
evaluation/personas.py   Step 25
evaluation/comparison.py Step 26
run_evaluation.py        Phase 4 entry point
tests/test_phase4.py     Phase 4 tests
```

**Run:**
```bash
python build_dataset.py products   # Steps 2-5, 7
python build_dataset.py reviews    # Step 6, slow: ~23 GB stream
```

---

## Remaining work (revised scope)

The instructor cut the scope at the milestone: pretrained VADER instead of a trained model, TF-IDF only, no 200-sentence hand-labelling, a per-persona comparison instead of NDCG and blind ratings, and no brand diversification.

| Phase | Step | Task | Status |
|---|---|---|---|
| 2 | 8 | Regex attributes (wattage, GaN) with coverage | ✅ |
| 2 | 9 | Optional 20-title filter spot check | 🟡 sheet ready |
| 2 | 10 | NLTK sentence splitting, keyword aspect tagging (lists in `config.py`) | ✅ |
| 2 | 11 | VADER on tagged sentences (±0.05), charger words added to the lexicon | ✅ |
| 2 | 12 | Weak-label check vs star ratings: accuracy, macro-F1 | ✅ |
| 2 | 13 | Smoothed per-aspect positive share (verified reviews), keep raw counts | ✅ |
| 2 | 14 | Bayesian-smoothed rating | ✅ |
| 2 | 15 | One text document per product, then save `features.csv` | ✅ |
| 3 | 16 | Shopper input (budget, min watts, max delivery days, aspect weights, free text) | ✅ |
| 3 | 17 | Hard filter with per-filter removal counts and the "fewer than 5 left" case | ✅ |
| 3 | 18 | Utility scoring (0–1 components, weights sum to 1) | ✅ |
| 3 | 19 | TF-IDF need match | ✅ |
| 3 | 20 | Top 5–10, ties broken by rating then id | ✅ |
| 3 | 21 | Rating-sort baseline with the same filters | ✅ |
| 3 | 22 | Template explanations with evidence sentence | ✅ |
| 3 | 23 | Streamlit app (synthetic-delivery and not-a-safety-certification notes) | ✅ |
| 3 | 24 | Basic tests: filter rules, price parsing, scoring | ✅ |
| 4 | 25 | 4–6 personas | ✅ |
| 4 | 26 | Agent top 5 vs rating-sort top 5 comparison table | ✅ |
| 5 | 27 | Final report (~10 pages, PDF, 1.5 spacing; page 1 = revised proposal in past tense) | ⬜ |
| 5 | 28 | Presentation (≤15 min, live demo, all members speak) | ⬜ |

## Immediate action items for the team

- [ ] Final report deadline is **Dec 5** in the guidelines: confirm with the instructor whether an extension applies
- [ ] Fill in `reports/filter_spot_check.csv` (Step 9, 5 minutes)
- [ ] Phase 5: write the report (Step 27) and prepare the presentation (Step 28)
- [ ] Merge `dev` into `main` on GitHub
