# Product Recommendation Agent: USB-C wall chargers

AII501 Artificial Intelligence, Fall 2026 · Team: Krish Nileshbhai Falakiya, Samrath Singh Saini, Yekta Rahbari

## Overview

Shopping for a USB-C charger means choosing between hundreds of near-identical
listings, and star ratings barely separate them. This project is an AI agent
that picks chargers for you based on what their reviews actually say.

You give it your budget, the wattage you need, how fast you need it delivered,
what matters most to you (charging speed, heat, durability, size,
compatibility) and a short description of your need. The agent then:

1. **Removes** every charger that breaks one of your hard limits.
2. **Scores** the rest using review sentiment, a rating adjusted for how many
   people rated the product, price, wattage, and how well the listing matches
   your description.
3. **Returns** the top 5 to 10, each with plain-language reasons and a quote
   from a real verified review.

It runs on 400 chargers and 20,220 reviews from a public Amazon dataset. A
Streamlit app shows the agent's picks next to a plain "sort by stars" list so
you can see the difference.

### Example

Request: budget $50, at least 65 W, size and compatibility matter most,
"one compact charger for my MacBook and my phone when I travel".

> **#1 · Samsung Laptop Charger, USB C Laptop Charger 65W** ($18.99 · 65W · 4.5★ from 440 ratings)
> - 92% of 13 compatibility opinions are positive (typical charger: 71%).
> - 100% of 11 charging speed opinions are positive (typical charger: 87%).
> - Rated 4.5 stars from 440 ratings.
> - *"...the actual plug is quite large making it a bit bulky for traveling, but overall I am happy with the purchase..."* (verified review)

The "sort by stars" list for the same request starts with a 4.9-star charger
that has only 37 ratings and 19 written reviews.

## AI models and concepts used

| What | Where | Why |
|---|---|---|
| **Utility-based agent** | `agent/scoring.py` | Scores each product as a weighted sum of 0 to 1 components; the shopper's priorities set the weights. Every score maps to a reason. |
| **VADER sentiment** (pretrained, rule-based) | `pipeline/sentiment.py` | Labels each review sentence positive, negative or neutral. 26 charger words were added to its word list ("hot", "overheats", "slow"...) and 2 were made neutral ("charges" and "charged", which VADER reads as criminal charges). This raised agreement with star ratings from 0.54 to 0.66. |
| **Aspect tagging** (keyword lists) | `pipeline/sentences.py` | Finds which sentences talk about speed, heat/safety, durability, size or compatibility. Sentences are split with NLTK. |
| **TF-IDF and cosine similarity** (scikit-learn) | `agent/need_match.py` | Matches the shopper's free-text need with each product's listing text. |
| **Bayesian smoothing** | `pipeline/features.py` | Pulls ratings and aspect scores of products with little evidence toward the average, so a handful of reviews cannot win. |
| **Percentile normalisation** | `agent/scoring.py` | Puts every component on the same 0 to 1 spread so the shopper's priorities really control the trade-off. |
| **Regular expressions** | `pipeline/attributes.py`, `pipeline/products.py` | Extract wattage and GaN from listing text; keep only wall USB-C chargers. |
| **Weak-label evaluation** | `pipeline/sentiment.py` | Checks VADER against review star ratings (accuracy, macro-F1). |
| **Hard constraints** (plain rules, not AI) | `agent/hard_filter.py` | Budget, minimum wattage and delivery time remove products before scoring. |

## Requirements

- **Python 3.10 or newer** (developed on 3.13).
- About **8 MB** of disk for the committed data, plus the Python packages in `requirements.txt` (pandas, numpy, requests, nltk, vaderSentiment, scikit-learn, streamlit, pytest).
- **No internet needed to run the demo.** The processed data is in the repository.
- Internet is only needed to rebuild the data from scratch, which streams about 28 GB from Hugging Face. The first `build_features.py` run also downloads NLTK's small sentence-splitter model.

## Running the project

### 1. Set up

```bash
python -m venv .venv
.venv\Scripts\activate              # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

### 2. Start the app

```bash
streamlit run app.py                # opens http://localhost:8501 in the browser
```

The app loads in about 3 seconds and answers each request in well under a second.

### 3. Try it with a persona

A persona is a ready-made shopper. Picking one fills in every input for you.

1. In the sidebar, open **Start from a persona** and pick one, e.g. **Laptop traveller**.
2. Read the page from top to bottom:
   - **Hard filters**: how many chargers each of your limits removed.
   - **Agent's picks**: each card shows the reasons, any cautions, and a quote from a verified review.
   - **Sorted by star rating**: the same chargers ranked by stars only. Note how few ratings the top products have.
   - The figures at the top compare the two lists: mean price, median number of ratings, and how many products both lists share.
3. Change one input and watch the list re-rank, e.g. move "Heat and safety" to 5,
   or type a new need such as "charger for my Nintendo Switch".
4. Try an impossible request: set the budget to $5. The app explains that no
   charger qualifies and which limit to relax.
5. Pick **Custom (set your own)** to keep the current inputs and change them freely.

The six personas are Laptop traveller, Safety-first parent, Student on $15,
Fast-charging Android user, Office laptop replacement, and Needs it in 2 days.

### 4. Run the tests

```bash
python -m pytest                    # 44 tests, a few seconds
```

### 5. Rebuild the results (optional)

The processed data is already in the repository, so steps 1 to 4 need no
internet. To redo the analysis from the committed data:

```bash
python build_features.py            # re-reads the reviews and rebuilds features.csv, about 10 seconds
python run_evaluation.py            # reruns the persona comparison, writes reports/persona_comparison.md
```

### 6. Rebuild the dataset from scratch (optional, slow)

This downloads about 28 GB from Hugging Face line by line and keeps only the
chargers. Nothing large is stored on disk.

```bash
python build_dataset.py products    # reads 1.6M products (~5 GB), keeps wall USB-C chargers, samples 400
python build_dataset.py reviews     # reads 43.9M reviews (~23 GB) once; can take hours
python build_features.py            # then rebuild the analysis as in step 5
python run_evaluation.py
```

After the first `products` run, the charger listings are cached in
`data/interim/`, so changing a filter rule in `config.py` and re-running
`products` takes seconds. Every random step uses the fixed seed 42, so the
same 400 products come out every time.

## How it works

The work is split into two stages.

### Offline stage: run once to prepare the data

| Step | What happens | Output |
|---|---|---|
| 1. Collect | Stream the Amazon Reviews 2023 Electronics files and keep wall USB-C chargers that have a price and at least 20 ratings. Sample 400. Reviewer IDs are never stored. | `products.csv`, `reviews.csv` |
| 2. Read the listings | Find each charger's wattage and whether it is GaN from its title and features. | wattage and GaN columns |
| 3. Read the reviews | Split every review into sentences and tag the ones that talk about speed, heat and safety, durability, size or compatibility. | `review_sentences.csv` |
| 4. Judge each sentence | VADER labels each tagged sentence positive, negative or neutral. | sentiment column |
| 5. Score each product | For every aspect, count the opinions from verified buyers and turn them into a score that is pulled toward the average when there are few opinions. Do the same for the star rating. | `features.csv`, one row per product |

### Online stage: runs for every shopper request

| Step | What happens |
|---|---|
| 1. Shopper input | Budget, minimum wattage, delivery time, priorities from 0 to 5, and a short description. |
| 2. Hard filter | Plain rules remove every charger over budget, too slow to arrive or below the wattage. |
| 3. Need match | TF-IDF compares the shopper's description with each listing's text. |
| 4. Utility score | Each remaining charger gets a 0 to 1 value for rating, price, wattage, need match and the five aspects. The shopper's priorities set the weights. |
| 5. Rank | The top 5 to 10 by utility, plus the same chargers sorted by stars for comparison. |
| 6. Explain | The biggest score contributions become the reasons. Weak aspects become cautions, and a verified review sentence is quoted as evidence. |

## Project structure

```
config.py              every setting: seed, paths, filter rules, aspect keywords,
                       VADER word additions, smoothing strengths, default priorities
build_dataset.py       builds data/processed/products.csv and reviews.csv
build_features.py      builds data/processed/review_sentences.csv and features.csv
run_evaluation.py      runs the persona comparison and writes reports/persona_*
app.py                 the Streamlit demo

pipeline/              offline stage: data and review mining
  data_source.py       streams a remote JSONL file one line at a time
  products.py          charger filter, price parsing, sampling, synthetic delivery days
  reviews.py           collects and cleans the reviews of the sampled products
  attributes.py        wattage and GaN from the listing text
  sentences.py         sentence splitting and aspect tagging
  sentiment.py         VADER labels and the check against star ratings
  features.py          aspect scores, Bayesian rating, product text documents

agent/                 online stage: answers one request
  shopper.py           ShopperRequest: constraints, priorities, need text
  hard_filter.py       budget / delivery / wattage filters with removal counts
  need_match.py        TF-IDF similarity between the need text and products
  scoring.py           the utility score (the agent)
  ranking.py           the agent's ranking and the star-rating baseline
  explanations.py      reasons, cautions and the evidence sentence
  recommender.py       runs the steps above: Recommender.recommend(request)

evaluation/
  personas.py          the six shopper personas (also in the app's sidebar)
  comparison.py        agent vs star-sort measurements per persona

tests/                 44 pytest tests (review mining, agent, evaluation)
data/interim/          cached charger listings, 260 MB (not committed, rebuilt on demand)
data/processed/        products, reviews, review_sentences, features (committed)
reports/               numbers for the report: filter samples, attribute coverage,
                       aspect counts, VADER check, persona comparison
PROGRESS.md            detailed progress log with every measured result
```

## Data files

| File | Rows | Contents |
|---|---|---|
| `products.csv` | 400 | `parent_asin, title, store, price, average_rating, rating_count, features, description, delivery_days_synthetic` |
| `reviews.csv` | 20,220 | `review_id, parent_asin, rating, text, helpful_vote, verified_purchase` (no reviewer IDs) |
| `review_sentences.csv` | 17,198 | aspect-tagged sentences: `sentence, aspects, vader_compound, sentiment` plus the review's rating and verified flag |
| `features.csv` | 400 | products.csv plus `wattage, wattage_source, is_gan`, for each aspect `_positive / _negative / _neutral / _mentions / _score`, `bayesian_rating, review_count, verified_review_count, product_document` |

Empty values mean "not found in the listing", never "no".

> **`delivery_days_synthetic` is randomly generated** (1 to 7 days, seed 42).
> The dataset has no delivery data, so this column exists only to demonstrate
> the delivery filter. The app says so on every page.

## Results

| Measure | Result |
|---|---|
| Products streamed, then kept as wall USB-C chargers | 1,610,012, then 3,472 |
| With a price and at least 20 ratings, then sampled | 1,258, then 400 |
| Wattage found / GaN mentioned | 93% / 6% of products |
| Review sentences, then mentioning an aspect | 51,608, then 17,198 |
| VADER vs star ratings | accuracy 0.661, macro-F1 0.707 (0.543 and 0.617 without the word-list changes) |
| Persona comparison | The agent's top 5 has the higher priority-aspect score for 6 of 6 personas, and all picks respect the hard filters. This is expected, because the agent optimises that score. The fairer view: the agent's picks have 3 to 79 review opinions per product behind them; the star-sort picks have 0.4 to 4. Details in `reports/persona_comparison.md`. |

## Limitations

- **No ground truth for "best".** The persona comparison is indicative, and partly favours the agent by design.
- **VADER misses some sentences.** It is a general-purpose model, so sarcasm and mixed sentences ("I love the look, BUT it gets super hot") can be mislabelled. Its labels are checked only against star ratings, which describe whole reviews rather than single sentences.
- **The keyword filter is imperfect.** A few cables and travel adapters remain among the 400 "chargers".
- **The data is a 2023 snapshot.** Prices and ratings are not live, and delivery days are synthetic.
- **Not a safety certification.** The agent ranks listings by reviews and specifications only.

## References

- Dataset: Hou, Y., Li, J., He, Z., Yan, A., Chen, X., & McAuley, J. (2024). *Bridging Language and Items for Retrieval and Recommendation.* arXiv:2403.03952. https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023 (academic, non-commercial use)
- VADER: Hutto, C. J., & Gilbert, E. (2014). *VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text.* ICWSM.
- Libraries: NLTK, scikit-learn, pandas, Streamlit.
