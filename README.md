# Product Recommendation Agent: USB-C wall chargers

AII501 Artificial Intelligence, Fall 2026 · Team: Krish Nileshbhai Falakiya, Samrath Singh Saini, Yekta Rahbari

## Overview

Online stores list hundreds of near-identical USB-C chargers, and sorting by
star rating barely separates them: half of the chargers in our sample sit
between 4.2 and 4.5 stars, and a product with 4.9 stars from 20 ratings outranks one with 4.6 from 3,000. What
actually differs between chargers (does it run hot, does it last, does it
really charge a laptop, is it small enough to travel with) is buried in
thousands of review sentences. This project is a recommendation agent that
reads those reviews for you. A shopper states a budget, a minimum wattage, a
delivery time, how much they care about speed, heat, durability, size and
compatibility, and a sentence describing their need. The agent removes every
product that breaks a hard constraint, scores the rest with a weighted utility
function built from review sentiment, a rating adjusted for how many ratings
a product has, price, wattage and how well the listing matches the shopper's
words, and returns the top 5 to 10 chargers, each with a plain-language reason
and a quote from a real verified review. It runs on 400 chargers and 20,220
reviews from a public Amazon dataset, and a Streamlit app shows the agent's
picks next to a plain "sort by stars" list so the difference is visible.

### Example

Request: budget $50, at least 65 W, size and compatibility matter most,
"one compact charger for my MacBook and my phone when I travel".

> **#1 · Mac Book Pro Charger, 118W USB C Fast Charger Power Adapter** ($37.99 · 118W · 4.7★ from 2,102 ratings)
> - 85% of 75 size and portability opinions are positive (typical charger: 79%).
> - 82% of 233 compatibility opinions are positive (typical charger: 68%).
> - Rated 4.7 stars from 2,102 ratings.
> - *"The item feels heavy duty and the shell is definitely thick and solid plastic."* (verified review)

The "sort by stars" list for the same request starts with a 4.9-star charger
that has only 37 ratings and 19 written reviews.

## AI models and concepts used

| What | Where | Why |
|---|---|---|
| **Utility-based agent** | `agent/scoring.py` | Scores each product as a weighted sum of 0 to 1 components; the shopper's priorities set the weights. Every score maps to a reason. |
| **VADER sentiment** (pretrained, rule-based) | `pipeline/sentiment.py` | Labels each review sentence positive, negative or neutral. 27 charger words were added to its word list ("hot", "overheats", "slow"...), which raised agreement with star ratings from 0.54 to 0.65. |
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

## Quick start: run the demo

```bash
python -m venv .venv
.venv\Scripts\activate              # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py                # opens http://localhost:8501 in the browser
```

## Demonstrating it to an audience

Yes, the project is built to be shown live. You enter a list of requirements
and get back a ranked list of products with reasons, in well under a second.

1. Start the app with `streamlit run app.py` before the talk (loading takes about 3 seconds).
2. In the sidebar, pick a persona, e.g. **Laptop traveller**. Every input fills in.
3. Walk through the page from top to bottom:
   - **Hard filters**: how many products each constraint removed.
   - **Agent's picks**: the reasons, cautions and review quote on each card.
   - **Sorted by star rating**: the same products ranked by stars; point out the low rating counts.
   - The comparison figures at the top: mean price, median ratings, overlap between the two lists.
4. Change one thing live, e.g. move "Heat and safety" to 5, or type a new need such as "charger for my Nintendo Switch", and the list re-ranks.
5. Show the edge case: set the budget to $5. The app explains that no product qualifies and which constraint to relax.

The six personas are Laptop traveller, Safety-first parent, Student on $15,
Fast-charging Android user, Office laptop replacement, and Needs it in 2 days.

## Rebuilding everything from scratch (optional)

The demo does not need this; the outputs are already committed.

```bash
python build_dataset.py products    # stream ~5 GB of product data, filter, sample 400 chargers
python build_dataset.py reviews     # stream ~23 GB of reviews once (slow: can take hours)
python build_features.py            # review mining, about 10 seconds
python run_evaluation.py            # persona comparison, writes reports/persona_comparison.md
python -m pytest                    # 44 tests
```

After the first product run, the charger listings are cached in
`data/interim/`, so changing a filter rule in `config.py` and re-running
`products` takes seconds. Every random step uses the fixed seed 42, so the
same 400 products come out every time.

## How it works

The work is split into a stage that runs once (offline) and a stage that
answers each request (online).

```
OFFLINE (run once)                                    ONLINE (every request)

Amazon Reviews 2023, streamed                         Shopper input (sidebar)
 -> keep wall USB-C chargers with a price               -> hard filter: budget, delivery, watts
    and at least 20 ratings, sample 400                 -> utility score: weighted sum of
 -> collect their reviews (20,220)                         rating, price, wattage, need match
 -> wattage and GaN from the listing text                  and five aspect scores
 -> split into sentences, tag aspects, VADER            -> top 5-10, plus the star-sort list
 -> smoothed aspect scores, Bayesian rating             -> reasons, cautions, review quote
 -> features.csv (one row per product)                  -> Streamlit app
```

1. **Data**: the product and review files are read line by line over HTTPS, and only matching rows are kept. Reviewer IDs are never stored.
2. **Review mining**: each review is split into sentences. Sentences that mention an aspect are tagged and scored by VADER. For each product and aspect, the share of positive opinions from verified-purchase reviews is smoothed toward the average.
3. **Agent**: for every request the hard filter runs first. Then each product gets a 0 to 1 value for each component, and those are combined with the shopper's weights. The largest contributions become the reasons in the explanation.
4. **Evaluation**: six personas are run through the agent and the star-sort baseline, and the two lists are compared.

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
| VADER vs star ratings | accuracy 0.649, macro-F1 0.693 (0.543 and 0.617 without the charger words) |
| Persona comparison | The agent's top 5 has the higher priority-aspect score for 6 of 6 personas, and all picks respect the hard filters. This is expected, because the agent optimises that score. The fairer view: the agent's picks have 4 to 79 review opinions per product behind them; the star-sort picks have 0.4 to 4. Details in `reports/persona_comparison.md`. |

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
