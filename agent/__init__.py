"""
The `agent` package is the online lane: it answers one shopper request at a
time, using the feature table that the offline `pipeline` package built.

    shopper.py        Step 16: what the shopper asks for (ShopperRequest)
    hard_filter.py    Step 17: remove products that break a constraint
    need_match.py     Step 19: TF-IDF match between request text and products
    scoring.py        Step 18: the utility score (this is the AI agent)
    ranking.py        Steps 20 and 21: top picks and the rating-sort baseline
    explanations.py   Step 22: plain-language reason for every pick
    recommender.py    puts the steps together: recommend(request)

app.py (the Streamlit demo) and the evaluation script only need to call
recommender.recommend().
"""
