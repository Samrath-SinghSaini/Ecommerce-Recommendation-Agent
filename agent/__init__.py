"""
The `agent` package is the online lane: it answers one shopper request at a
time, using the feature table that the offline `pipeline` package built.

    shopper.py        what the shopper asks for (ShopperRequest)
    hard_filter.py    remove products that break a constraint
    need_match.py     TF-IDF match between request text and products
    scoring.py        the utility score (this is the AI agent)
    ranking.py        top picks and the rating-sort baseline
    explanations.py   plain-language reason for every pick
    recommender.py    puts the steps together: recommend(request)

app.py (the Streamlit demo) and the evaluation script only need to call
recommender.recommend().
"""
