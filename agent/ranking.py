"""
ranking.py turns scores into ordered lists (KAN-4 Steps 20 and 21).

    rank_by_utility()       the agent's top picks: highest utility first,
                            ties broken by Bayesian rating, then product id
    rank_by_star_rating()   the baseline: what a shopper gets by sorting the
                            same filtered products by star rating

Both work on the same filtered products, so the comparison in the app and in
the evaluation is fair: only the ranking method differs.
"""


def rank_by_utility(scored_products, top_n):
    """Return the top_n products by utility, with a 1-based "rank" column."""
    ranked_products = scored_products.sort_values(
        ["utility", "bayesian_rating", "parent_asin"],
        ascending=[False, False, True]).head(top_n).copy()
    ranked_products.insert(0, "rank", range(1, len(ranked_products) + 1))
    return ranked_products


def rank_by_star_rating(candidate_products, top_n):
    """
    Return the top_n products by plain average star rating: the baseline.
    Ties (very common: many products show 4.5) are broken by the number of
    ratings, then by product id, which is what a shopper's "sort by rating"
    usually does.
    """
    ranked_products = candidate_products.sort_values(
        ["average_rating", "rating_count", "parent_asin"],
        ascending=[False, False, True]).head(top_n).copy()
    ranked_products.insert(0, "rank", range(1, len(ranked_products) + 1))
    return ranked_products
