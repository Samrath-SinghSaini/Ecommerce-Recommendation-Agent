"""
scoring.py computes the utility score of every product that passed the hard
filter (KAN-4 Step 18). This weighted utility function is the agent.

    utility = sum over components of  weight * component value

Every component is on a 0 to 1 scale (1 is best):

    rating             percentile of the Bayesian rating among all 400 products
    price_value        1 - price / budget  (cheaper is better)
    wattage_fit        min(1, wattage / reference wattage)
    need_match         TF-IDF similarity, divided by the best match on offer
    one per aspect     percentile of the smoothed aspect score among all products

Why percentiles for the rating and the aspects?
    The raw values are bunched together (for example most heat scores sit
    near 0.40), while price value spreads from 0 to 1. Used raw, price would
    decide almost every ranking. A percentile ("better than 80% of chargers
    on heat") puts every component on the same spread, so the shopper's
    priorities really control the trade-off.

The weights come from ShopperRequest.normalised_weights() and sum to 1.
Each product's contribution per component (weight times value) is kept,
because the explanations are built from the largest contributions.
"""

import config


ASPECT_NAMES = list(config.ASPECT_KEYWORDS)

# Components that are fixed properties of a product (they do not depend on
# the request), so they are computed once for the whole table.
PERCENTILE_SOURCE_COLUMNS = {"rating": "bayesian_rating",
                             **{aspect: f"{aspect}_score" for aspect in ASPECT_NAMES}}


def add_percentile_components(feature_table):
    """
    Add the request-independent components rating and one per aspect, as
    percentiles over the full feature table. Called once when the data is
    loaded, so a product's percentile does not change with the filters.

    The new columns are named component_<name>, e.g. component_speed.
    """
    feature_table = feature_table.copy()
    for component_name, source_column in PERCENTILE_SOURCE_COLUMNS.items():
        # rank(pct=True) gives 1.0 to the best product; ties share the average rank.
        feature_table[f"component_{component_name}"] = feature_table[source_column].rank(pct=True)
    return feature_table


def wattage_fit(wattage, reference_watts):
    """min(1, wattage / reference), or a neutral value when wattage is unknown."""
    if wattage != wattage:          # NaN is the only value not equal to itself
        return config.UNKNOWN_WATTAGE_FIT
    return min(1.0, wattage / reference_watts)


def score_products(candidate_products, request, need_similarities):
    """
    Add the request-dependent components, the per-component contributions
    and the final utility column to the candidate products.

    Input:
        candidate_products  products that passed the hard filter, with the
                            component_ columns from add_percentile_components()
        request             the ShopperRequest
        need_similarities   Series of TF-IDF similarities indexed by parent_asin
    Output:
        a copy of candidate_products with columns component_<name>,
        contribution_<name> and utility.
    """
    scored_products = candidate_products.copy()

    # Price value: a product at half the budget scores 0.5.
    scored_products["component_price_value"] = (
        1 - scored_products["price"] / request.budget).clip(lower=0, upper=1)

    # Wattage fit against the shopper's minimum, or the default reference.
    reference_watts = request.min_watts or config.DEFAULT_REFERENCE_WATTS
    scored_products["component_wattage_fit"] = scored_products["wattage"].apply(
        lambda wattage: wattage_fit(wattage, reference_watts))

    # Need match: rescale so the best-matching candidate scores 1.
    candidate_similarities = need_similarities.reindex(scored_products["parent_asin"]).to_numpy()
    best_similarity = candidate_similarities.max() if len(candidate_similarities) else 0
    if best_similarity > 0:
        scored_products["component_need_match"] = candidate_similarities / best_similarity
    else:
        scored_products["component_need_match"] = 0.0
    scored_products["need_similarity"] = candidate_similarities

    # Weighted sum of all components.
    weights = request.normalised_weights()
    scored_products["utility"] = 0.0
    for component_name, weight in weights.items():
        contribution = weight * scored_products[f"component_{component_name}"]
        scored_products[f"contribution_{component_name}"] = contribution
        scored_products["utility"] += contribution

    return scored_products
