"""
Tests for KAN-4 Step 24: the title filter rules, price parsing, and the
agent's hard filter, scoring, ranking and explanations.

The agent tests use a tiny hand-made feature table, so every expected value
can be checked by hand.

Run them with:  python -m pytest
"""

import pandas as pd
import pytest

import config
from agent import explanations, hard_filter, ranking, scoring
from agent.need_match import NeedMatcher
from agent.shopper import ShopperRequest
from pipeline import products


# Phase 1 rules: title filter (Step 3) and price parsing (Step 4)

@pytest.mark.parametrize("title, expected_keep", [
    ("Anker 65W GaN USB C Wall Charger Block", True),
    ("20W USB C Charger with 6ft Cable, Fast Charging Block", True),
    ("USB C Car Charger 45W PD", False),                   # car charger
    ("15W Wireless Charger Pad USB-C", False),             # wireless
    ("Power Bank 10000mAh USB C PD Portable Charger", False),
    ("USB C Charging Cable for Samsung Charger", False),    # cable only
    ("Anker Wall Charger 12W USB-A", False),               # not USB-C
])
def test_title_filter(title, expected_keep):
    keep, _ = products.classify_title(title)
    assert keep == expected_keep


@pytest.mark.parametrize("raw_price, expected_price", [
    (19.99, 19.99),
    ("$1,019.99", 1019.99),
    ("from 12.99", 12.99),
    (None, None),
    ("None", None),
    (0, None),
])
def test_parse_price(raw_price, expected_price):
    assert products.parse_price(raw_price) == expected_price


# A tiny feature table for the agent tests

def make_feature_table():
    """Four products with every column the agent reads."""
    rows = [
        # id, price, watts, stars, ratings, delivery, bayesian, document
        ("CHEAP20", 10.0, 20.0, 4.5, 500, 2, 4.40, "small 20W phone charger for iphone"),
        ("LAPTOP65", 30.0, 65.0, 4.6, 3000, 5, 4.55, "65W GaN laptop charger for macbook travel"),
        ("PRICEY100", 60.0, 100.0, 4.7, 800, 1, 4.50, "100W laptop charger for macbook pro"),
        ("UNKNOWNW", 15.0, None, 4.9, 25, 3, 4.30, "usb c wall charger for tablet"),
    ]
    feature_table = pd.DataFrame(rows, columns=[
        "parent_asin", "price", "wattage", "average_rating", "rating_count",
        "delivery_days_synthetic", "bayesian_rating", "product_document"])
    feature_table["title"] = feature_table["product_document"]
    feature_table["review_count"] = [40, 200, 60, 3]

    # Aspect counts: LAPTOP65 has many positive speed opinions and many
    # negative heat opinions, the others have a few of each.
    for aspect in config.ASPECT_KEYWORDS:
        feature_table[f"{aspect}_positive"] = [3, 3, 3, 0]
        feature_table[f"{aspect}_negative"] = [1, 1, 1, 0]
        feature_table[f"{aspect}_neutral"] = 0
        feature_table[f"{aspect}_mentions"] = [4, 4, 4, 0]
        feature_table[f"{aspect}_score"] = [0.7, 0.7, 0.7, 0.6]
    feature_table.loc[1, ["speed_positive", "speed_negative", "speed_score"]] = [40, 2, 0.93]
    feature_table.loc[1, ["heat_safety_positive", "heat_safety_negative"]] = [2, 18]
    return scoring.add_percentile_components(feature_table)


# Step 16: weights

def test_weights_sum_to_one_and_ignore_need_without_text():
    weights = ShopperRequest(budget=30, need_text="").normalised_weights()
    assert abs(sum(weights.values()) - 1) < 1e-9
    assert weights["need_match"] == 0


def test_all_zero_priorities_give_equal_weights_to_usable_components():
    request = ShopperRequest(budget=30, priorities={name: 0 for name in config.DEFAULT_PRIORITIES})
    weights = request.normalised_weights()
    # No need text, so need match stays off; the other 8 share the weight.
    assert weights["need_match"] == 0
    other_weights = [weight for name, weight in weights.items() if name != "need_match"]
    assert all(abs(weight - 1 / 8) < 1e-9 for weight in other_weights)


def test_wattage_fit_is_off_when_a_minimum_is_set():
    # The filter already removed everything below the minimum, so wattage
    # fit would be 1.0 for every product and could not separate them.
    assert ShopperRequest(budget=30, min_watts=45).normalised_weights()["wattage_fit"] == 0
    assert ShopperRequest(budget=30).normalised_weights()["wattage_fit"] > 0


# Step 17: hard filter

def test_budget_and_wattage_filters_count_removals():
    request = ShopperRequest(budget=50, min_watts=45)
    result = hard_filter.apply_hard_filters(make_feature_table(), request)

    # Budget removes PRICEY100; the 45W minimum removes CHEAP20 and the
    # product with unknown wattage.
    assert [step.removed_count for step in result.steps] == [1, 2]
    assert result.surviving_products["parent_asin"].tolist() == ["LAPTOP65"]
    assert "Budget" in result.warning or "45 W" in result.warning


def test_unknown_wattage_is_kept_without_a_minimum():
    result = hard_filter.apply_hard_filters(make_feature_table(), ShopperRequest(budget=50))
    assert "UNKNOWNW" in result.surviving_products["parent_asin"].tolist()


def test_delivery_filter_uses_synthetic_days():
    request = ShopperRequest(budget=100, max_delivery_days=2)
    result = hard_filter.apply_hard_filters(make_feature_table(), request)
    assert set(result.surviving_products["parent_asin"]) == {"CHEAP20", "PRICEY100"}


def test_no_warning_when_enough_products_survive():
    large_table = pd.concat([make_feature_table()] * 2, ignore_index=True)
    result = hard_filter.apply_hard_filters(large_table, ShopperRequest(budget=100))
    assert result.warning is None


# Step 18: scoring

def score(feature_table, request):
    need_similarities = NeedMatcher(feature_table).similarity_scores(request.need_text)
    return scoring.score_products(feature_table, request, need_similarities)


def test_components_are_between_zero_and_one_and_utility_adds_up():
    request = ShopperRequest(budget=100, need_text="macbook laptop")
    scored_products = score(make_feature_table(), request)

    component_columns = [column for column in scored_products if column.startswith("component_")]
    assert ((scored_products[component_columns] >= 0) & (scored_products[component_columns] <= 1)).all().all()

    contribution_columns = [column for column in scored_products if column.startswith("contribution_")]
    assert (scored_products[contribution_columns].sum(axis=1) - scored_products["utility"]).abs().max() < 1e-9


def test_price_value_and_wattage_fit():
    request = ShopperRequest(budget=40, min_watts=40)
    scored_products = score(make_feature_table(), request).set_index("parent_asin")
    assert scored_products.loc["CHEAP20", "component_price_value"] == pytest.approx(0.75)
    assert scored_products.loc["CHEAP20", "component_wattage_fit"] == pytest.approx(0.5)
    assert scored_products.loc["LAPTOP65", "component_wattage_fit"] == 1.0
    assert scored_products.loc["UNKNOWNW", "component_wattage_fit"] == config.UNKNOWN_WATTAGE_FIT


def test_priorities_change_the_winner():
    feature_table = make_feature_table()
    only_price = {name: 0 for name in config.DEFAULT_PRIORITIES} | {"price_value": 5}
    only_speed = {name: 0 for name in config.DEFAULT_PRIORITIES} | {"speed": 5}

    cheapest_first = ranking.rank_by_utility(score(feature_table, ShopperRequest(budget=100, priorities=only_price)), 1)
    fastest_first = ranking.rank_by_utility(score(feature_table, ShopperRequest(budget=100, priorities=only_speed)), 1)
    assert cheapest_first["parent_asin"].iloc[0] == "CHEAP20"
    assert fastest_first["parent_asin"].iloc[0] == "LAPTOP65"


# Steps 20 and 21: ranking

def test_utility_ties_are_broken_by_rating_then_id():
    tied_products = pd.DataFrame({"parent_asin": ["B", "A", "C"],
                                  "utility": [0.5, 0.5, 0.5],
                                  "bayesian_rating": [4.0, 4.0, 4.5]})
    ranked = ranking.rank_by_utility(tied_products, 3)
    assert ranked["parent_asin"].tolist() == ["C", "A", "B"]
    assert ranked["rank"].tolist() == [1, 2, 3]


def test_baseline_sorts_by_stars_then_rating_count():
    ranked = ranking.rank_by_star_rating(make_feature_table(), 4)
    assert ranked["parent_asin"].tolist() == ["UNKNOWNW", "PRICEY100", "LAPTOP65", "CHEAP20"]


# Step 22: explanations

def test_explanation_numbers_come_from_the_feature_table():
    feature_table = make_feature_table()
    request = ShopperRequest(budget=50, min_watts=60, need_text="macbook travel")
    scored_products = score(feature_table, request)
    laptop = scored_products.set_index("parent_asin", drop=False).loc["LAPTOP65"]

    typical_shares = explanations.typical_positive_shares(feature_table)
    sentence_table = pd.DataFrame([{
        "parent_asin": "LAPTOP65", "verified_purchase": True, "sentiment": "positive",
        "rating": 5, "helpful_vote": 3, "vader_compound": 0.8, "aspects": "speed",
        "sentence": "Charges my laptop really fast."}])
    explanation = explanations.explain_pick(laptop, request, request.normalised_weights(),
                                            sentence_table, NeedMatcher(feature_table),
                                            typical_shares)
    # The three largest contributions, each quoting the product's own values.
    # Wattage is not among them: with a minimum set, its weight is 0.
    assert explanation.reasons == [
        "Rated 4.6 stars from 3,000 ratings.",
        "The listing matches your request on \"macbook\".",
        "95% of 42 charging speed opinions are positive (typical charger: 92%)."]
    # 18 of 20 heat opinions are negative, far above typical: a caution.
    assert any("90% of 20 heat and safety opinions are negative" in caution
               for caution in explanation.cautions)
    assert explanation.evidence_sentence == "Charges my laptop really fast."
