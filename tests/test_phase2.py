"""
Small tests for the Phase 2 rules: wattage and attribute extraction, aspect
tagging, VADER labelling and the two smoothing formulas.

Run them with:  python -m pytest
"""

import pandas as pd

import config
from pipeline import attributes, features, sentences, sentiment


# Step 8: attribute extraction

def test_wattage_takes_the_highest_charger_output():
    assert attributes.extract_wattage("PWR+ USB-C 65W 45W 30W Laptop Charger") == 65


def test_wattage_ignores_the_included_cable_rating():
    assert attributes.extract_wattage("20W USB C Charger with 100W USB C Cable") == 20


def test_wattage_falls_back_to_volts_times_amps():
    assert attributes.extract_wattage("Charger 20V 3.25A for Lenovo") == 65


def test_wattage_is_none_when_not_written():
    assert attributes.extract_wattage("USB C Wall Charger for Samsung") is None


def test_gan_and_cable_are_unknown_when_not_mentioned():
    assert attributes.mentions_gan("Anker 65W GaN Charger") is True
    assert attributes.mentions_gan("Anker 65W Charger") is None
    assert attributes.mentions_cable_included("Charger with 6ft USB-C Cable") is True
    assert attributes.mentions_cable_included("Charger") is None


def test_attribute_falls_back_from_title_to_features():
    value, source = attributes.find_attribute(attributes.extract_wattage,
                                              "USB C Charger", "Delivers 45W output")
    assert (value, source) == (45, "features")


# Step 10: aspect tagging

def test_sentence_can_carry_several_aspects():
    assert sentences.tag_aspects("Charges fast but gets really hot") == ["speed", "heat_safety"]


def test_sentence_without_aspect_words_is_untagged():
    assert sentences.tag_aspects("Arrived on Tuesday in a box") == []


# Step 11: VADER with charger words

def test_charger_words_are_negative():
    analyser = sentiment.build_sentiment_analyser()
    compound_score = analyser.polarity_scores("It gets hot and overheats")["compound"]
    assert sentiment.label_from_compound_score(compound_score) == "negative"


def test_star_ratings_map_to_weak_labels():
    assert sentiment.star_rating_to_weak_label(5) == "positive"
    assert sentiment.star_rating_to_weak_label(1) == "negative"
    assert sentiment.star_rating_to_weak_label(3) is None


# Steps 13 and 14: smoothing

def make_sentence_rows(parent_asin, positive_count, negative_count):
    """Build fake verified 'speed' sentences for one product."""
    labels = ["positive"] * positive_count + ["negative"] * negative_count
    return [{"parent_asin": parent_asin, "aspects": "speed", "sentiment": label,
             "verified_purchase": True} for label in labels]


def test_aspect_score_is_pulled_toward_average_when_evidence_is_thin():
    sentence_table = pd.DataFrame(make_sentence_rows("MANY", 90, 10)
                                  + make_sentence_rows("FEW", 1, 0))
    product_table = pd.DataFrame({"parent_asin": ["MANY", "FEW", "NONE"]})
    scored = features.add_aspect_scores(product_table, sentence_table).set_index("parent_asin")

    average_share = 91 / 101
    # One positive mention should not beat ninety positives out of a hundred.
    assert scored.loc["FEW", "speed_score"] < 1.0
    assert abs(scored.loc["NONE", "speed_score"] - average_share) < 1e-3
    assert scored.loc["MANY", "speed_mentions"] == 100


def test_bayesian_rating_favours_many_ratings_over_few():
    # The third product brings the overall average down to a realistic 4.3.
    product_table = pd.DataFrame({"average_rating": [4.9, 4.6, 4.0],
                                  "rating_count": [20, 3000, 3000]})
    rated = features.add_bayesian_rating(product_table)
    assert rated.loc[0, "bayesian_rating"] < rated.loc[1, "bayesian_rating"]
