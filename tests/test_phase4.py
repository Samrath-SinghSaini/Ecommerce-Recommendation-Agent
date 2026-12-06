"""
Tests for KAN-4 Phase 4: personas, the per-list measurements, the persona
comparison and the blind rating sheet.

Run them with:  python -m pytest
"""

import pandas as pd

import config
from agent.recommender import Recommender
from evaluation import comparison
from evaluation.personas import PERSONAS, Persona
from test_phase3 import make_feature_table


def make_persona(**changes):
    """A simple persona; keyword arguments override its fields."""
    fields = dict(name="Tester", description="test persona", budget=50, min_watts=None,
                  max_delivery_days=None, need_text="macbook laptop",
                  priority_changes={"speed": 5}, priority_aspects=["speed"])
    fields.update(changes)
    return Persona(**fields)


def make_recommender():
    """A Recommender over the four hand-made products, with no sentences."""
    feature_table = make_feature_table()
    sentence_columns = ["parent_asin", "verified_purchase", "sentiment", "rating", "sentence",
                        "aspects", "helpful_vote", "vader_compound"]
    return Recommender(feature_table, pd.DataFrame(columns=sentence_columns))


# Step 25: personas

def test_personas_are_complete_and_valid():
    assert 4 <= len(PERSONAS) <= 6
    for persona in PERSONAS:
        request = persona.to_request()
        assert set(persona.priority_aspects) <= set(config.ASPECT_KEYWORDS)
        assert request.need_text and request.budget > 0
        assert abs(sum(request.normalised_weights().values()) - 1) < 1e-9


def test_persona_keeps_default_priorities_it_does_not_change():
    request = make_persona(priority_changes={"speed": 5}).to_request()
    assert request.priorities["speed"] == 5
    assert request.priorities["size"] == config.DEFAULT_PRIORITIES["size"]


# Step 26: measurements

def test_filter_check_catches_a_pick_over_budget():
    picks = make_feature_table()          # PRICEY100 costs $60
    assert not comparison.measure_list(picks, make_persona(budget=50))["all_filters_respected"]
    assert comparison.measure_list(picks, make_persona(budget=100))["all_filters_respected"]


def test_priority_positive_share_is_pooled_over_picks():
    picks = make_feature_table().iloc[:2]  # speed: 3 of 4 and 40 of 42 positive
    measured = comparison.measure_list(picks, make_persona())
    assert abs(measured["priority_positive_share"] - 43 / 46) < 1e-9
    assert measured["priority_opinions_per_pick"] == 23


def test_compare_persona_gives_both_lists_and_a_verdict():
    comparison_row, pick_rows = comparison.compare_persona(make_recommender(),
                                                           make_persona(budget=100))
    methods = [row["method"] for row in pick_rows]
    assert methods.count("agent") == methods.count("baseline") == 4
    assert comparison_row["overlap"] == 4            # only 4 products exist
    assert comparison_row["agent_all_filters_respected"]
    assert "agent_higher_priority_score" in comparison_row


def test_persona_with_no_products_left_does_not_crash():
    comparison_row, pick_rows = comparison.compare_persona(make_recommender(),
                                                           make_persona(budget=1))
    assert pick_rows == []
    assert comparison_row["overlap"] == 0
    assert not comparison_row["agent_higher_priority_score"]
