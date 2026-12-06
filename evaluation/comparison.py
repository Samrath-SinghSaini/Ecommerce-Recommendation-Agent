"""
comparison.py compares the agent's top 5 with the rating-sort top 5 for every
persona (KAN-4 Step 26).

How the functions in this file connect:

    measure_list(picks, persona)
        The numbers for one top-5 list: score on the persona's priority
        aspects, raw positive share and how many opinions stand behind it,
        price, ratings, and whether every pick respects the hard filters.

    compare_persona(recommender, persona)
        Runs the persona through the recommender, which returns both the
        agent's list and the baseline list (same filters), measures both
        with measure_list(), and adds the overlap.

    compare_all_personas(recommender, personas)
        compare_persona() for every persona; returns the comparison table
        and the long table of every pick for the report.

A note on fairness, to repeat in the report:
    The KAN-4 success criterion compares the lists on the smoothed priority
    aspect scores. The agent ranks with those same scores, so it is expected
    to come out ahead on that measure. That is why the raw positive share and
    the number of opinions per pick are reported next to it: they show
    whether the agent's picks are actually better reviewed, and on how much
    evidence.
"""

import pandas as pd


TOP_N = 5


def priority_aspect_score(product, priority_aspects):
    """The mean smoothed aspect score (0 to 1) of one product over the
    persona's priority aspects."""
    return sum(product[f"{aspect}_score"] for aspect in priority_aspects) / len(priority_aspects)


def respects_hard_filters(product, persona):
    """True if one product meets every hard constraint of the persona."""
    if product["price"] > persona.budget:
        return False
    if persona.min_watts and not product["wattage"] >= persona.min_watts:
        return False
    if persona.max_delivery_days and product["delivery_days_synthetic"] > persona.max_delivery_days:
        return False
    return True


def measure_list(picks, persona):
    """
    The comparison numbers for one ranked list.

        mean_priority_score        the smoothed aspect score the agent uses,
                                   averaged over picks and priority aspects
        priority_positive_share    all positive opinions on the priority
                                   aspects divided by all opinions, pooled
                                   over the picks (raw, no smoothing)
        priority_opinions_per_pick how much evidence stands behind the share

    An empty list (the filters left no products) gives empty numbers.
    """
    if picks.empty:
        return {"mean_priority_score": float("nan"), "priority_positive_share": float("nan"),
                "priority_opinions_per_pick": float("nan"), "mean_price": float("nan"),
                "median_rating_count": float("nan"), "all_filters_respected": True}

    priority_aspects = persona.priority_aspects
    positive_total = sum(picks[f"{aspect}_positive"].sum() for aspect in priority_aspects)
    negative_total = sum(picks[f"{aspect}_negative"].sum() for aspect in priority_aspects)
    opinion_total = positive_total + negative_total

    return {
        "mean_priority_score": picks.apply(
            lambda product: priority_aspect_score(product, priority_aspects), axis=1).mean(),
        "priority_positive_share": positive_total / opinion_total if opinion_total else float("nan"),
        "priority_opinions_per_pick": opinion_total / len(picks),
        "mean_price": picks["price"].mean(),
        "median_rating_count": picks["rating_count"].median(),
        "all_filters_respected": all(respects_hard_filters(product, persona)
                                     for _, product in picks.iterrows()),
    }


def compare_persona(recommender, persona):
    """
    Run one persona through both methods.

    Returns (comparison_row, pick_rows):
        comparison_row  one dict with agent_ and baseline_ metrics and the
                        overlap between the two lists
        pick_rows       one dict per pick of both lists, for the report
    """
    result = recommender.recommend(persona.to_request(top_n=TOP_N))
    lists_by_method = {"agent": result.agent_picks, "baseline": result.baseline_picks}

    comparison_row = {"persona": persona.name,
                      "priority_aspects": ", ".join(persona.priority_aspects),
                      "products_after_filters": len(result.filter_result.surviving_products)}
    pick_rows = []

    for method_name, picks in lists_by_method.items():
        for metric_name, value in measure_list(picks, persona).items():
            comparison_row[f"{method_name}_{metric_name}"] = value

        for _, product in picks.iterrows():
            pick_rows.append({
                "persona": persona.name, "method": method_name, "rank": product["rank"],
                "parent_asin": product["parent_asin"], "title": product["title"],
                "price": product["price"], "wattage": product["wattage"],
                "average_rating": product["average_rating"],
                "rating_count": product["rating_count"],
                "review_count": product["review_count"],
                "priority_score": round(priority_aspect_score(product, persona.priority_aspects), 3),
            })

    shared_ids = set(result.agent_picks["parent_asin"]) & set(result.baseline_picks["parent_asin"])
    comparison_row["overlap"] = len(shared_ids)

    # The KAN-4 criterion: a higher priority score while respecting the filters.
    # Expected for the agent by design (see the note at the top of this file).
    comparison_row["agent_higher_priority_score"] = bool(
        comparison_row["agent_mean_priority_score"] > comparison_row["baseline_mean_priority_score"]
        and comparison_row["agent_all_filters_respected"])
    return comparison_row, pick_rows


def compare_all_personas(recommender, personas):
    """Compare every persona. Returns (comparison_table, pick_table)."""
    comparison_rows, all_pick_rows = [], []
    for persona in personas:
        comparison_row, pick_rows = compare_persona(recommender, persona)
        comparison_rows.append(comparison_row)
        all_pick_rows.extend(pick_rows)
    return pd.DataFrame(comparison_rows), pd.DataFrame(all_pick_rows)
