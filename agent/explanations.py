"""
explanations.py writes a plain-language reason for every pick (KAN-4 Step 22).

The explanation is built from templates, not generated freely, so every
number in it traces back to the feature table or the review sentences:

    reasons     one sentence for each of the pick's largest score
                contributions, e.g. "$14 under your $50 budget."
    cautions    warnings the shopper should see: an aspect where this
                product gets more negative opinions than the typical
                charger, or very few written reviews
    evidence    one real review sentence supporting the pick's strongest
                review-based aspect

Aspect numbers are always shown next to the typical share for all chargers,
because the aspects differ a lot: people mostly write about heat and
durability when something goes wrong, so "45% positive" is good for
durability but poor for charging speed.

Example result:
    "67W covers your 65W minimum. 91% of 140 charging speed opinions are
     positive (typical charger: 84%). $14.01 under your $50 budget.
     Caution: 70% of 20 heat and safety opinions are negative (typical: 58%)."
"""

from dataclasses import dataclass, field

import config


ASPECT_NAMES = list(config.ASPECT_KEYWORDS)
REASONS_PER_PICK = 3


@dataclass
class Explanation:
    """The explanation of one pick, ready for display."""
    reasons: list = field(default_factory=list)
    cautions: list = field(default_factory=list)
    evidence_sentence: str | None = None
    evidence_aspect: str | None = None

    def as_text(self):
        """All reasons and cautions as one paragraph."""
        return " ".join(self.reasons + self.cautions)


# Helpers for aspect numbers

def typical_positive_shares(feature_table):
    """
    The positive share of each aspect across all products (all positive
    opinions divided by all opinions). Computed once by the Recommender and
    passed to explain_pick() so explanations can say "typical charger: 84%".
    """
    typical_shares = {}
    for aspect in ASPECT_NAMES:
        positive_total = feature_table[f"{aspect}_positive"].sum()
        opinion_total = positive_total + feature_table[f"{aspect}_negative"].sum()
        typical_shares[aspect] = positive_total / opinion_total if opinion_total else 0.5
    return typical_shares


def aspect_opinion_counts(product, aspect):
    """Return (positive, negative) verified opinion counts for one aspect."""
    return int(product[f"{aspect}_positive"]), int(product[f"{aspect}_negative"])


def describe_aspect(product, aspect, typical_shares):
    """
    One sentence about the review opinions on an aspect, or None when there
    are too few opinions to make a claim. With only one or two opinions the
    aspect score is mostly the smoothing average, so it is not a reason.
    """
    positive_count, negative_count = aspect_opinion_counts(product, aspect)
    opinion_count = positive_count + negative_count
    if opinion_count < config.MIN_OPINIONS_FOR_CLAIM:
        return None

    positive_share = positive_count / opinion_count
    aspect_label = config.COMPONENT_DISPLAY_NAMES[aspect]

    # When most opinions are negative, say "fewer complaints than usual"
    # instead of presenting the share as a plain positive.
    if positive_share < 0.5:
        return (f"Fewer {aspect_label} complaints than usual: {positive_share:.0%} of "
                f"{opinion_count} opinions are positive, against "
                f"{typical_shares[aspect]:.0%} for the typical charger.")
    return (f"{positive_share:.0%} of {opinion_count} {aspect_label} opinions are positive "
            f"(typical charger: {typical_shares[aspect]:.0%}).")


# One template per score component

def describe_component(component_name, product, request, need_matcher, typical_shares):
    """
    Return the reason sentence for one score component, or None when the
    component has nothing worth saying (for example an aspect nobody wrote
    about, or a need match with no shared words).
    """
    if component_name == "rating":
        return (f"Rated {product['average_rating']:.1f} stars from "
                f"{int(product['rating_count']):,} ratings.")

    if component_name == "price_value":
        amount_under_budget = request.budget - product["price"]
        return (f"${product['price']:.2f}, which is ${amount_under_budget:.2f} under "
                f"your ${request.budget:,.0f} budget.")

    if component_name == "wattage_fit":
        wattage = product["wattage"]
        if wattage != wattage:                      # NaN: wattage unknown
            return None
        if request.min_watts:
            return f"{wattage:.0f}W covers your {request.min_watts:.0f}W minimum."
        return f"{wattage:.0f}W output."

    if component_name == "need_match":
        shared_terms = need_matcher.shared_terms(request.need_text, product["parent_asin"])
        if not shared_terms:
            return None
        quoted_terms = ", ".join(f"\"{term}\"" for term in shared_terms)
        return f"The listing matches your request on {quoted_terms}."

    # Every other component is a review aspect.
    return describe_aspect(product, component_name, typical_shares)


def find_cautions(product, weights, typical_shares):
    """
    Warnings for the shopper:
        Aspects the shopper cares about (weight above 0) where this product
        has enough opinions and a negative share at least CAUTION_MARGIN
        above the typical charger's (and at least CAUTION_NEGATIVE_SHARE). Only the
        MAX_CAUTIONS_PER_PICK worst ones are shown, worst first.
        Products with very few written reviews.
    """
    aspect_warnings = []      # pairs of (how much worse than typical, sentence)
    for aspect in ASPECT_NAMES:
        if weights.get(aspect, 0) == 0:
            continue
        positive_count, negative_count = aspect_opinion_counts(product, aspect)
        opinion_count = positive_count + negative_count
        if opinion_count < config.MIN_OPINIONS_FOR_CLAIM:
            continue

        negative_share = negative_count / opinion_count
        typical_negative_share = 1 - typical_shares[aspect]
        clearly_worse_than_typical = negative_share >= typical_negative_share + config.CAUTION_MARGIN
        if clearly_worse_than_typical and negative_share >= config.CAUTION_NEGATIVE_SHARE:
            aspect_warnings.append((
                negative_share - typical_negative_share,
                f"Caution: {negative_share:.0%} of {opinion_count} "
                f"{config.COMPONENT_DISPLAY_NAMES[aspect]} opinions are negative "
                f"(typical: {typical_negative_share:.0%})."))

    aspect_warnings.sort(reverse=True)
    cautions = [sentence for _, sentence in aspect_warnings[:config.MAX_CAUTIONS_PER_PICK]]

    if product["review_count"] < config.FEW_REVIEWS_THRESHOLD:
        cautions.append(f"Only {int(product['review_count'])} written reviews, so the "
                        "review-based scores lean on the average.")
    return cautions


def find_evidence_sentence(product, weights, sentence_table):
    """
    Pick one real, positive, verified review sentence about the aspect that
    adds the most to this product's score. Among those sentences, the one
    most readers marked helpful wins, then the most positive one.

    The sentence must come from a 4 or 5 star review as well as being
    positive by VADER. VADER alone sometimes calls a complaint positive
    ("I love the look BUT it was super hot!"), and both signals agreeing
    removes most of those mistakes.

    Returns (sentence, aspect) or (None, None).
    """
    # Aspects ordered by their contribution to this product's utility.
    aspects_by_contribution = sorted(
        (aspect for aspect in ASPECT_NAMES if weights.get(aspect, 0) > 0),
        key=lambda aspect: product[f"contribution_{aspect}"], reverse=True)

    product_sentences = sentence_table[
        (sentence_table["parent_asin"] == product["parent_asin"])
        & sentence_table["verified_purchase"]
        & (sentence_table["sentiment"] == "positive")
        & (sentence_table["rating"] >= config.MIN_EVIDENCE_STAR_RATING)
        & (sentence_table["sentence"].str.len() <= config.MAX_EVIDENCE_SENTENCE_LENGTH)
    ]

    for aspect in aspects_by_contribution:
        aspect_sentences = product_sentences[
            product_sentences["aspects"].str.split(";").apply(lambda names: aspect in names)]
        if aspect_sentences.empty:
            continue
        best_sentence = aspect_sentences.sort_values(
            ["helpful_vote", "vader_compound"], ascending=False).iloc[0]
        return best_sentence["sentence"], aspect

    return None, None


def explain_pick(product, request, weights, sentence_table, need_matcher, typical_shares):
    """
    Build the Explanation for one scored product (one row of the ranked
    table from ranking.rank_by_utility()). typical_shares comes from
    typical_positive_shares().
    """
    # Components ordered from the largest contribution to the smallest.
    components_by_contribution = sorted(
        (name for name, weight in weights.items() if weight > 0),
        key=lambda name: product[f"contribution_{name}"], reverse=True)

    reasons = []
    for component_name in components_by_contribution:
        reason = describe_component(component_name, product, request, need_matcher,
                                    typical_shares)
        if reason:
            reasons.append(reason)
        if len(reasons) == REASONS_PER_PICK:
            break

    evidence_sentence, evidence_aspect = find_evidence_sentence(product, weights, sentence_table)
    return Explanation(reasons=reasons,
                       cautions=find_cautions(product, weights, typical_shares),
                       evidence_sentence=evidence_sentence,
                       evidence_aspect=evidence_aspect)
