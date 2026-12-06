"""
recommender.py puts the online steps together. It is the one entry point the
app and the evaluation need:

    recommender = Recommender.from_files()      load the data once
    result = recommender.recommend(request)     answer one ShopperRequest

What recommend() does, in order:
    1. hard_filter.apply_hard_filters()     Step 17
    2. need_match.similarity_scores()       Step 19
    3. scoring.score_products()             Step 18
    4. ranking.rank_by_utility()            Step 20 (the agent)
    5. ranking.rank_by_star_rating()        Step 21 (the baseline)
    6. explanations.explain_pick()          Step 22, for every agent pick
"""

from dataclasses import dataclass

import pandas as pd

import config
from agent import explanations, hard_filter, ranking, scoring
from agent.need_match import NeedMatcher


@dataclass
class RecommendationResult:
    """Everything the app shows for one request."""
    filter_result: object        # hard_filter.FilterResult
    agent_picks: object          # DataFrame, ranked by utility
    baseline_picks: object       # DataFrame, ranked by star rating
    explanations: dict           # parent_asin -> explanations.Explanation
    weights: dict                # the normalised weights that were used


class Recommender:
    """Holds the loaded data and answers shopper requests."""

    def __init__(self, feature_table, sentence_table):
        # The rating and aspect percentiles do not depend on the request,
        # so they are computed once here.
        self.feature_table = scoring.add_percentile_components(feature_table)
        self.sentence_table = sentence_table
        self.need_matcher = NeedMatcher(self.feature_table)
        # The typical positive share of each aspect, quoted in explanations.
        self.typical_shares = explanations.typical_positive_shares(self.feature_table)

    @classmethod
    def from_files(cls):
        """Load features.csv and review_sentences.csv built by Phase 2."""
        feature_table = pd.read_csv(config.FEATURES_FILE)
        # keep_default_na=False stops sentences such as "NA" becoming empty.
        sentence_table = pd.read_csv(config.REVIEW_SENTENCES_FILE, keep_default_na=False)
        sentence_table["verified_purchase"] = sentence_table["verified_purchase"].astype(str) == "True"
        sentence_table["helpful_vote"] = pd.to_numeric(sentence_table["helpful_vote"])
        sentence_table["vader_compound"] = pd.to_numeric(sentence_table["vader_compound"])
        return cls(feature_table, sentence_table)

    def recommend(self, request):
        """Answer one ShopperRequest with a RecommendationResult."""
        top_n = max(1, min(request.top_n, config.MAX_TOP_N))
        weights = request.normalised_weights()

        # Step 17: hard constraints.
        filter_result = hard_filter.apply_hard_filters(self.feature_table, request)
        candidate_products = filter_result.surviving_products

        # Steps 18 to 20: score and rank the products that are left.
        need_similarities = self.need_matcher.similarity_scores(request.need_text)
        scored_products = scoring.score_products(candidate_products, request, need_similarities)
        agent_picks = ranking.rank_by_utility(scored_products, top_n)

        # Step 21: the baseline sees exactly the same filtered products.
        baseline_picks = ranking.rank_by_star_rating(scored_products, top_n)

        # Step 22: one explanation per agent pick.
        pick_explanations = {
            product["parent_asin"]: explanations.explain_pick(
                product, request, weights, self.sentence_table, self.need_matcher,
                self.typical_shares)
            for _, product in agent_picks.iterrows()
        }

        return RecommendationResult(filter_result, agent_picks, baseline_picks,
                                    pick_explanations, weights)
