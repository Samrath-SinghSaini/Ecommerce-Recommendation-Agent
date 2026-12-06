"""
need_match.py measures how well each product's text matches the shopper's
free-text need, using TF-IDF and cosine similarity (KAN-4 Step 19).

How it works, in plain words:
    TF-IDF turns every text into a list of word weights. A word gets a high
    weight when it is frequent in this text but rare across all products,
    so "macbook" or "travel" count for more than "charger", which every
    listing contains. Cosine similarity then measures how much two such
    lists overlap, from 0 (no shared words) to 1 (identical).

The matcher is fitted once on all 400 product documents; each request only
transforms the shopper's text, which takes milliseconds.
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import config


class NeedMatcher:
    """TF-IDF model of the product documents, fitted once and reused."""

    def __init__(self, feature_table):
        """Fit TF-IDF on the product_document column of the feature table."""
        self.product_ids = feature_table["parent_asin"].tolist()
        self.vectorizer = TfidfVectorizer(
            stop_words="english",       # ignore "the", "and", "for" ...
            ngram_range=(1, 2),         # single words and two-word phrases
            min_df=config.TFIDF_MIN_DOCUMENT_COUNT,
            sublinear_tf=True,          # a word said 10 times is not 10x as important
        )
        self.product_vectors = self.vectorizer.fit_transform(
            feature_table["product_document"].fillna(""))
        self.vocabulary = self.vectorizer.get_feature_names_out()

    def similarity_scores(self, need_text):
        """
        Return a pandas Series (indexed by parent_asin) with the cosine
        similarity between `need_text` and every product, from 0 to 1.
        An empty need gives 0 for every product.
        """
        if not need_text.strip():
            return pd.Series(0.0, index=self.product_ids)

        need_vector = self.vectorizer.transform([need_text])
        similarities = cosine_similarity(need_vector, self.product_vectors).ravel()
        return pd.Series(similarities, index=self.product_ids)

    def shared_terms(self, need_text, parent_asin, max_terms=3):
        """
        Return up to `max_terms` words or phrases that the need and the
        product share, strongest first. The explanations quote them, so the
        shopper can see WHY the text matched.
        """
        if not need_text.strip():
            return []

        need_vector = self.vectorizer.transform([need_text]).toarray().ravel()
        product_row = self.product_ids.index(parent_asin)
        product_vector = self.product_vectors[product_row].toarray().ravel()

        # A term contributes to the similarity only if both texts contain it.
        term_contributions = need_vector * product_vector
        strongest_first = np.argsort(term_contributions)[::-1]
        return [self.vocabulary[term_index] for term_index in strongest_first[:max_terms]
                if term_contributions[term_index] > 0]
