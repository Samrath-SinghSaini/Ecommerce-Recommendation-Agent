"""
build_features.py runs the review-mining stage: it extracts product
attributes and turns the reviews into per-product aspect scores.

It reads the two data-stage files (products.csv and reviews.csv) and writes:

    data/processed/review_sentences.csv  every aspect-tagged review sentence
                                         with its VADER score and label
    data/processed/features.csv          one row per product: specifications,
                                         Bayesian rating, aspect scores and
                                         counts, and the product text document

plus report files in the reports folder (attribute coverage, aspect counts,
the VADER check and the optional filter spot-check sheet).

    python build_features.py

Flow:

    attributes.add_attributes()               attributes
    attributes.measure_attribute_coverage()   attributes report
    attributes.write_filter_spot_check()      filter spot check (optional)
    sentences.split_and_tag_reviews()         aspect tagging
    sentiment.score_sentences()               sentiment
    sentiment.check_against_star_ratings()    sentiment check
    features.add_aspect_scores()              aspect scores
    features.add_bayesian_rating()            Bayesian rating
    features.add_product_documents()          product documents
    then saves features.csv
"""

import sys

import pandas as pd

import config
from pipeline import attributes, features, sentences, sentiment


def build_features():
    """Build review_sentences.csv and features.csv from products.csv and reviews.csv."""
    print("\n=== Building features (review mining) ===")

    # This stage needs both outputs of build_dataset.py.
    for required_file in (config.PRODUCTS_FILE, config.REVIEWS_FILE):
        if not required_file.exists():
            sys.exit(f"{required_file.name} not found: run `python build_dataset.py` first.")

    product_table = pd.read_csv(config.PRODUCTS_FILE)
    review_table = pd.read_csv(config.REVIEWS_FILE)

    # Specifications from the listing text.
    product_table = attributes.add_attributes(product_table)
    attributes.measure_attribute_coverage(product_table)
    attributes.write_filter_spot_check(product_table)

    # Review sentences, aspects and sentiment.
    sentence_table = sentences.split_and_tag_reviews(review_table)
    sentences.summarise_aspects(sentence_table)
    sentence_table = sentiment.score_sentences(sentence_table)
    sentiment.check_against_star_ratings(sentence_table)

    sentence_table.to_csv(config.REVIEW_SENTENCES_FILE, index=False)
    print(f"  Saved {len(sentence_table):,} sentences to {config.REVIEW_SENTENCES_FILE}")

    # One row of features per product.
    product_table = features.add_aspect_scores(product_table, sentence_table)
    product_table = features.add_bayesian_rating(product_table)
    product_table = features.add_review_counts(product_table, review_table)
    product_table = features.add_product_documents(product_table)

    product_table.to_csv(config.FEATURES_FILE, index=False)
    print(f"  Saved {len(product_table):,} products with "
          f"{len(product_table.columns)} columns to {config.FEATURES_FILE}")


if __name__ == "__main__":
    build_features()
