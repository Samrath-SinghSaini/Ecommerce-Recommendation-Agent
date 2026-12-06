"""
features.py turns the scored sentences and the product table into the final
feature table, one row per product (KAN-4 Steps 13, 14 and 15).

How the functions in this file connect:

    add_aspect_scores(product_table, sentence_table)
        Step 13. For every product and aspect, counts positive, negative and
        neutral sentences from verified-purchase reviews and computes a
        smoothed positive share.

    add_bayesian_rating(product_table)
        Step 14. Pulls the average rating of thinly rated products toward
        the overall average.

    add_review_counts(product_table, review_table)
        How many written reviews each product has, so explanations can warn
        about thin evidence.

    add_product_documents(product_table)
        Step 15. Joins title, features and description into one text per
        product for the TF-IDF need matching in Phase 3.

build_features.py calls these in order and saves the result to
config.FEATURES_FILE, which every Phase 3 step reads.
"""

import pandas as pd

import config


ASPECT_NAMES = list(config.ASPECT_KEYWORDS)
SENTIMENT_LABELS = ["positive", "negative", "neutral"]


# Step 13: smoothed aspect scores

def count_aspect_sentiment(sentence_table):
    """
    Count positive, negative and neutral sentences per product and aspect,
    using verified-purchase reviews only (to limit fake reviews).

    Output: DataFrame indexed by parent_asin with one column per aspect and
    label, named like "speed_positive" or "heat_safety_negative".
    """
    verified_sentences = sentence_table[sentence_table["verified_purchase"]]

    # A sentence tagged "speed;heat_safety" becomes two rows, one per aspect.
    one_row_per_aspect = verified_sentences.assign(
        aspect=verified_sentences["aspects"].str.split(";")).explode("aspect")

    # Rows are products, columns are (aspect, label) pairs, values are counts.
    sentiment_counts = (one_row_per_aspect
                        .groupby(["parent_asin", "aspect", "sentiment"])
                        .size()
                        .unstack(["aspect", "sentiment"], fill_value=0))

    # Make sure every aspect and label exists, even if nobody mentioned it.
    every_combination = pd.MultiIndex.from_product([ASPECT_NAMES, SENTIMENT_LABELS])
    sentiment_counts = sentiment_counts.reindex(columns=every_combination, fill_value=0)

    sentiment_counts.columns = [f"{aspect}_{label}" for aspect, label in sentiment_counts.columns]
    return sentiment_counts


def add_aspect_scores(product_table, sentence_table):
    """
    Add, for every aspect, the columns <aspect>_positive, <aspect>_negative,
    <aspect>_neutral, <aspect>_mentions and <aspect>_score.

    The score is a smoothed positive share of the opinion sentences
    (positive and negative; neutral sentences express no opinion):

        score = (positive + prior_strength * average_share)
                / (positive + negative + prior_strength)

    where average_share is the positive share of that aspect across all
    products. A product with no opinions gets exactly the average; one with
    hundreds of opinions gets almost exactly its own share. The raw counts
    are kept because the explanations quote them ("91% of 140 mentions").
    """
    sentiment_counts = count_aspect_sentiment(sentence_table)
    product_table = product_table.merge(sentiment_counts, how="left",
                                        left_on="parent_asin", right_index=True)

    prior_strength = config.ASPECT_PRIOR_STRENGTH
    print(f"  Step 13: aspect scores (verified reviews, prior strength {prior_strength})")

    for aspect in ASPECT_NAMES:
        positive_column = f"{aspect}_positive"
        negative_column = f"{aspect}_negative"
        neutral_column = f"{aspect}_neutral"

        # Products with no tagged sentences at all have empty counts; make them 0.
        for count_column in (positive_column, negative_column, neutral_column):
            product_table[count_column] = product_table[count_column].fillna(0).astype(int)

        positive_count = product_table[positive_column]
        negative_count = product_table[negative_column]
        product_table[f"{aspect}_mentions"] = (positive_count + negative_count
                                               + product_table[neutral_column])

        # The average positive share of this aspect across all products.
        total_opinions = positive_count.sum() + negative_count.sum()
        average_share = positive_count.sum() / total_opinions if total_opinions else 0.5

        product_table[f"{aspect}_score"] = (
            (positive_count + prior_strength * average_share)
            / (positive_count + negative_count + prior_strength)
        ).round(4)

        products_with_opinions = int(((positive_count + negative_count) > 0).sum())
        print(f"    {aspect:<17} average positive share {average_share:.2f}, "
              f"{products_with_opinions} products have opinions")

    return product_table


# Step 14: Bayesian rating

def add_bayesian_rating(product_table):
    """
    Add the column bayesian_rating:

        bayesian_rating = (rating_count * average_rating
                           + prior_strength * overall_average)
                          / (rating_count + prior_strength)

    A product with 4.9 stars from 20 ratings is pulled further toward the
    overall average than one with 4.5 stars from 3,000 ratings, so thinly
    rated products cannot top the list on a handful of ratings.
    """
    product_table = product_table.copy()
    prior_strength = config.RATING_PRIOR_STRENGTH

    # The overall average weights every star rating equally, not every product.
    overall_average = ((product_table["average_rating"] * product_table["rating_count"]).sum()
                       / product_table["rating_count"].sum())

    product_table["bayesian_rating"] = (
        (product_table["rating_count"] * product_table["average_rating"]
         + prior_strength * overall_average)
        / (product_table["rating_count"] + prior_strength)
    ).round(4)

    print(f"  Step 14: Bayesian rating (overall average {overall_average:.2f}, "
          f"prior strength {prior_strength}); range "
          f"{product_table['bayesian_rating'].min():.2f} to {product_table['bayesian_rating'].max():.2f}")
    return product_table


# Written review counts (used to flag thin evidence)

def add_review_counts(product_table, review_table):
    """Add review_count (written reviews we have) and verified_review_count."""
    reviews_per_product = review_table.groupby("parent_asin").agg(
        review_count=("review_id", "size"),
        verified_review_count=("verified_purchase", "sum"),
    )
    product_table = product_table.merge(reviews_per_product, how="left",
                                        left_on="parent_asin", right_index=True)
    for count_column in ("review_count", "verified_review_count"):
        product_table[count_column] = product_table[count_column].fillna(0).astype(int)
    return product_table


# Step 15: one text document per product

def add_product_documents(product_table):
    """
    Add the column product_document: the title, feature bullets and
    description joined into one text, for TF-IDF need matching (Step 19).
    """
    product_table = product_table.copy()
    title_text = product_table["title"].fillna("")
    # Feature bullets were joined with " | " in Phase 1; turn them into sentences.
    features_text = product_table["features"].fillna("").str.replace(" | ", ". ", regex=False)
    description_text = product_table["description"].fillna("")

    product_table["product_document"] = (title_text + ". " + features_text + ". "
                                         + description_text).str.strip(". ")

    median_words = product_table["product_document"].str.split().str.len().median()
    print(f"  Step 15: product documents built (median {median_words:.0f} words)")
    return product_table
