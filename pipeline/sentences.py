"""
sentences.py splits reviews into sentences and tags each sentence with the
product aspects it talks about, using keyword lists.

How the functions in this file connect:

    tag_aspects(sentence)
        Returns the aspects one sentence mentions, using the keyword lists
        in config.ASPECT_KEYWORDS. A sentence may carry several aspects.

    split_and_tag_reviews(review_table)
        Splits every review into sentences with NLTK, calls tag_aspects()
        on each one, and keeps only sentences that mention at least one
        aspect. Each kept sentence remembers which review and product it
        came from, plus the review's star rating and verified flag, because
        the sentiment check and the aspect scores need them.

build_features.py calls split_and_tag_reviews(); the result goes to
sentiment.py for scoring.
"""

import re

import nltk
import pandas as pd
from nltk.tokenize import sent_tokenize

import config


# Compile every aspect's keyword patterns once, so they are not rebuilt for
# each of the tens of thousands of sentences. Each aspect gets a single
# combined pattern: "keyword one OR keyword two OR ...".
ASPECT_PATTERNS = {
    aspect_name: re.compile("|".join(keyword_patterns))
    for aspect_name, keyword_patterns in config.ASPECT_KEYWORDS.items()
}

# Sentences shorter than this many characters ("Great!", "5 stars") carry
# no aspect information worth scoring.
MIN_SENTENCE_LENGTH = 8


def make_sure_sentence_splitter_is_available():
    """Download NLTK's sentence splitter model the first time it is needed.
    It is a small file and is saved in the user's NLTK data folder."""
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)


def tag_aspects(sentence):
    """Return the list of aspect names that `sentence` mentions (it may be
    empty). Matching is done on the lower-cased sentence."""
    lowercase_sentence = sentence.lower()
    return [aspect_name for aspect_name, aspect_pattern in ASPECT_PATTERNS.items()
            if aspect_pattern.search(lowercase_sentence)]


def split_and_tag_reviews(review_table):
    """
    Turn the review table into a table of aspect-tagged sentences.

    Input:  the review table from reviews.csv.
    Output: DataFrame with one row per tagged sentence and the columns
            sentence_id, review_id, parent_asin, rating, verified_purchase,
            helpful_vote, sentence, aspects.
            The aspects column holds the aspect names joined by ";" so it
            fits in one CSV cell, for example "speed;heat_safety".
    """
    make_sure_sentence_splitter_is_available()

    tagged_rows = []
    total_sentence_count = 0

    # A dozen reviews just say "NA" or "None", which pandas reads back as
    # missing values. Treat them as empty text so they produce no sentences.
    review_table = review_table.assign(text=review_table["text"].fillna(""))

    for review in review_table.itertuples(index=False):
        for sentence in sent_tokenize(review.text):
            total_sentence_count += 1
            sentence = sentence.strip()
            if len(sentence) < MIN_SENTENCE_LENGTH:
                continue

            sentence_aspects = tag_aspects(sentence)
            if not sentence_aspects:
                continue

            tagged_rows.append({
                "review_id": review.review_id,
                "parent_asin": review.parent_asin,
                "rating": review.rating,
                "verified_purchase": review.verified_purchase,
                "helpful_vote": review.helpful_vote,
                "sentence": sentence,
                "aspects": ";".join(sentence_aspects),
            })

    sentence_table = pd.DataFrame(tagged_rows)
    sentence_table.insert(0, "sentence_id", range(len(sentence_table)))

    print(f"  Aspect tagging: split {len(review_table):,} reviews into "
          f"{total_sentence_count:,} sentences; {len(sentence_table):,} mention an aspect")
    return sentence_table


def summarise_aspects(sentence_table):
    """
    Count how many tagged sentences mention each aspect, save the counts to
    config.ASPECT_SUMMARY_FILE and print them. A sentence with two aspects
    counts once for each.
    """
    aspect_lists = sentence_table["aspects"].str.split(";")
    aspect_counts = aspect_lists.explode().value_counts()

    summary_table = pd.DataFrame({
        "aspect": aspect_counts.index,
        "sentences": aspect_counts.values,
        "products_with_mentions": [
            sentence_table.loc[aspect_lists.apply(lambda names: aspect in names),
                               "parent_asin"].nunique()
            for aspect in aspect_counts.index
        ],
    })
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_table.to_csv(config.ASPECT_SUMMARY_FILE, index=False)

    print("  Aspect tagging: sentences per aspect")
    for row in summary_table.itertuples(index=False):
        print(f"    {row.aspect:<17} {row.sentences:>6,} sentences, "
              f"{row.products_with_mentions} products")
    return summary_table
