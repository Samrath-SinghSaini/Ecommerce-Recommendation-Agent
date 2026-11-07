"""
reviews.py - collects the reviews of our sampled products (ticket step 6).

How the functions in this file connect:

    collect_reviews(product_ids)
        uses data_source.stream_lines() to read the 23 GB review file once.
        For each line it calls read_parent_asin() to quickly check which
        product the review belongs to. Only reviews of our products are
        parsed and kept.
              |
              v
    clean_reviews(reviews)
        removes empty and duplicate reviews, tidies the text, and returns a
        DataFrame ready to save.

build_dataset.py calls collect_reviews() and then clean_reviews().
The product ids come from the products table built by products.py.
"""

import json

import pandas as pd

import config
from pipeline.data_source import stream_lines

# Every review line contains this text, followed by the product id.
PARENT_ASIN_KEY = '"parent_asin": "'


def read_parent_asin(line):
    """
    Pull the product id out of one raw review line WITHOUT parsing the JSON.

    The review file has ~44 million lines and we only want a tiny fraction
    of them. Fully parsing every line with json.loads() would take a long
    time, so we just find the text  "parent_asin": "XXXX"  and slice out
    the id. Only the lines we keep get parsed properly afterwards.

    Returns the id as a string, or None if the key is not in the line.
    Called by collect_reviews() for every line.
    """
    start = line.find(PARENT_ASIN_KEY)
    if start == -1:
        return None
    start += len(PARENT_ASIN_KEY)
    end = line.find('"', start)          # the id ends at the next quote
    return line[start:end]


def collect_reviews(product_ids, max_lines=None):
    """
    Step 6 (part 1). Stream the whole review file once and keep only reviews
    whose parent_asin is in `product_ids`.

    Input : product_ids - a set of parent_asin strings (from products.csv).
            A set is used because checking `x in some_set` is very fast.
    Output: list of review dicts with only the fields we need.

    Privacy: we deliberately do NOT keep user_id or any other reviewer
    information (see the "Privacy" section of the ticket).
    """
    kept = []
    for line in stream_lines(config.REVIEWS_URL, max_lines=max_lines):
        if read_parent_asin(line) not in product_ids:
            continue

        review = json.loads(line)
        kept.append({
            "parent_asin": review["parent_asin"],
            "rating": review.get("rating"),                    # 1-5 stars
            "text": review.get("text"),
            "helpful_vote": review.get("helpful_vote", 0),
            "verified_purchase": review.get("verified_purchase", False),
        })

    print(f"  Step 6: found {len(kept):,} reviews for our {len(product_ids):,} products")
    return kept


def clean_reviews(reviews):
    """
    Step 6 (part 2). Turn the collected reviews into a clean DataFrame.

    - Replace HTML line breaks ("<br />") that appear in the text with spaces.
    - Drop reviews with empty text.
    - Drop duplicates: the same text posted twice for the same product.
    - Give every review a simple numeric review_id so later steps
      (sentence splitting, labelling) can point back to it.

    Input : list of review dicts (from collect_reviews()).
    Output: DataFrame, one row per review.
    """
    table = pd.DataFrame(reviews)
    before = len(table)

    table["text"] = (table["text"].fillna("")
                     .str.replace(r"<br\s*/?>", " ", regex=True)
                     .str.strip())
    table = table[table["text"] != ""]
    after_empty = len(table)

    table = table.drop_duplicates(subset=["parent_asin", "text"])
    after_dupes = len(table)

    table = table.sort_values("parent_asin").reset_index(drop=True)
    table.insert(0, "review_id", range(len(table)))  # first column: 0, 1, 2, ...

    print(f"          removed {before - after_empty:,} empty and "
          f"{after_empty - after_dupes:,} duplicate reviews -> {len(table):,} left")
    return table
