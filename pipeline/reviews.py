"""
reviews.py collects the reviews of our sampled products (KAN-4 Step 6).

How the functions in this file connect:

    collect_reviews(product_ids)
        uses data_source.stream_lines() to read the 23 GB review file once.
        For each line it calls read_parent_asin() to quickly check which
        product the review belongs to. Only reviews of our products are
        parsed and kept. Its output is passed to clean_reviews().

    clean_reviews(collected_reviews)
        Removes empty and duplicate reviews, tidies the text, and returns a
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
    key_position = line.find(PARENT_ASIN_KEY)
    if key_position == -1:
        return None

    # The id starts right after the key and ends at the next quote.
    id_start = key_position + len(PARENT_ASIN_KEY)
    id_end = line.find('"', id_start)
    return line[id_start:id_end]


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
    matching_reviews = []
    for raw_line in stream_lines(config.REVIEWS_URL, max_lines=max_lines):
        # Skip reviews of products that are not in our sample.
        if read_parent_asin(raw_line) not in product_ids:
            continue

        # Parse the full JSON only for the reviews we keep.
        review = json.loads(raw_line)
        matching_reviews.append({
            "parent_asin": review["parent_asin"],
            "rating": review.get("rating"),                    # 1-5 stars
            "text": review.get("text"),
            "helpful_vote": review.get("helpful_vote", 0),
            "verified_purchase": review.get("verified_purchase", False),
        })

    print(f"  Step 6: found {len(matching_reviews):,} reviews for our "
          f"{len(product_ids):,} products")
    return matching_reviews


def clean_reviews(collected_reviews):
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
    review_table = pd.DataFrame(collected_reviews)
    count_before_cleaning = len(review_table)

    # Replace HTML line breaks with spaces and trim the text.
    review_table["text"] = (review_table["text"].fillna("")
                            .str.replace(r"<br\s*/?>", " ", regex=True)
                            .str.strip())

    # Drop reviews that have no text left.
    review_table = review_table[review_table["text"] != ""]
    count_after_empty_removed = len(review_table)

    # Drop the same text posted twice for the same product.
    review_table = review_table.drop_duplicates(subset=["parent_asin", "text"])
    count_after_duplicates_removed = len(review_table)

    # Number the reviews 0, 1, 2, ... in a new first column.
    review_table = review_table.sort_values("parent_asin").reset_index(drop=True)
    review_table.insert(0, "review_id", range(len(review_table)))

    empty_removed = count_before_cleaning - count_after_empty_removed
    duplicates_removed = count_after_empty_removed - count_after_duplicates_removed
    print(f"  removed {empty_removed:,} empty and {duplicates_removed:,} duplicate "
          f"reviews, {len(review_table):,} left")
    return review_table
