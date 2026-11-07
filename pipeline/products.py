"""
products.py - builds the product table .

How the functions in this file connect - program flow :

    download_charger_candidates()     
        uses data_source.stream_lines() to read the 5 GB product file and
        saves every listing whose title says "charger" to a small local file.

    load_candidates()                  reads that small file back into a list

    filter_wall_usbc_chargers()       
        calls classify_title() on every title -> keep or drop (with reason)
      
    keep_usable_listings()       
        calls parse_price() on every listing, keeps price + >= 20 ratings.
     
    sample_products()              
             
    add_synthetic_delivery_days()  
build_dataset.py calls these functions in this order. Each one takes the
output of the previous one as its input.
"""

import json
import re

import numpy as np
import pandas as pd

import config
from pipeline.data_source import stream_lines


# - download

def download_charger_candidates(max_lines=None):
    """
    Read the full Electronics product file once and save every listing whose
    title contains the word "charger" to config.CANDIDATES_FILE.

   FILTERS may need tuning so we look at the results,
        change a rule, and run it again. Streaming 5 GB every time would be
        slow, so we keep a small local copy (a few MB) to tune on.

    Returns the number of candidate listings saved.
    """
    config.INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    saved = 0

    with open(config.CANDIDATES_FILE, "w", encoding="utf-8") as out_file:
        for line in stream_lines(config.PRODUCTS_URL, max_lines=max_lines):
            # Cheap text check first: only parse the JSON if the word
            # "charger" appears somewhere in the line. Parsing JSON for all
            # ~1.6 million products would be much slower.
            if config.REQUIRED_WORD not in line.lower():
                continue

            product = json.loads(line)
            title = product.get("title") or ""
            if config.REQUIRED_WORD in title.lower():
                out_file.write(line + "\n")
                saved += 1

    print(f"  saved {saved:,} 'charger' listings to {config.CANDIDATES_FILE}")
    return saved


def load_candidates():
    """Read the candidate file written by download_charger_candidates()
    and return it as a list of dictionaries (one dict per product)."""
    with open(config.CANDIDATES_FILE, encoding="utf-8") as in_file:
        return [json.loads(line) for line in in_file]


# filter to wall USB-C chargers

def classify_title(title):
    """
    Decide whether one product title is a wall USB-C charger.

    Returns a pair (keep, reason):
        keep   -> True or False
        reason -> short text explaining the decision. The reason is saved in
                  the eyeball files so you can see WHY a title was dropped,
                  which makes tuning the rules in config.py much easier.

    Called by filter_wall_usbc_chargers() once per product.
    """
    text = title.lower()

    # Rule 1: must say "charger".
    if config.REQUIRED_WORD not in text:
        return False, "no 'charger'"

    # Rule 2: must mention USB-C, PD or GaN (any one pattern is enough).
    if not any(re.search(pattern, text) for pattern in config.USB_C_PATTERNS):
        return False, "no USB-C/PD/GaN"

    # Rule 3: must not be a car / wireless / power-bank product.
    for phrase in config.EXCLUDE_PHRASES:
        if phrase in text:
            return False, f"excluded: '{phrase}'"

    # Rule 4: cable-only products. Mentions a cable, but no wall-charger word.
    mentions_cable = any(word in text for word in config.CABLE_WORDS)
    mentions_wall = any(word in text for word in config.WALL_WORDS)
    if mentions_cable and not mentions_wall:
        return False, "looks like a cable only"

    # Rule 5: the title calls the product a "charging cable" or similar.
    # Then only a strong wall-charger word (wall, block, plug...) can save it.
    is_cable_product = any(phrase in text for phrase in config.CABLE_PRODUCT_PHRASES)
    has_strong_wall = any(word in text for word in config.STRONG_WALL_WORDS)
    if is_cable_product and not has_strong_wall:
        return False, "described as a charging cable"

    return True, "kept"


def filter_wall_usbc_chargers(candidates):
    """
     Run classify_title() on every candidate.

    Input : list of product dicts (from load_candidates()).
    Output: list of the product dicts that were kept.

    Side effect: writes 50 random kept titles and 50 random dropped titles
    (with the drop reason) to the reports folder for a human to check.
    """
    kept, dropped = [], []
    for product in candidates:
        keep, reason = classify_title(product.get("title") or "")
        row = {"parent_asin": product["parent_asin"],
               "title": product.get("title"),
               "reason": reason}
        if keep:
            kept.append(product)
        else:
            dropped.append(row)

    print(f" kept {len(kept):,} wall USB-C chargers, dropped {len(dropped):,}")

    # Save the eyeball samples. random_state=config.SEED makes the same 50
    # titles appear every time, so the team can discuss the same examples.
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    kept_rows = pd.DataFrame([{"parent_asin": p["parent_asin"], "title": p.get("title")}
                              for p in kept])
    dropped_rows = pd.DataFrame(dropped)
    kept_rows.sample(n=min(50, len(kept_rows)), random_state=config.SEED) \
             .to_csv(config.KEPT_SAMPLE_FILE, index=False)
    dropped_rows.sample(n=min(50, len(dropped_rows)), random_state=config.SEED) \
                .to_csv(config.DROPPED_SAMPLE_FILE, index=False)
    print(f"          eyeball files: {config.KEPT_SAMPLE_FILE.name}, {config.DROPPED_SAMPLE_FILE.name}")

    return kept


# keep usable listings

def parse_price(raw_price):
    """
    Turn the dataset's price value into a float, or None if there is no
    usable price.

    In the raw data, price is sometimes a number (19.99), sometimes None,
    and sometimes text such as "None", "$19.99" or "from 12.99".
    Called by keep_usable_listings() for every product.
    """
    if raw_price is None:
        return None
    if isinstance(raw_price, (int, float)):
        return float(raw_price) if raw_price > 0 else None

    # It is text: find the first number in it, e.g. "$1,019.99" -> 1019.99
    match = re.search(r"\d[\d,]*\.?\d*", str(raw_price))
    if match is None:
        return None
    value = float(match.group().replace(",", ""))
    return value if value > 0 else None


def keep_usable_listings(products):
    """
     Keep products that have a price and at least config.MIN_RATINGS
    ratings, and convert them into a tidy pandas DataFrame.

    Note: the dataset gives `rating_number` (how many star ratings the
    listing has). We use it as the "number of reviews" from the ticket.

    Input : list of product dicts (from filter_wall_usbc_chargers()).
    Output: DataFrame, one row per product, only the columns we need.
    """
    rows = []
    for product in products:
        price = parse_price(product.get("price"))
        rating_count = product.get("rating_number") or 0
        if price is None or rating_count < config.MIN_RATINGS:
            continue

        rows.append({
            "parent_asin": product["parent_asin"],     # product id; joins to reviews
            "title": product.get("title"),
            "store": product.get("store"),             # brand / seller name
            "price": price,
            "average_rating": product.get("average_rating"),
            "rating_count": rating_count,
            # features and description are lists of strings in the raw data.
            # Join them into one string so they fit in a CSV cell.
            # " | " separates feature bullets so they can be split again later.
            "features": " | ".join(product.get("features") or []),
            "description": " ".join(product.get("description") or []),
        })

    table = pd.DataFrame(rows)
    # The same product can appear twice in the raw file; keep one copy.
    table = table.drop_duplicates(subset="parent_asin").reset_index(drop=True)
    print(f"  {len(table):,} listings have a price and >= {config.MIN_RATINGS} ratings")
    return table


#  sample

def sample_products(table):
    """
     Randomly pick config.SAMPLE_SIZE products using the fixed seed.
    If there are fewer products than that, keep all of them.

    Input/Output: DataFrame (from keep_usable_listings()).
    """
    n = min(config.SAMPLE_SIZE, len(table))
    sample = table.sample(n=n, random_state=config.SEED)
    # Sort by id so the file order does not depend on the random draw.
    sample = sample.sort_values("parent_asin").reset_index(drop=True)
    print(f"  sampled {len(sample):,} products (seed {config.SEED})")
    return sample


#  synthetic delivery time

def add_synthetic_delivery_days(table):
    """
     Add a made-up delivery time (1-7 days) to every product.

    The public dataset has NO delivery information. This column exists only
    to demonstrate the delivery-time filter in the app. The column name ends
    in "_synthetic" so nobody mistakes it for real data, and the app must
    also say it is synthetic.

    Input/Output: DataFrame (from sample_products()).
    """
    # A random number generator with our fixed seed -> same values every run.
    rng = np.random.default_rng(config.SEED)
    table = table.copy()
    # integers(low, high) excludes `high`, so add 1 to include 7.
    table["delivery_days_synthetic"] = rng.integers(
        config.DELIVERY_MIN_DAYS, config.DELIVERY_MAX_DAYS + 1, size=len(table)
    )
    print("   added delivery_days_synthetic (random 1-7, NOT real data)")
    return table
