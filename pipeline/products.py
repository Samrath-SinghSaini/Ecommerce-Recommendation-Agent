"""
products.py builds the product table (KAN-4 Phase 1, Steps 2, 3, 4, 5 and 7).

How the functions in this file connect, in the order build_dataset.py
calls them. Each function takes the output of the previous one as input.

    download_charger_candidates()
        Uses data_source.stream_lines() to read the 5 GB product file and
        saves every listing whose title says "charger" to a small local file.

    load_candidates()
        Reads that small local file back into a list of product dicts.

    filter_wall_usbc_chargers()
        Calls classify_title() on every title and keeps the wall USB-C
        chargers. Also writes 50 kept and 50 dropped titles for a human check.

    keep_usable_listings()
        Calls parse_price() on every listing and keeps products that have a
        price and at least 20 ratings. Returns a pandas DataFrame.

    sample_products()
        Picks 400 products at random, using the fixed seed.

    add_synthetic_delivery_days()
        Adds a random 1 to 7 day delivery time (synthetic, not real data).
"""

import json
import re

import numpy as np
import pandas as pd

import config
from pipeline.data_source import stream_lines


# Step 2: download the "charger" listings once and cache them locally

def download_charger_candidates(max_lines=None):
    """
    Read the full Electronics product file once and save every listing whose
    title contains the word "charger" to config.CANDIDATES_FILE.

    Why keep a local copy? The filter rules in config.py needed several
    rounds of tuning. Streaming 5 GB for every round would be slow, so we
    keep this much smaller file to tune on.

    Returns the number of candidate listings saved.
    """
    config.INTERIM_DIR.mkdir(parents=True, exist_ok=True)

    # We write to a temporary file first and only rename it at the very end.
    # If the download breaks halfway, the half-written temporary file is left
    # behind, and the next run will not mistake it for a complete cache.
    temporary_file = config.CANDIDATES_FILE.with_suffix(".partial")
    saved_listing_count = 0

    with open(temporary_file, "w", encoding="utf-8") as candidates_output:
        for raw_line in stream_lines(config.PRODUCTS_URL, max_lines=max_lines):
            # Cheap text check first: only parse the JSON if the word
            # "charger" appears somewhere in the line. Parsing JSON for all
            # 1.6 million products would be much slower.
            if config.REQUIRED_WORD not in raw_line.lower():
                continue

            # The word may appear in the description only, so check the title.
            product = json.loads(raw_line)
            product_title = product.get("title") or ""
            if config.REQUIRED_WORD in product_title.lower():
                candidates_output.write(raw_line + "\n")
                saved_listing_count += 1

    # The download finished, so the cache is complete and safe to use.
    temporary_file.replace(config.CANDIDATES_FILE)

    print(f"  saved {saved_listing_count:,} 'charger' listings to {config.CANDIDATES_FILE}")
    return saved_listing_count


def load_candidates():
    """Read the file written by download_charger_candidates() and return it
    as a list of dictionaries, one dictionary per product."""
    with open(config.CANDIDATES_FILE, encoding="utf-8") as candidates_input:
        return [json.loads(raw_line) for raw_line in candidates_input]


# Step 3: keep only wall USB-C chargers

def classify_title(title):
    """
    Decide whether one product title is a wall USB-C charger.

    Returns a pair (keep, reason):
        keep    True or False.
        reason  A short explanation of the decision. It is saved in the
                eyeball files so you can see WHY a title was dropped, which
                makes tuning the rules in config.py much easier.

    Called by filter_wall_usbc_chargers() once per product.
    """
    lowercase_title = title.lower()

    # Rule 1: the title must say "charger".
    if config.REQUIRED_WORD not in lowercase_title:
        return False, "no 'charger'"

    # Rule 2: the title must mention USB-C, PD or GaN (one pattern is enough).
    mentions_usb_c = any(re.search(pattern, lowercase_title)
                         for pattern in config.USB_C_PATTERNS)
    if not mentions_usb_c:
        return False, "no USB-C/PD/GaN"

    # Rule 3: the title must not describe a car, wireless, power bank or
    # other excluded product type.
    for excluded_phrase in config.EXCLUDE_PHRASES:
        if excluded_phrase in lowercase_title:
            return False, f"excluded: '{excluded_phrase}'"

    # Rule 4: cable-only products mention a cable but no wall-charger word.
    mentions_cable = any(word in lowercase_title for word in config.CABLE_WORDS)
    mentions_wall_charger = any(word in lowercase_title for word in config.WALL_WORDS)
    if mentions_cable and not mentions_wall_charger:
        return False, "looks like a cable only"

    # Rule 5: the title calls the product a "charging cable" or similar.
    # Then only a strong wall-charger word (wall, block, plug...) can save it.
    described_as_cable = any(phrase in lowercase_title
                             for phrase in config.CABLE_PRODUCT_PHRASES)
    has_strong_wall_word = any(word in lowercase_title
                               for word in config.STRONG_WALL_WORDS)
    if described_as_cable and not has_strong_wall_word:
        return False, "described as a charging cable"

    return True, "kept"


def filter_wall_usbc_chargers(candidate_products):
    """
    Run classify_title() on every candidate product.

    Input:  list of product dicts (from load_candidates()).
    Output: list of the product dicts that were kept.

    Side effect: writes 50 random kept titles and 50 random dropped titles
    (with the reason for dropping) to the reports folder for a human to check.
    """
    kept_products = []
    dropped_rows = []

    for product in candidate_products:
        should_keep, reason = classify_title(product.get("title") or "")
        if should_keep:
            kept_products.append(product)
        else:
            dropped_rows.append({"parent_asin": product["parent_asin"],
                                 "title": product.get("title"),
                                 "reason": reason})

    print(f"  kept {len(kept_products):,} wall USB-C chargers, "
          f"dropped {len(dropped_rows):,}")

    # Save the eyeball samples. random_state=config.SEED makes the same 50
    # titles appear every time, so the team can discuss the same examples.
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    kept_table = pd.DataFrame([{"parent_asin": product["parent_asin"],
                                "title": product.get("title")}
                               for product in kept_products])
    dropped_table = pd.DataFrame(dropped_rows)

    eyeball_sample_size = 50
    kept_table.sample(n=min(eyeball_sample_size, len(kept_table)),
                      random_state=config.SEED).to_csv(config.KEPT_SAMPLE_FILE, index=False)
    dropped_table.sample(n=min(eyeball_sample_size, len(dropped_table)),
                         random_state=config.SEED).to_csv(config.DROPPED_SAMPLE_FILE, index=False)
    print(f"  eyeball files: {config.KEPT_SAMPLE_FILE.name}, "
          f"{config.DROPPED_SAMPLE_FILE.name}")

    return kept_products


# Step 4: keep listings that have a price and enough ratings

def parse_price(raw_price):
    """
    Turn the dataset's price value into a float, or None if there is no
    usable price.

    In the raw data the price is sometimes a number (19.99), sometimes None,
    and sometimes text such as "None", "$19.99" or "from 12.99".
    Called by keep_usable_listings() for every product.
    """
    if raw_price is None:
        return None

    # Already a number: accept it only if it is above zero.
    if isinstance(raw_price, (int, float)):
        return float(raw_price) if raw_price > 0 else None

    # It is text: find the first number in it, e.g. "$1,019.99" becomes 1019.99
    number_match = re.search(r"\d[\d,]*\.?\d*", str(raw_price))
    if number_match is None:
        return None
    price_value = float(number_match.group().replace(",", ""))
    return price_value if price_value > 0 else None


def keep_usable_listings(charger_products):
    """
    Keep products that have a price and at least config.MIN_RATINGS ratings,
    and convert them into a tidy pandas DataFrame.

    Note: the dataset gives `rating_number` (how many star ratings the
    listing has). We use it as the "number of reviews" from the ticket.
    The instructor confirmed this is fine.

    Input:  list of product dicts (from filter_wall_usbc_chargers()).
    Output: DataFrame, one row per product, only the columns we need.
    """
    usable_rows = []

    for product in charger_products:
        price = parse_price(product.get("price"))
        rating_count = product.get("rating_number") or 0
        if price is None or rating_count < config.MIN_RATINGS:
            continue

        usable_rows.append({
            "parent_asin": product["parent_asin"],     # product id, joins to reviews
            "title": product.get("title"),
            "store": product.get("store"),             # brand or seller name
            "price": price,
            "average_rating": product.get("average_rating"),
            "rating_count": rating_count,
            # Features and description are lists of strings in the raw data.
            # We join them into one string so they fit in a CSV cell.
            # " | " separates feature bullets so they can be split again later.
            "features": " | ".join(product.get("features") or []),
            "description": " ".join(product.get("description") or []),
        })

    usable_table = pd.DataFrame(usable_rows)

    # The same product can appear twice in the raw file, so keep one copy.
    usable_table = usable_table.drop_duplicates(subset="parent_asin").reset_index(drop=True)
    print(f"  {len(usable_table):,} listings have a price and "
          f">= {config.MIN_RATINGS} ratings")
    return usable_table


# Step 5: random sample with the fixed seed

def sample_products(usable_table):
    """
    Randomly pick config.SAMPLE_SIZE products using the fixed seed.
    If there are fewer products than that, keep all of them.

    Input and output: DataFrame (from keep_usable_listings()).
    """
    number_to_sample = min(config.SAMPLE_SIZE, len(usable_table))
    sampled_table = usable_table.sample(n=number_to_sample, random_state=config.SEED)

    # Sort by id so the file order does not depend on the random draw.
    sampled_table = sampled_table.sort_values("parent_asin").reset_index(drop=True)
    print(f"  sampled {len(sampled_table):,} products (seed {config.SEED})")
    return sampled_table


# Step 7: synthetic delivery time

def add_synthetic_delivery_days(product_table):
    """
    Add a made-up delivery time (1 to 7 days) to every product.

    The public dataset has NO delivery information. This column exists only
    to demonstrate the delivery-time filter in the app. The column name ends
    in "_synthetic" so nobody mistakes it for real data, and the app and the
    report must also say it is synthetic.

    Input and output: DataFrame (from sample_products()).
    """
    # A random number generator with our fixed seed gives the same values
    # on every run.
    random_generator = np.random.default_rng(config.SEED)
    product_table = product_table.copy()

    # integers(low, high) excludes `high`, so we add 1 to include 7.
    product_table["delivery_days_synthetic"] = random_generator.integers(
        config.DELIVERY_MIN_DAYS, config.DELIVERY_MAX_DAYS + 1, size=len(product_table)
    )
    print("  added delivery_days_synthetic (random 1-7, NOT real data)")
    return product_table
