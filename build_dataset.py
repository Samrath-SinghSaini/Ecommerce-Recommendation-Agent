"""
build_dataset.py - runs the data pipeline (ticket steps 2-7)

This is the only file you run. It does not contain the logic itself; it
calls the functions in the `pipeline` package in the right order and saves
the results.

    python build_dataset.py              run everything (products, then reviews)
    python build_dataset.py products     only build data/processed/products.csv
    python build_dataset.py reviews      only build data/processed/reviews.csv
                                         (needs products.csv to exist already)

Flow:

    build_products()
        products.download_charger_candidates()    Step 2  
        products.load_candidates()
        products.filter_wall_usbc_chargers()      Step 3
        products.keep_usable_listings()           Step 4
        products.sample_products()                Step 5
        products.add_synthetic_delivery_days()    Step 7
        -> saves products.csv

    build_reviews()
        reads products.csv to get the product ids
        reviews.collect_reviews()                 Step 6
        reviews.clean_reviews()
        -> saves reviews.csv

"""

import sys

import pandas as pd

import config
from pipeline import products, reviews


def build_products():
    """ Produces data/processed/products.csv."""
    print("\n=== Building products ===")

    # Step 2 is slow (streams ~5 GB), so only do it if we have not already.
    # To force a fresh download, delete data/interim/charger_candidates.jsonl.
    if config.CANDIDATES_FILE.exists():
        print(f"  Step 2: using existing {config.CANDIDATES_FILE.name} "
              "(delete it to download again)")
    else:
        print("  Step 2: streaming the Electronics product file (about 5 GB)...")
        products.download_charger_candidates()

    # Each line below passes its result to the next function.
    candidates = products.load_candidates()
    chargers = products.filter_wall_usbc_chargers(candidates)
    usable = products.keep_usable_listings(chargers)
    sample = products.sample_products(usable)
    sample = products.add_synthetic_delivery_days(sample)

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    sample.to_csv(config.PRODUCTS_FILE, index=False)
    print(f"  Saved {len(sample):,} products to {config.PRODUCTS_FILE}")


def build_reviews():
    """ Produces data/processed/reviews.csv from products.csv."""

    print("\n=== Building reviews ===")

    if not config.PRODUCTS_FILE.exists():
        sys.exit("products.csv not found - run `python build_dataset.py products` first.")

    # The link between the two tables: reviews join to products on parent_asin.
    product_table = pd.read_csv(config.PRODUCTS_FILE)
    product_ids = set(product_table["parent_asin"])

    print(" streaming the Electronics review file (about 23 GB, this takes a while.")
    collected = reviews.collect_reviews(product_ids)
    review_table = reviews.clean_reviews(collected)

    review_table.to_csv(config.REVIEWS_FILE, index=False)
    print(f"  Saved {len(review_table):,} reviews to {config.REVIEWS_FILE}")

    # Quick sanity check: products with no reviews at all.
    missing = product_ids - set(review_table["parent_asin"])
    if missing:
        print(f"  Note: {len(missing)} products have no reviews in the file.")



if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"

    if what in ("all", "products"):
        build_products()
    if what in ("all", "reviews"):
        build_reviews()
    if what not in ("all", "products", "reviews"):
        sys.exit("Usage: python build_dataset.py [all|products|reviews]")
