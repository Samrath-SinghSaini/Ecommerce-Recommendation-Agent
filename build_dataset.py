"""
build_dataset.py runs the data stage: it builds the product and review tables.

This is the only file you run. It does not contain the logic itself; it
calls the functions in the `pipeline` package in the right order and saves
the results.

    python build_dataset.py              run everything (products, then reviews)
    python build_dataset.py products     only build data/processed/products.csv
    python build_dataset.py reviews      only build data/processed/reviews.csv
                                         (needs products.csv to exist already)

Flow:

    build_products()
        products.download_charger_candidates()    download
        products.load_candidates()
        products.filter_wall_usbc_chargers()      charger filter
        products.keep_usable_listings()           usable listings
        products.sample_products()                sampling
        products.add_synthetic_delivery_days()    synthetic delivery
        then saves products.csv

    build_reviews()
        reads products.csv to get the product ids
        reviews.collect_reviews()                 reviews
        reviews.clean_reviews()
        then saves reviews.csv

"""

import sys

import pandas as pd

import config
from pipeline import products, reviews


def build_products():
    """Build data/processed/products.csv: the 400 sampled chargers."""
    print("\n=== Building products ===")

    # The download is slow (streams ~5 GB), so only do it if we have not already.
    # To force a fresh download, delete data/interim/charger_candidates.jsonl.
    if config.CANDIDATES_FILE.exists():
        print(f"  Download: using existing {config.CANDIDATES_FILE.name} "
              "(delete it to download again)")
    else:
        print("  Download: streaming the Electronics product file (about 5 GB)...")
        products.download_charger_candidates()

    # Each line below passes its result to the next function.
    candidate_products = products.load_candidates()
    wall_chargers = products.filter_wall_usbc_chargers(candidate_products)
    usable_table = products.keep_usable_listings(wall_chargers)
    sampled_table = products.sample_products(usable_table)
    sampled_table = products.add_synthetic_delivery_days(sampled_table)

    # Save the final product table.
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    sampled_table.to_csv(config.PRODUCTS_FILE, index=False)
    print(f"  Saved {len(sampled_table):,} products to {config.PRODUCTS_FILE}")


def build_reviews():
    """Build data/processed/reviews.csv: the reviews of the sampled chargers."""
    print("\n=== Building reviews ===")

    if not config.PRODUCTS_FILE.exists():
        sys.exit("products.csv not found - run `python build_dataset.py products` first.")

    # The link between the two tables: reviews join to products on parent_asin.
    product_table = pd.read_csv(config.PRODUCTS_FILE)
    product_ids = set(product_table["parent_asin"])

    print("  Reviews: streaming the Electronics review file (about 23 GB, this takes a while)...")
    collected_reviews = reviews.collect_reviews(product_ids)
    review_table = reviews.clean_reviews(collected_reviews)

    # Save the final review table.

    review_table.to_csv(config.REVIEWS_FILE, index=False)
    print(f"  Saved {len(review_table):,} reviews to {config.REVIEWS_FILE}")

    # Quick sanity check: products with no reviews at all.
    products_without_reviews = product_ids - set(review_table["parent_asin"])
    if products_without_reviews:
        print(f"  Note: {len(products_without_reviews)} products have no reviews in the file.")


if __name__ == "__main__":
    # Which part to build comes from the command line; the default is everything.
    requested_part = sys.argv[1] if len(sys.argv) > 1 else "all"

    if requested_part not in ("all", "products", "reviews"):
        sys.exit("Usage: python build_dataset.py [all|products|reviews]")
    if requested_part in ("all", "products"):
        build_products()
    if requested_part in ("all", "reviews"):
        build_reviews()
