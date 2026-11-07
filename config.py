"""
config.py - every setting the project uses lives here.

"""

from pathlib import Path

# Reproducibility

# One global random seed. Every random operation (sampling, synthetic
# delivery days, later train/test splits) must use this value 
SEED = 42

# Folders
# PROJECT_ROOT is the folder this file is in. All other paths are built
# from it, so the scripts work no matter where you run them from.
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
INTERIM_DIR = DATA_DIR / "interim"        # in-between files (can be rebuilt)
PROCESSED_DIR = DATA_DIR / "processed"    # final cleaned files
REPORTS_DIR = PROJECT_ROOT / "reports"    # things humans look at

# Output files
CANDIDATES_FILE = INTERIM_DIR / "charger_candidates.jsonl"  # every "charger" listing
PRODUCTS_FILE = PROCESSED_DIR / "products.csv"              # sampled products
REVIEWS_FILE = PROCESSED_DIR / "reviews.csv"                # their reviews
KEPT_SAMPLE_FILE = REPORTS_DIR / "filter_kept_sample.csv"       # 50 kept titles
DROPPED_SAMPLE_FILE = REPORTS_DIR / "filter_dropped_sample.csv" # 50 dropped titles

# Source dataset: Amazon Reviews 2023 (McAuley Lab), Electronics category
# https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023
# These are the raw JSONL files (one JSON object per line). They are too big
# to keep on disk (5 GB + 23 GB), so we read them over the internet line by
# line and only keep what we need.
HF_BASE_URL = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw"
PRODUCTS_URL = f"{HF_BASE_URL}/meta_categories/meta_Electronics.jsonl"
REVIEWS_URL = f"{HF_BASE_URL}/review_categories/Electronics.jsonl"

# Step 3: rules for "is this a wall USB-C charger?"
# All matching is done on the lower-cased title.
# The title must contain this word...
REQUIRED_WORD = "charger"

# ...and at least one of these patterns (regular expressions).
# \b means "word boundary", so "pd" matches "65W PD" but not "ipad".
USB_C_PATTERNS = [
    r"usb[\s-]?c\b",         # usb-c, usb c, usbc
    r"type[\s-]?c\b",        # type-c, type c
    r"\bpd\b",               # PD
    r"\bpd\s?\d",            # PD3.0, PD 3.0
    r"power delivery",
    r"\bgan\b",              # GaN
    r"\bgan(fast|\d)",       # GaNFast, GaN2
]

# If the title contains any of these phrases, it is NOT a wall charger.
EXCLUDE_PHRASES = [
    "car charger", "car adapter", "in-car", "for car", "vehicle", "cigarette",
    "wireless", "qi charger", "magsafe", "charging pad",
    "power bank", "portable charger", "battery pack", "external battery",
    "solar",
    # Added after eyeballing the first run: these slipped through as
    # "chargers" but are hubs, audio adapters, converters or bundles.
    "usb hub", "usb-c hub", "usb c hub", "type c hub", "multiport",
    "dock", "headphone jack", "headphone and charger", "headphones and charger",
    "headset holder", "aux", "3.5mm", "3.5 mm", "splitter", "dongle",
    "audio adapter", "audio jack", "voltage converter", "to usb 3.0", "female",
    "plug kit", "surface connect", "multi usb", "multi fast charging cable",
    "with special offers", "otg",
    # power strips / outlet extenders are a different product type
    "surge protector", "power strip", "outlet extender",
    # camera/GoPro battery chargers
    "battery charger", "batteries", "battery and",
    # second round: HDMI hubs, magnetic tips, watch-charger adapters
    "hdmi", "magnetic", "to type c adapter", "to type-c adapter",
    "to usb c adapter", "to usb-c adapter",
    # third round: accessories FOR chargers, and other device types
    "case for", "protective case", "battery +", "keyring", "keychain",
    "headphone charger", "inverter", "mag-safe", " hub", "card reader",
]

# "cable" is tricky: many wall chargers ship WITH a cable, so we must not
# drop every title containing "cable". A title is treated as a cable-only
# product when it mentions a cable/cord but none of these wall-charger words.
CABLE_WORDS = ["cable", "cord"]
# Note: plain "adapter" is NOT in this list, because cable titles often say
# "adapter" too (e.g. "USB C Charger Cable ... adapter"). We use more
# specific phrases instead.
WALL_WORDS = ["wall", "block", "brick", "plug", "power adapter", "ac adapter",
              "charger adapter", "adapter charger", "power supply",
              "with cable", "w/ cable", "cable included", "laptop", "chromebook"]

# Phrases that describe the product AS a cable ("Charging Cable for Dell
# Laptop"). For these, weak words like "laptop" are not enough to prove it is
# a wall charger - the title must contain one of the STRONG_WALL_WORDS.
CABLE_PRODUCT_PHRASES = ["charging cable", "charging cord", "charger cable", "charger cord"]
STRONG_WALL_WORDS = ["wall", "block", "brick", "plug", "power adapter", "ac adapter"]

# keeping usable listings and sampling
MIN_RATINGS = 20      # listing needs at least this many ratings
SAMPLE_SIZE = 400     # ticket asks for 300-500 products

# Step 7: synthetic delivery time (NOT real data - for the filter demo only)
DELIVERY_MIN_DAYS = 1
DELIVERY_MAX_DAYS = 7
