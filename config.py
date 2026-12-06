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
REPORTS_DIR = PROJECT_ROOT / "reports"        # samples for humans to check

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

# Rules for "is this a wall USB-C charger?"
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
SAMPLE_SIZE = 400     # the plan allowed 300-500; 400 keeps review mining quick

# Synthetic delivery time (NOT real data - for the filter demo only)
DELIVERY_MIN_DAYS = 1
DELIVERY_MAX_DAYS = 7


# Review-mining settings: attribute extraction, aspects, sentiment, smoothing

# Review-mining output files
REVIEW_SENTENCES_FILE = PROCESSED_DIR / "review_sentences.csv"   # tagged sentences + sentiment
FEATURES_FILE = PROCESSED_DIR / "features.csv"                   # one row per product
ATTRIBUTE_COVERAGE_FILE = REPORTS_DIR / "attribute_coverage.csv"
SPOT_CHECK_FILE = REPORTS_DIR / "filter_spot_check.csv"
SENTIMENT_CHECK_FILE = REPORTS_DIR / "sentiment_weak_label_check.txt"
SENTIMENT_DISAGREEMENTS_FILE = REPORTS_DIR / "sentiment_disagreements_sample.csv"
ASPECT_SUMMARY_FILE = REPORTS_DIR / "aspect_summary.csv"

# Wattage extraction
# Wattages outside this range are treated as mistakes (for example a model
# number such as "1000W" in a product code), so they are ignored.
MIN_PLAUSIBLE_WATTS = 5
MAX_PLAUSIBLE_WATTS = 300

# How many sampled titles the optional filter spot check shows.
SPOT_CHECK_SIZE = 20

# Aspect keyword lists
# A review sentence is tagged with an aspect when it matches any of the
# aspect's regular expressions (on the lower-cased sentence). One sentence
# can carry several aspects. To move the project to another product
# category, these lists (and the charger filter rules above) are what you change.
ASPECT_KEYWORDS = {
    "speed": [
        r"\bfast\w*", r"\bquick\w*", r"\brapid\w*", r"\bspeed\w*", r"\bslow\w*",
        r"\bfull charge\b", r"\bcharges? (?:in|within)\b", r"\bhours?\b", r"\bminutes?\b",
    ],
    "heat_safety": [
        r"\bhot\b", r"\bheat\w*", r"\bwarm\w*", r"\boverheat\w*", r"\bburn\w*",
        r"\bmelt\w*", r"\bsmell\w*", r"\bfire\b", r"\bspark\w*", r"\bsmok\w*",
        r"\bsafe\b", r"\bsafety\b",
        # "cool" alone is often "looks cool", so only count "stays cool" and similar.
        r"\b(?:stays?|runs?|keeps?|remains?|stayed|ran) cool\b",
    ],
    "durability_build": [
        r"\bbroke\b", r"\bbroken\b", r"\bstopped working\b", r"\bquit working\b",
        r"\bdied\b", r"\bdead\b", r"\bfailed\b", r"\bfell apart\b", r"\blasted\b",
        r"\bdurab\w*", r"\bsturdy\b", r"\bflimsy\b", r"\bbuild quality\b",
        r"\bwell made\b", r"\bcheaply made\b", r"\bloose\b",
    ],
    "size": [
        r"\bsmall\w*", r"\bcompact\b", r"\btiny\b", r"\bsize\b", r"\bbulky\b",
        r"\bbig\b", r"\blarge\b", r"\bportable\b", r"\btravel\w*",
        r"\blightweight\b", r"\bheavy\b", r"\bfold\w*",
    ],
    "compatibility": [
        r"\bcompatib\w*", r"\bworks? with\b", r"\bworked with\b", r"\bfits?\b",
        r"\brecogni[sz]\w*", r"\blaptops?\b", r"\bmacbook\w*", r"\biphones?\b",
        r"\bipads?\b", r"\bsamsung\b", r"\bpixel\b", r"\bchromebooks?\b",
        r"\bnintendo\b", r"\bswitch\b",
    ],
}

# VADER sentiment
# VADER calls a sentence positive when its compound score is at least
# +0.05, negative at -0.05 or below, and neutral in between.
VADER_POSITIVE_THRESHOLD = 0.05
VADER_NEGATIVE_THRESHOLD = -0.05

# Charger-specific words added to (or changed in) VADER's lexicon.
# VADER scores each word from -4 (very negative) to +4 (very positive).
# Before our changes VADER did not know "hot", "slow", "overheats" and so on,
# and it scored "warm" as POSITIVE (+0.9), which is wrong for a charger.
VADER_LEXICON_ADDITIONS = {
    "hot": -1.5, "warm": -0.5, "overheat": -2.5, "overheats": -2.5,
    "overheated": -2.5, "overheating": -2.5, "melted": -3.0, "melting": -3.0,
    "sparked": -2.5, "sparks": -2.0, "sparking": -2.5, "fried": -2.5,
    "burnt": -2.5, "smoking": -2.5,
    "slow": -1.5, "slowly": -1.0, "sluggish": -1.5,
    "fast": 1.5, "faster": 1.5, "quick": 1.0, "quickly": 1.0, "rapid": 1.0,
    "flimsy": -1.5, "sturdy": 1.5, "compact": 1.0, "bulky": -1.0,
    # VADER scores "charges" (-1.1) and "charged" (-0.8) as negative, as in
    # criminal charges. For a charger they are neutral, so we reset them to 0.
    "charges": 0.0, "charged": 0.0,
}

# Star ratings used as weak sentiment labels.
# 3-star reviews are mixed, so their sentences are left out of the check.
POSITIVE_STAR_RATINGS = [4, 5]
NEGATIVE_STAR_RATINGS = [1, 2]
DISAGREEMENT_SAMPLE_SIZE = 30

# Aspect score smoothing.
# A product's aspect score is pulled toward the average of all products as if
# it had this many extra opinions at the average rate. With few mentions the
# average dominates; with many, the product's own reviews dominate.
ASPECT_PRIOR_STRENGTH = 5

# Bayesian rating smoothing.
# Every product is treated as if it had this many extra ratings at the
# average rating of all products. Our minimum is 20 ratings and the median
# is 92, so 50 pulls thin listings down noticeably without flattening
# well-reviewed ones.
RATING_PRIOR_STRENGTH = 50


# Agent settings: shopper input, scoring, explanations and the demo app

# Shopper input defaults.
# Every score component has a priority from 0 (ignore) to 5 (very important).
# The agent divides the priorities by their total, so the weights sum to 1.
PRIORITY_MIN = 0
PRIORITY_MAX = 5
DEFAULT_PRIORITIES = {
    "rating": 3,              # Bayesian rating
    "price_value": 3,         # how far under budget
    "wattage_fit": 2,         # how well the wattage covers the need
    "need_match": 3,          # TF-IDF match with the free-text need
    "speed": 2,
    "heat_safety": 2,
    "durability_build": 2,
    "size": 2,
    "compatibility": 2,
}
DEFAULT_TOP_N = 5
MAX_TOP_N = 10

# Readable names, used by the app and the explanations.
COMPONENT_DISPLAY_NAMES = {
    "rating": "overall rating",
    "price_value": "price",
    "wattage_fit": "wattage",
    "need_match": "match with your request",
    "speed": "charging speed",
    "heat_safety": "heat and safety",
    "durability_build": "durability and build",
    "size": "size and portability",
    "compatibility": "compatibility",
}

# The agent warns the shopper when fewer products than this pass.
MIN_SURVIVORS = 5

# Wattage fit.
# Wattage fit = min(1, wattage / reference). The reference is the shopper's
# minimum wattage, or this value when no minimum is set (30 W charges phones
# and tablets at full speed). Products with unknown wattage get a neutral fit.
DEFAULT_REFERENCE_WATTS = 30
UNKNOWN_WATTAGE_FIT = 0.5

# TF-IDF need matching. Words must appear in at least this many
# product documents, which drops one-off model numbers.
TFIDF_MIN_DOCUMENT_COUNT = 2

# Explanation rules.
MIN_OPINIONS_FOR_CLAIM = 5        # fewer opinions than this are flagged as "few"
CAUTION_NEGATIVE_SHARE = 0.25     # never warn below this negative share
CAUTION_MARGIN = 0.10             # warn only when this much worse than the typical charger
MAX_CAUTIONS_PER_PICK = 2         # show only the most serious aspect warnings
MIN_EVIDENCE_STAR_RATING = 4      # evidence comes from 4-5 star reviews only
FEW_REVIEWS_THRESHOLD = 10        # flag products with fewer written reviews
MAX_EVIDENCE_SENTENCE_LENGTH = 220


# Evaluation settings: where the persona comparison is written
PERSONA_COMPARISON_FILE = REPORTS_DIR / "persona_comparison.csv"      # one row per persona
PERSONA_PICKS_FILE = REPORTS_DIR / "persona_top5_lists.csv"           # every pick of both lists
PERSONA_SUMMARY_FILE = REPORTS_DIR / "persona_comparison.md"          # readable summary
