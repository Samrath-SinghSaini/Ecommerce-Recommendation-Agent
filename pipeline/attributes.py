"""
attributes.py reads product specifications out of the listing text
(KAN-4 Steps 8 and 9).

How the functions in this file connect:

    extract_wattage(text)          finds the charger's maximum wattage
    mentions_gan(text)             checks whether the listing says GaN
    mentions_cable_included(text)  checks whether a cable comes in the box

    add_attributes(product_table)
        Calls the three functions above on every product. It looks at the
        title first and only uses the feature bullets when the title says
        nothing. Missing values are stored as empty (null), never guessed.

    measure_attribute_coverage(product_table)
        Reports the share of products where each attribute was found.

    write_filter_spot_check(product_table)
        Optional Step 9: saves 20 sampled titles for a person to check.

build_features.py calls add_attributes(), then the two reporting functions.
"""

import re

import pandas as pd

import config


# Patterns used by the extraction functions

# A wattage such as "65W", "65 W", "65w" or "65 Watt". The number may have
# one decimal place, as in "18.5W".
WATTAGE_PATTERN = re.compile(r"(\d{1,3}(?:\.\d)?)\s?(?:w|watts?)\b")

# A voltage and current written together, such as "20V 3.25A" or "20V/5A".
# Their product is the wattage, which we use when no "W" figure is given.
VOLTS_AND_AMPS_PATTERN = re.compile(r"(\d{1,2}(?:\.\d{1,2})?)\s?v\s?[/,x]?\s?(\d(?:\.\d{1,2})?)\s?a\b")

# Text that follows a wattage and shows it describes the cable, not the
# charger. Example: "20W Charger with 100W USB C Cable" must give 20W.
CABLE_AFTER_WATTAGE_PATTERN = re.compile(r"^\s?(?:usb[\s-]?c\s|type[\s-]?c\s|pd\s)?(?:to\s\S+\s)?(?:fast\s)?(?:charging\s)?(?:cable|cord)")

GAN_PATTERN = re.compile(r"\bgan\b|\bgan(?:fast|\d|ii|iii)\b")

CABLE_INCLUDED_PATTERN = re.compile(
    r"with\s(?:\S+\s){0,6}?(?:cable|cord)s?\b"   # "with 6FT USB-C to Lightning Cable"
    r"|(?:cable|cord)s?\sincluded"                # "cable included"
    r"|\+\s?(?:\S+\s){0,4}?(?:cable|cord)s?\b"   # "Charger + 6ft Cable"
    r"|w/\s?(?:\S+\s){0,4}?(?:cable|cord)s?\b"   # "Charger w/ Type C Cable"
)


# Step 8: the three extraction functions

def extract_wattage(text):
    """
    Return the highest plausible wattage written in `text`, or None.

    We take the highest number because titles often list several outputs
    ("65W 45W 30W Laptop Charger"), and the highest one is what the charger
    can deliver. Wattages that describe an included cable are skipped, and
    so are numbers outside the plausible range set in config.py.
    """
    lowercase_text = text.lower()
    found_wattages = []

    # First choice: explicit wattages such as "65W".
    for wattage_match in WATTAGE_PATTERN.finditer(lowercase_text):
        text_after_match = lowercase_text[wattage_match.end():wattage_match.end() + 40]
        if CABLE_AFTER_WATTAGE_PATTERN.match(text_after_match):
            continue
        found_wattages.append(float(wattage_match.group(1)))

    # Fallback: work the wattage out from volts times amps ("20V 3.25A").
    if not found_wattages:
        for volts_amps_match in VOLTS_AND_AMPS_PATTERN.finditer(lowercase_text):
            volts = float(volts_amps_match.group(1))
            amps = float(volts_amps_match.group(2))
            found_wattages.append(round(volts * amps, 1))

    plausible_wattages = [watts for watts in found_wattages
                          if config.MIN_PLAUSIBLE_WATTS <= watts <= config.MAX_PLAUSIBLE_WATTS]
    return max(plausible_wattages) if plausible_wattages else None


def mentions_gan(text):
    """Return True if the text says the charger uses GaN, otherwise None.

    A listing that does not mention GaN might still be GaN, so "not found"
    is stored as unknown (None), not as False."""
    return True if GAN_PATTERN.search(text.lower()) else None


def mentions_cable_included(text):
    """Return True if the text says a cable comes with the charger,
    otherwise None (unknown). This attribute is optional in the ticket."""
    return True if CABLE_INCLUDED_PATTERN.search(text.lower()) else None


# Step 8: apply the extraction to every product

def find_attribute(extractor, title, features):
    """
    Run one extraction function on the title, and only if that finds
    nothing, on the feature bullets.

    Returns a pair (value, source) where source is "title", "features" or
    None. Keeping the source lets the report say where values came from.
    """
    value_from_title = extractor(title)
    if value_from_title is not None:
        return value_from_title, "title"

    value_from_features = extractor(features)
    if value_from_features is not None:
        return value_from_features, "features"

    return None, None


def add_attributes(product_table):
    """
    Add the columns wattage, wattage_source, is_gan and cable_included.

    Input:  the product table from products.csv.
    Output: a copy of the table with the four new columns.
    """
    product_table = product_table.copy()
    wattages, wattage_sources, gan_flags, cable_flags = [], [], [], []

    for title, features in zip(product_table["title"].fillna(""),
                               product_table["features"].fillna("")):
        wattage, wattage_source = find_attribute(extract_wattage, title, features)
        is_gan, _ = find_attribute(mentions_gan, title, features)
        cable_included, _ = find_attribute(mentions_cable_included, title, features)

        wattages.append(wattage)
        wattage_sources.append(wattage_source)
        gan_flags.append(is_gan)
        cable_flags.append(cable_included)

    product_table["wattage"] = wattages
    product_table["wattage_source"] = wattage_sources
    # The "boolean" dtype allows True alongside empty values.
    product_table["is_gan"] = pd.array(gan_flags, dtype="boolean")
    product_table["cable_included"] = pd.array(cable_flags, dtype="boolean")
    return product_table


def measure_attribute_coverage(product_table):
    """
    Work out the share of products where each attribute was found, save it
    to config.ATTRIBUTE_COVERAGE_FILE and print it.

    KAN-4 reports attribute extraction by coverage instead of a hand-check.
    """
    product_count = len(product_table)
    coverage_rows = []
    for attribute_name in ["wattage", "is_gan", "cable_included"]:
        found_count = int(product_table[attribute_name].notna().sum())
        coverage_rows.append({"attribute": attribute_name,
                              "products_found": found_count,
                              "products_total": product_count,
                              "coverage": round(found_count / product_count, 3)})

    coverage_table = pd.DataFrame(coverage_rows)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    coverage_table.to_csv(config.ATTRIBUTE_COVERAGE_FILE, index=False)

    # Also show where the wattage values came from.
    wattage_source_counts = product_table["wattage_source"].value_counts().to_dict()

    print("  Step 8: attribute coverage")
    for row in coverage_rows:
        print(f"    {row['attribute']:<15} {row['products_found']:>4} of "
              f"{row['products_total']} ({row['coverage']:.0%})")
    print(f"    wattage found in: {wattage_source_counts}")
    return coverage_table


# Step 9 (optional): filter spot check

def write_filter_spot_check(product_table):
    """
    Save SPOT_CHECK_SIZE randomly chosen sampled titles to
    config.SPOT_CHECK_FILE with an empty "is_wall_charger" column.

    A team member fills that column with yes or no. The share of "no"
    answers is the filter's error rate, to quote in the report.
    """
    # Do not overwrite answers a team member has already typed in.
    if config.SPOT_CHECK_FILE.exists():
        print(f"  Step 9: {config.SPOT_CHECK_FILE.name} already exists, left unchanged")
        return

    spot_check_table = product_table.sample(n=config.SPOT_CHECK_SIZE,
                                            random_state=config.SEED)
    spot_check_table = spot_check_table[["parent_asin", "title"]].copy()
    spot_check_table["is_wall_charger"] = ""

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    spot_check_table.to_csv(config.SPOT_CHECK_FILE, index=False)
    print(f"  Step 9: {config.SPOT_CHECK_SIZE} titles saved to {config.SPOT_CHECK_FILE.name} "
          "for a person to mark yes or no")
