"""
hard_filter.py removes products that break one of the shopper's hard
constraints (KAN-4 Step 17).

This is ordinary rule-based code, not the AI part of the project: a product
over budget is simply not an option, however good its reviews are.

The filters run one after another, and the number of products each one
removes is recorded, so the app can show "budget removed 120 products" and
suggest which constraint to relax when too few products are left.
"""

from dataclasses import dataclass

import config


@dataclass
class FilterStep:
    """The result of one filter, for the filter summary in the app."""
    name: str            # e.g. "Budget $30"
    removed_count: int   # how many products this filter removed
    remaining_count: int # how many were left afterwards


@dataclass
class FilterResult:
    """Everything apply_hard_filters() returns."""
    surviving_products: object   # DataFrame of products that passed every filter
    steps: list                  # list of FilterStep, in the order they ran
    warning: str | None          # message when fewer than MIN_SURVIVORS are left


def apply_hard_filters(feature_table, request):
    """
    Apply the budget, delivery-time and wattage filters in that order.

    Input:  the feature table (features.csv) and a ShopperRequest.
    Output: a FilterResult.

    Products with unknown wattage are removed only when the shopper set a
    minimum wattage, because then we cannot promise they meet it.
    """
    surviving_products = feature_table
    steps = []

    def record_step(step_name, kept_mask):
        """Keep the rows where kept_mask is True and record how many went."""
        nonlocal surviving_products
        count_before = len(surviving_products)
        surviving_products = surviving_products[kept_mask]
        steps.append(FilterStep(step_name, count_before - len(surviving_products),
                                len(surviving_products)))

    # Budget: the price must not be above the budget.
    record_step(f"Budget ${request.budget:,.0f}",
                surviving_products["price"] <= request.budget)

    # Delivery time (synthetic data, see the note in the app).
    if request.max_delivery_days is not None:
        record_step(f"Delivery within {request.max_delivery_days} days (synthetic)",
                    surviving_products["delivery_days_synthetic"] <= request.max_delivery_days)

    # Wattage: unknown wattage (empty) fails the comparison and is removed.
    if request.min_watts:
        record_step(f"At least {request.min_watts:.0f} W",
                    surviving_products["wattage"] >= request.min_watts)

    warning = build_too_few_warning(surviving_products, steps)
    return FilterResult(surviving_products.copy(), steps, warning)


def build_too_few_warning(surviving_products, steps):
    """
    Return a warning when fewer than config.MIN_SURVIVORS products are left,
    naming the filter that removed the most products so the shopper knows
    which constraint to relax. Return None when enough products are left.
    """
    if len(surviving_products) >= config.MIN_SURVIVORS:
        return None

    strictest_step = max(steps, key=lambda step: step.removed_count)
    if len(surviving_products) == 0:
        opening = "No product meets all your constraints."
    elif len(surviving_products) == 1:
        opening = "Only 1 product meets all your constraints."
    else:
        opening = f"Only {len(surviving_products)} products meet all your constraints."
    return (f"{opening} The strictest one was \"{strictest_step.name}\", which removed "
            f"{strictest_step.removed_count} products. Try relaxing it.")
