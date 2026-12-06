"""
shopper.py describes what a shopper asks for (KAN-4 Step 16).

A ShopperRequest holds the hard constraints (budget, minimum wattage,
maximum delivery days), a priority from 0 to 5 for every score component,
and a free-text description of the need. The agent turns the priorities into
weights that sum to 1 with normalised_weights().
"""

from dataclasses import dataclass, field

import config


def default_priorities():
    """A fresh copy of the default priorities from config.py."""
    return dict(config.DEFAULT_PRIORITIES)


@dataclass
class ShopperRequest:
    """Everything one shopper tells the agent."""

    budget: float                       # highest price the shopper will pay, in dollars
    min_watts: float | None = None      # None means "no wattage requirement"
    max_delivery_days: int | None = None  # None means "any delivery time"
    need_text: str = ""                 # free text, e.g. "charge my MacBook while travelling"
    priorities: dict = field(default_factory=default_priorities)
    top_n: int = config.DEFAULT_TOP_N

    def normalised_weights(self):
        """
        Turn the 0 to 5 priorities into weights that sum to 1.

        Two components are switched off when they cannot tell products apart:
            need_match   when the shopper typed no need text
            wattage_fit  when a minimum wattage is set, because the hard
                         filter already removed everything below it, so
                         every remaining product would score the same.
        If every other priority is 0, the remaining components share the
        weight equally so the agent can still rank.
        """
        switched_off = set()
        if not self.need_text.strip():
            switched_off.add("need_match")
        if self.min_watts:
            switched_off.add("wattage_fit")

        priorities = {name: 0.0 if name in switched_off else float(self.priorities.get(name, 0))
                      for name in config.DEFAULT_PRIORITIES}

        total_priority = sum(priorities.values())
        if total_priority == 0:
            usable_components = [name for name in priorities if name not in switched_off]
            return {name: (1 / len(usable_components) if name in usable_components else 0.0)
                    for name in priorities}
        return {name: priority / total_priority for name, priority in priorities.items()}
