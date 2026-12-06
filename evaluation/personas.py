"""
personas.py defines the shopper personas used for evaluation and in the demo
(KAN-4 Step 25).

Each persona is a realistic shopper with hard constraints, a 0 to 5 priority
for every score component, a free-text need, and the review aspects they care
about most ("priority_aspects"). The comparison judges both rankings on those
priority aspects, which is the KAN-4 success criterion.

Priorities not listed for a persona keep the defaults from config.py.
"""

from dataclasses import dataclass

import config
from agent.shopper import ShopperRequest


@dataclass
class Persona:
    """One evaluation shopper."""
    name: str
    description: str
    budget: float
    min_watts: float | None
    max_delivery_days: int | None
    need_text: str
    priority_changes: dict          # only the priorities that differ from the defaults
    priority_aspects: list          # the aspects this shopper cares about most

    def to_request(self, top_n=5):
        """Turn the persona into the ShopperRequest the agent answers."""
        priorities = dict(config.DEFAULT_PRIORITIES)
        priorities.update(self.priority_changes)
        return ShopperRequest(budget=self.budget, min_watts=self.min_watts,
                              max_delivery_days=self.max_delivery_days,
                              need_text=self.need_text, priorities=priorities,
                              top_n=top_n)


PERSONAS = [
    Persona(
        name="Laptop traveller",
        description="Needs one small charger for a MacBook and a phone on trips.",
        budget=50, min_watts=65, max_delivery_days=None,
        need_text="one compact charger for my MacBook and my phone when I travel",
        priority_changes={"size": 5, "compatibility": 4, "speed": 3},
        priority_aspects=["size", "compatibility"],
    ),
    Persona(
        name="Safety-first parent",
        description="Buying for a child's tablet; worried about overheating.",
        budget=30, min_watts=None, max_delivery_days=None,
        need_text="safe charger for my kid's iPad that does not get hot",
        priority_changes={"heat_safety": 5, "durability_build": 4},
        priority_aspects=["heat_safety", "durability_build"],
    ),
    Persona(
        name="Student on $15",
        description="Tight budget, wants a phone charger that lasts.",
        budget=15, min_watts=20, max_delivery_days=None,
        need_text="cheap fast charger for my iPhone",
        priority_changes={"price_value": 5, "durability_build": 4},
        priority_aspects=["durability_build"],
    ),
    Persona(
        name="Fast-charging Android user",
        description="Wants the fastest possible charge for a Samsung phone.",
        budget=35, min_watts=25, max_delivery_days=None,
        need_text="super fast charging for my Samsung Galaxy phone",
        priority_changes={"speed": 5, "compatibility": 4},
        priority_aspects=["speed", "compatibility"],
    ),
    Persona(
        name="Office laptop replacement",
        description="Replacing a work laptop charger; reliability matters most.",
        budget=60, min_watts=45, max_delivery_days=None,
        need_text="reliable replacement charger for my Dell laptop at work",
        priority_changes={"durability_build": 5, "heat_safety": 3, "rating": 4},
        priority_aspects=["durability_build", "heat_safety"],
    ),
    Persona(
        name="Needs it in 2 days",
        description="Lost a tablet charger and needs a compatible one quickly.",
        budget=25, min_watts=None, max_delivery_days=2,
        need_text="charger that works with my Samsung Galaxy tablet",
        priority_changes={"compatibility": 5},
        priority_aspects=["compatibility"],
    ),
]

PERSONAS_BY_NAME = {persona.name: persona for persona in PERSONAS}
