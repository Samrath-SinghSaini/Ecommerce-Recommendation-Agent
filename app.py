"""
app.py is the Streamlit demo of the recommendation agent.

    streamlit run app.py

Layout:
    Sidebar        a persona picker (fills in every input for the demo),
                   then the shopper's input: budget, minimum wattage,
                   delivery time, free-text need, number of picks, and a
                   priority slider for every score component.
    Filter summary how many products each hard filter removed.
    Two columns    left: the agent's picks with their explanations;
                   right: the same filtered products sorted by star rating,
                   so the audience can compare the two directly.
    Notes          delivery days are synthetic, the data is a 2023 snapshot,
                   and the tool is not a safety certification.

The app holds no logic of its own: it builds a ShopperRequest and calls
Recommender.recommend().
"""

import streamlit as st

import config
from agent.recommender import Recommender
from agent.shopper import ShopperRequest
from evaluation.personas import PERSONAS, PERSONAS_BY_NAME


TITLE_DISPLAY_LENGTH = 110
NO_WATTAGE_MINIMUM = "No minimum"
WATTAGE_CHOICES = [NO_WATTAGE_MINIMUM, 20, 25, 30, 45, 65, 100]
CUSTOM_CHOICE = "Custom (set your own)"

# Starting value of every sidebar input, by its widget key. The values live
# in st.session_state so that choosing a persona can fill them all in.
INPUT_DEFAULTS = {
    "budget": 30.0,
    "min_watts": NO_WATTAGE_MINIMUM,
    "any_delivery_time": True,
    "max_delivery_days": 3,
    "need_text": "",
    "top_n": config.DEFAULT_TOP_N,
    **{f"priority_{name}": priority for name, priority in config.DEFAULT_PRIORITIES.items()},
}


# Helpers

@st.cache_resource
def load_recommender():
    """Load the data and fit TF-IDF once; Streamlit reuses it on every rerun."""
    return Recommender.from_files()


def escape_markdown(text):
    """Streamlit reads "$...$" as a maths formula, so escape dollar signs."""
    return str(text).replace("$", "\\$")


def short_title(title):
    """Cut long Amazon titles so the cards stay readable."""
    title = str(title)
    if len(title) <= TITLE_DISPLAY_LENGTH:
        return title
    return title[:TITLE_DISPLAY_LENGTH].rsplit(" ", 1)[0] + "..."


def describe_wattage(wattage):
    """'65W', or 'wattage not stated' when the listing does not say."""
    return "wattage not stated" if wattage != wattage else f"{wattage:.0f}W"


# Sidebar: persona picker and the shopper's input

def set_input_defaults():
    """Give every sidebar input its starting value, on the first run only."""
    for widget_key, default_value in INPUT_DEFAULTS.items():
        st.session_state.setdefault(widget_key, default_value)


def fill_inputs_from_persona():
    """
    Called when the persona picker changes: copy the chosen persona's
    constraints, need text and priorities into the sidebar inputs.
    Choosing "Custom" leaves the inputs as they are.
    """
    persona = PERSONAS_BY_NAME.get(st.session_state["persona_choice"])
    if persona is None:
        return

    request = persona.to_request()
    st.session_state["budget"] = float(request.budget)
    st.session_state["min_watts"] = (NO_WATTAGE_MINIMUM if request.min_watts is None
                                     else int(request.min_watts))
    st.session_state["any_delivery_time"] = request.max_delivery_days is None
    st.session_state["max_delivery_days"] = request.max_delivery_days or 3
    st.session_state["need_text"] = request.need_text
    for component_name, priority in request.priorities.items():
        st.session_state[f"priority_{component_name}"] = priority


def read_shopper_request():
    """Draw the sidebar and return the ShopperRequest it describes."""
    set_input_defaults()
    sidebar = st.sidebar

    # Persona picker: one click fills in every input below.
    sidebar.header("Start from a persona")
    persona_choice = sidebar.selectbox(
        "Persona", [CUSTOM_CHOICE] + [persona.name for persona in PERSONAS],
        key="persona_choice", on_change=fill_inputs_from_persona,
        label_visibility="collapsed")
    if persona_choice in PERSONAS_BY_NAME:
        sidebar.caption(PERSONAS_BY_NAME[persona_choice].description)

    sidebar.header("What do you need?")

    budget = sidebar.number_input("Budget ($)", min_value=5.0, max_value=400.0,
                                  step=5.0, key="budget")

    min_watts_choice = sidebar.selectbox(
        "Minimum wattage", WATTAGE_CHOICES, key="min_watts",
        help="Phones need about 20W, tablets 30W, most laptops 45 to 65W, "
             "large laptops 100W.")
    min_watts = None if min_watts_choice == NO_WATTAGE_MINIMUM else float(min_watts_choice)

    any_delivery_time = sidebar.checkbox("Any delivery time", key="any_delivery_time")
    max_delivery_days = None
    if not any_delivery_time:
        max_delivery_days = sidebar.slider("Delivered within (days, synthetic data)", 1, 7,
                                           key="max_delivery_days")

    need_text = sidebar.text_area(
        "Describe your need in your own words", key="need_text",
        placeholder="e.g. one small charger for my MacBook and phone when I travel")

    top_n = sidebar.slider("Number of picks", config.DEFAULT_TOP_N, config.MAX_TOP_N,
                           key="top_n")

    # One slider per score component, inside a collapsible section.
    priorities = {}
    with sidebar.expander("How much does each thing matter? (0 = ignore, 5 = very)",
                          expanded=True):
        for component_name in config.DEFAULT_PRIORITIES:
            priorities[component_name] = st.slider(
                config.COMPONENT_DISPLAY_NAMES[component_name].capitalize(),
                config.PRIORITY_MIN, config.PRIORITY_MAX,
                key=f"priority_{component_name}")

    return ShopperRequest(budget=budget, min_watts=min_watts,
                          max_delivery_days=max_delivery_days, need_text=need_text,
                          priorities=priorities, top_n=top_n)


# Main page sections

def show_filter_summary(filter_result):
    """Hard filter summary: how many products each filter removed."""
    st.subheader("Hard filters")
    filter_columns = st.columns(len(filter_result.steps) + 1)
    for column, step in zip(filter_columns, filter_result.steps):
        column.metric(step.name, f"{step.remaining_count} left",
                      f"-{step.removed_count} removed", delta_color="off")
    filter_columns[-1].metric("Ranked by the agent", len(filter_result.surviving_products))

    if filter_result.warning:
        st.warning(filter_result.warning)


def show_agent_pick(product, explanation):
    """One result card: key facts, reasons, cautions and an evidence quote."""
    with st.container(border=True):
        st.markdown(f"**#{product['rank']} · {escape_markdown(short_title(product['title']))}**")
        delivery_days = int(product["delivery_days_synthetic"])
        delivery_text = f"delivery {delivery_days} day{'s' if delivery_days != 1 else ''} (synthetic)"
        # is_gan is True when the listing mentions GaN, and empty when it does not.
        gan_tag = " · GaN" if product["is_gan"] == True else ""
        st.caption(escape_markdown(
            f"${product['price']:.2f} · {describe_wattage(product['wattage'])}{gan_tag} · "
            f"{product['average_rating']:.1f}★ from {int(product['rating_count']):,} ratings · "
            f"{delivery_text} · "
            f"score {product['utility']:.2f}"))

        for reason in explanation.reasons:
            st.markdown(f"- {escape_markdown(reason)}")
        for caution in explanation.cautions:
            st.markdown(f"- :orange[{escape_markdown(caution)}]")

        if explanation.evidence_sentence:
            aspect_label = config.COMPONENT_DISPLAY_NAMES[explanation.evidence_aspect]
            st.markdown(f"> *\"{escape_markdown(explanation.evidence_sentence)}\"*  \n"
                        f"> verified review about {aspect_label}")


def show_baseline_pick(product, agent_pick_ids):
    """One compact line of the rating-sort list."""
    also_picked_note = " · also in the agent's list" if product["parent_asin"] in agent_pick_ids else ""
    with st.container(border=True):
        st.markdown(f"**#{product['rank']} · {escape_markdown(short_title(product['title']))}**")
        st.caption(escape_markdown(
            f"{product['average_rating']:.1f}★ from {int(product['rating_count']):,} ratings · "
            f"${product['price']:.2f} · {describe_wattage(product['wattage'])} · "
            f"{int(product['review_count'])} written reviews{also_picked_note}"))


def show_comparison(result):
    """A small side-by-side of the two lists' averages."""
    agent_picks, baseline_picks = result.agent_picks, result.baseline_picks
    shared_count = len(set(agent_picks["parent_asin"]) & set(baseline_picks["parent_asin"]))

    comparison_columns = st.columns(4)
    comparison_columns[0].metric("Mean price: agent vs rating sort",
                                 f"${agent_picks['price'].mean():.2f}",
                                 f"rating sort ${baseline_picks['price'].mean():.2f}",
                                 delta_color="off")
    comparison_columns[1].metric("Median ratings per product",
                                 f"{agent_picks['rating_count'].median():,.0f}",
                                 f"rating sort {baseline_picks['rating_count'].median():,.0f}",
                                 delta_color="off")
    comparison_columns[2].metric("Mean Bayesian rating",
                                 f"{agent_picks['bayesian_rating'].mean():.2f}",
                                 f"rating sort {baseline_picks['bayesian_rating'].mean():.2f}",
                                 delta_color="off")
    comparison_columns[3].metric("Products in both lists", f"{shared_count} of {len(agent_picks)}")


def show_notes():
    """Honesty notes: synthetic delivery data, 2023 snapshot, not a safety certification."""
    st.divider()
    st.caption(
        "**Notes.** Delivery days are randomly generated (synthetic) because the public "
        "dataset has no delivery data; they only demonstrate the filter. Prices and ratings "
        "are a 2023 snapshot of the Amazon Reviews 2023 dataset (McAuley Lab), not live "
        "listings. Review opinions come from verified-purchase reviews, scored by VADER. "
        "This tool ranks listings by reviews and specifications; it is **not a safety "
        "certification**.")


# Page

def main():
    st.set_page_config(page_title="USB-C Charger Recommendation Agent", layout="wide")
    st.title("USB-C wall charger recommendation agent")
    st.caption("Filters 400 chargers by your constraints, then ranks them by what reviews "
               "say about the things you care about, instead of by star rating alone.")

    recommender = load_recommender()
    request = read_shopper_request()
    result = recommender.recommend(request)

    show_filter_summary(result.filter_result)
    if result.agent_picks.empty:
        show_notes()
        return

    show_comparison(result)

    agent_column, baseline_column = st.columns([3, 2], gap="large")
    with agent_column:
        st.subheader("Agent's picks")
        for _, product in result.agent_picks.iterrows():
            show_agent_pick(product, result.explanations[product["parent_asin"]])

    with baseline_column:
        st.subheader("Sorted by star rating (baseline)")
        st.caption("Same filters, ranked by average stars only.")
        agent_pick_ids = set(result.agent_picks["parent_asin"])
        for _, product in result.baseline_picks.iterrows():
            show_baseline_pick(product, agent_pick_ids)

    show_notes()


main()
