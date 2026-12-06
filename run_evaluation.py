"""
run_evaluation.py runs Phase 4: every persona through the agent and the
rating-sort baseline, then writes the comparison (KAN-4 Steps 25 and 26).

    python run_evaluation.py

Writes to the reports folder:
    persona_comparison.csv    one row per persona, both methods' numbers
    persona_top5_lists.csv    every product in both top-5 lists
    persona_comparison.md     readable summary for the report
"""

import config
from agent.recommender import Recommender
from evaluation.comparison import compare_all_personas
from evaluation.personas import PERSONAS


def format_percent(value):
    """'57%', or 'n/a' when there were no opinions to count."""
    return "n/a" if value != value else f"{value:.0%}"


def format_summary(comparison_table, pick_table):
    """Build the Markdown summary: the main table, then both lists per persona."""
    higher_count = int(comparison_table["agent_higher_priority_score"].sum())
    all_filters_respected = bool(comparison_table["agent_all_filters_respected"].all()
                                 and comparison_table["baseline_all_filters_respected"].all())
    lines = [
        "# Persona comparison: agent top 5 vs rating-sort top 5",
        "",
        "Both methods rank the same products, after the same hard filters.",
        "",
        "- **Priority score**: mean smoothed aspect score (0 to 1) on the persona's priority",
        "  aspects. The agent ranks with these scores, so it is expected to lead here.",
        "- **Positive share**: raw share of positive opinions on those aspects (no smoothing).",
        "- **Opinions per pick**: how much review evidence stands behind that share.",
        "",
        f"The agent has the higher priority score for {higher_count} of "
        f"{len(comparison_table)} personas. Every pick of both methods respects the hard "
        f"filters: {'yes' if all_filters_respected else 'NO'}.",
        "",
        "| Persona | Priority score (agent / sort) | Positive share (agent / sort) "
        "| Opinions per pick (agent / sort) | Mean price (agent / sort) | Overlap |",
        "|---|---|---|---|---|---|",
    ]
    for row in comparison_table.itertuples(index=False):
        lines.append(
            f"| {row.persona} "
            f"| {row.agent_mean_priority_score:.3f} / {row.baseline_mean_priority_score:.3f} "
            f"| {format_percent(row.agent_priority_positive_share)} / "
            f"{format_percent(row.baseline_priority_positive_share)} "
            f"| {row.agent_priority_opinions_per_pick:.1f} / {row.baseline_priority_opinions_per_pick:.1f} "
            f"| ${row.agent_mean_price:.2f} / ${row.baseline_mean_price:.2f} "
            f"| {row.overlap} of 5 |")

    # Both lists for every persona, so the report can quote examples.
    for persona_name, persona_picks in pick_table.groupby("persona", sort=False):
        lines += ["", f"## {persona_name}", ""]
        for method_name in ("agent", "baseline"):
            heading = "Agent" if method_name == "agent" else "Rating sort"
            lines += [f"**{heading}**", ""]
            for pick in persona_picks[persona_picks["method"] == method_name].itertuples(index=False):
                wattage_text = "?" if pick.wattage != pick.wattage else f"{pick.wattage:.0f}"
                lines.append(f"{pick.rank}. {pick.title[:90]} (${pick.price:.2f}, {wattage_text}W, "
                             f"{pick.average_rating:.1f} stars from {pick.rating_count:,} ratings)")
            lines.append("")
    return "\n".join(lines) + "\n"


def run_evaluation():
    print("\n=== Persona evaluation (Phase 4) ===")
    recommender = Recommender.from_files()
    comparison_table, pick_table = compare_all_personas(recommender, PERSONAS)

    # Save the tables and the readable summary.
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    comparison_table.round(4).to_csv(config.PERSONA_COMPARISON_FILE, index=False)
    pick_table.to_csv(config.PERSONA_PICKS_FILE, index=False)
    config.PERSONA_SUMMARY_FILE.write_text(format_summary(comparison_table, pick_table),
                                           encoding="utf-8")

    # Short console summary.
    for row in comparison_table.itertuples(index=False):
        print(f"  {row.persona:<27} priority score {row.agent_mean_priority_score:.3f} vs "
              f"{row.baseline_mean_priority_score:.3f}, positive share "
              f"{format_percent(row.agent_priority_positive_share)} vs "
              f"{format_percent(row.baseline_priority_positive_share)} on "
              f"{row.agent_priority_opinions_per_pick:.1f} vs "
              f"{row.baseline_priority_opinions_per_pick:.1f} opinions per pick")
    print(f"  Details in {config.PERSONA_SUMMARY_FILE.name}")


if __name__ == "__main__":
    run_evaluation()
