"""
Opportunity Scorer

Combines content gap scores with audience demand signals to produce
a ranked list of content investment opportunities.

Opportunity Score = α × gap_score + (1-α) × demand_index

Where α = 0.55 gives slightly more weight to gap (supply-side)
vs demand (intent signal). Tunable by the content strategy team.
"""

import numpy as np
import pandas as pd
from gap_analysis import build_density_matrix, aggregate_competitor_density, compute_gap_matrix, top_gaps
from catalogue_normaliser import build_combined_catalogue


ALPHA = 0.55  # weight for gap vs demand signal


def generate_demand_signals(
    genres: list[str],
    languages: list[str],
    seed: int = 77,
) -> pd.DataFrame:
    """
    Simulate audience demand index per (genre, language).

    In production: derived from search trends, social volume,
    ticket/trailer view counts, survey data.

    Values in [0, 1]: higher = stronger audience intent.
    """
    rng = np.random.default_rng(seed)

    # Some genre-language combos are inherently high-demand
    high_demand_combos = {
        ("drama", "Tamil"), ("crime", "Hindi"), ("thriller", "Hindi"),
        ("action", "Telugu"), ("mythology", "Hindi"), ("drama", "Malayalam"),
        ("sports", "Hindi"), ("reality", "Hindi"), ("comedy", "Tamil"),
        ("biography", "Hindi"),
    }

    rows = []
    for genre in genres:
        for lang in languages:
            base = rng.uniform(0.2, 0.6)
            if (genre, lang) in high_demand_combos:
                base = min(1.0, base + rng.uniform(0.2, 0.4))
            rows.append({"genre": genre, "language": lang, "demand_index": round(base, 3)})

    return pd.DataFrame(rows)


def compute_opportunity_scores(
    gap_df: pd.DataFrame,
    demand_df: pd.DataFrame,
    alpha: float = ALPHA,
) -> pd.DataFrame:
    """
    Merge gap scores with demand signals and compute opportunity score.

    gap_df: long-form DataFrame with [genre, language, gap_score]
    demand_df: DataFrame with [genre, language, demand_index]
    """
    merged = gap_df.merge(demand_df, on=["genre", "language"], how="left")
    merged["demand_index"] = merged["demand_index"].fillna(0.3)  # default for unknown combos

    # Only consider cells with positive gap (competitor leads)
    merged = merged[merged["gap_score"] > 0].copy()

    merged["opportunity_score"] = (
        alpha * merged["gap_score"] + (1 - alpha) * merged["demand_index"]
    ).round(3)

    return (
        merged
        .sort_values("opportunity_score", ascending=False)
        .reset_index(drop=True)
    )


def format_opportunity_report(opp_df: pd.DataFrame, top_n: int = 10) -> str:
    """Format top-N opportunities as a human-readable report."""
    lines = ["=" * 65]
    lines.append("  CONTENT INVESTMENT OPPORTUNITY REPORT")
    lines.append("=" * 65)

    for _, row in opp_df.head(top_n).iterrows():
        lines.append(f"\nGenre: {row['genre'].title():20} Language: {row['language']}")
        lines.append(f"  Gap Score:         {row['gap_score']:.2f}  (competitor catalogue lead)")
        lines.append(f"  Demand Index:      {row['demand_index']:.2f}  (audience intent signal)")
        lines.append(f"  Opportunity Score: {row['opportunity_score']:.2f}")

        # Actionable recommendation by tier
        if row["opportunity_score"] >= 0.65:
            rec = "HIGH PRIORITY — Commission originals immediately"
        elif row["opportunity_score"] >= 0.50:
            rec = "MEDIUM — Acquire licensed titles + 1 original"
        else:
            rec = "WATCH — Monitor; consider catalogue acquisition"
        lines.append(f"  → {rec}")

    lines.append("\n" + "=" * 65)
    return "\n".join(lines)


if __name__ == "__main__":
    platforms = ["ours", "platform_a", "platform_b"]
    catalogue = build_combined_catalogue(platforms, n_per_platform=600)

    our_density = build_density_matrix(catalogue, "ours")
    comp_density = aggregate_competitor_density(catalogue, ["platform_a", "platform_b"])
    gap_matrix = compute_gap_matrix(our_density, comp_density)

    # Get all genres and languages present in the matrix
    all_genres = gap_matrix.index.tolist()
    all_langs = gap_matrix.columns.tolist()

    gap_long = top_gaps(gap_matrix, n=len(all_genres) * len(all_langs))
    demand_df = generate_demand_signals(all_genres, all_langs)

    opp_df = compute_opportunity_scores(gap_long, demand_df)

    report = format_opportunity_report(opp_df, top_n=8)
    print(report)

    print(f"\nFull opportunity matrix ({len(opp_df)} clusters with positive gap):")
    print(opp_df[["genre", "language", "gap_score", "demand_index", "opportunity_score"]].head(15).to_string(index=False))
