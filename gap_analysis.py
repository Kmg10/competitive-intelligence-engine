"""
Content Gap Analysis

Builds a genre × language density matrix per platform and computes
gap scores: where competitor catalogue is deep and ours is thin.

Gap score for a (genre, language) cluster:
  gap = (competitor_density - our_density) / (competitor_density + ε)

A gap score near 1.0 = competitor has a full catalogue, we have almost nothing.
A gap score near 0.0 = we are at parity.
Negative = we lead.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from catalogue_normaliser import build_combined_catalogue


def build_density_matrix(
    catalogue: pd.DataFrame,
    platform: str,
    weight_col: str = "recency_weight",
) -> pd.DataFrame:
    """
    Weighted density: count of titles in each (genre, language) cell,
    weighted by recency so newer content counts more.

    Returns a genre × language matrix.
    """
    platform_df = catalogue[catalogue["platform"] == platform]
    pivot = (
        platform_df
        .groupby(["genre", "language"])[weight_col]
        .sum()
        .unstack(fill_value=0.0)
    )
    return pivot


def compute_gap_matrix(
    our_matrix: pd.DataFrame,
    competitor_matrix: pd.DataFrame,
    eps: float = 0.5,
) -> pd.DataFrame:
    """
    Compute gap score per (genre, language) cell.
    Aligns matrices to the same index/columns before computing.
    """
    # Union of all genres and languages
    all_genres = sorted(set(our_matrix.index) | set(competitor_matrix.index))
    all_langs = sorted(set(our_matrix.columns) | set(competitor_matrix.columns))

    our = our_matrix.reindex(index=all_genres, columns=all_langs, fill_value=0.0)
    comp = competitor_matrix.reindex(index=all_genres, columns=all_langs, fill_value=0.0)

    gap = (comp - our) / (comp + eps)
    return gap.clip(lower=-1.0, upper=1.0)


def top_gaps(gap_matrix: pd.DataFrame, n: int = 15) -> pd.DataFrame:
    """Return the top-n (genre, language) gaps sorted by score descending."""
    stacked = gap_matrix.stack().reset_index()
    stacked.columns = ["genre", "language", "gap_score"]
    return (
        stacked
        .sort_values("gap_score", ascending=False)
        .head(n)
        .reset_index(drop=True)
    )


def aggregate_competitor_density(
    catalogue: pd.DataFrame,
    competitors: list[str],
    weight_col: str = "recency_weight",
) -> pd.DataFrame:
    """
    Build a density matrix that is the max across all competitors per cell.
    Using max (not average) so we surface gaps even if only one competitor is strong.
    """
    density_dfs = []
    for comp in competitors:
        density_dfs.append(build_density_matrix(catalogue, comp, weight_col))

    all_genres = sorted(set().union(*[df.index for df in density_dfs]))
    all_langs = sorted(set().union(*[df.columns for df in density_dfs]))

    combined = np.zeros((len(all_genres), len(all_langs)))
    for df in density_dfs:
        aligned = df.reindex(index=all_genres, columns=all_langs, fill_value=0.0).values
        combined = np.maximum(combined, aligned)

    return pd.DataFrame(combined, index=all_genres, columns=all_langs)


if __name__ == "__main__":
    platforms = ["ours", "platform_a", "platform_b"]
    catalogue = build_combined_catalogue(platforms, n_per_platform=600)

    our_density = build_density_matrix(catalogue, "ours")
    competitor_density = aggregate_competitor_density(catalogue, ["platform_a", "platform_b"])

    gap = compute_gap_matrix(our_density, competitor_density)

    print("Content Gap Analysis — Top 15 Opportunities\n")
    print("(Higher gap score = competitor stronger, we are thinner)\n")

    gaps = top_gaps(gap, n=15)
    print(gaps.to_string(index=False))

    print("\n--- Summary Stats ---")
    print(f"Cells with gap > 0.5 (significant opportunity): {(gap > 0.5).sum().sum()}")
    print(f"Cells with gap < -0.3 (we lead): {(gap < -0.3).sum().sum()}")
    print(f"Cells at rough parity (-0.3 to 0.3): {((gap >= -0.3) & (gap <= 0.3)).sum().sum()}")
