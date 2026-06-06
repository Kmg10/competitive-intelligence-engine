"""
Catalogue Normaliser

Takes raw competitor content catalogue data (from public sources, partner feeds,
or structured scrapes) and normalises it to a unified schema for gap analysis.

Key challenges:
- Genre taxonomies differ across platforms (e.g. "Thriller" vs "Crime Thriller")
- Language codes are inconsistent (ISO 639, full names, regional codes)
- Duplicate titles across languages / dubs
"""

import pandas as pd
import numpy as np
from typing import Optional


GENRE_TAXONOMY = {
    # Canonical → variants
    "drama":         ["drama", "family drama", "social drama", "romantic drama", "period drama"],
    "thriller":      ["thriller", "crime thriller", "psychological thriller", "suspense"],
    "action":        ["action", "action adventure", "adventure", "war"],
    "comedy":        ["comedy", "sitcom", "romantic comedy", "rom-com"],
    "horror":        ["horror", "supernatural horror", "mystery horror"],
    "romance":       ["romance", "romantic", "love story"],
    "documentary":   ["documentary", "docuseries", "reality documentary"],
    "reality":       ["reality", "reality tv", "game show", "competition"],
    "animation":     ["animation", "animated", "anime", "kids animation"],
    "sports":        ["sports", "cricket", "football", "sports drama"],
    "mythology":     ["mythology", "mythological", "devotional", "religious"],
    "crime":         ["crime", "true crime", "police procedural", "legal drama"],
    "sci_fi":        ["sci-fi", "science fiction", "fantasy", "dystopia"],
    "biography":     ["biography", "biopic", "biographical"],
}

LANGUAGE_NORMALISATION = {
    "hi": "Hindi", "hin": "Hindi", "hindi": "Hindi",
    "ta": "Tamil", "tam": "Tamil", "tamil": "Tamil",
    "te": "Telugu", "tel": "Telugu", "telugu": "Telugu",
    "ml": "Malayalam", "mal": "Malayalam", "malayalam": "Malayalam",
    "kn": "Kannada", "kan": "Kannada", "kannada": "Kannada",
    "mr": "Marathi", "mar": "Marathi", "marathi": "Marathi",
    "bn": "Bengali", "ben": "Bengali", "bengali": "Bengali",
    "en": "English", "eng": "English", "english": "English",
    "pa": "Punjabi", "pun": "Punjabi", "punjabi": "Punjabi",
    "gu": "Gujarati", "guj": "Gujarati", "gujarati": "Gujarati",
}


def normalise_genre(raw_genre: str) -> str:
    """Map raw genre string to canonical taxonomy label."""
    g = raw_genre.strip().lower()
    for canonical, variants in GENRE_TAXONOMY.items():
        if g in variants or g == canonical:
            return canonical
    return "other"


def normalise_language(raw_lang: str) -> str:
    """Map raw language code/name to canonical language."""
    key = raw_lang.strip().lower()
    return LANGUAGE_NORMALISATION.get(key, raw_lang.title())


def generate_synthetic_catalogue(
    platform: str,
    n: int = 500,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Simulate a content catalogue for one platform.
    In production this is replaced by actual API/feed data.
    """
    rng = np.random.default_rng(seed)

    # Platforms have different genre concentration
    platform_genre_weights = {
        "platform_a": [0.20, 0.15, 0.10, 0.08, 0.05, 0.08, 0.05, 0.04, 0.05, 0.08, 0.05, 0.04, 0.02, 0.01],
        "platform_b": [0.12, 0.12, 0.15, 0.10, 0.08, 0.06, 0.06, 0.06, 0.08, 0.05, 0.04, 0.04, 0.03, 0.01],
        "ours":       [0.18, 0.12, 0.12, 0.10, 0.06, 0.10, 0.05, 0.05, 0.04, 0.10, 0.04, 0.02, 0.01, 0.01],
    }
    genres = list(GENRE_TAXONOMY.keys())
    lang_pool = ["Hindi", "Tamil", "Telugu", "Malayalam", "Kannada", "English", "Marathi", "Bengali"]
    lang_weights = [0.28, 0.18, 0.16, 0.12, 0.08, 0.07, 0.06, 0.05]

    weights = platform_genre_weights.get(platform, [1 / len(genres)] * len(genres))
    # normalise
    weights = np.array(weights) / sum(weights)

    df = pd.DataFrame({
        "platform": platform,
        "title_id": [f"{platform}_{i:05d}" for i in range(n)],
        "genre_raw": rng.choice(genres, n, p=weights),
        "language_raw": rng.choice(lang_pool, n, p=lang_weights),
        "content_type": rng.choice(["movie", "series", "short", "original"], n, p=[0.40, 0.35, 0.10, 0.15]),
        "release_year": rng.integers(2018, 2026, n),
        "duration_minutes": rng.integers(20, 180, n),
        "is_original": rng.choice([0, 1], n, p=[0.65, 0.35]),
    })

    return df


def normalise_catalogue(df: pd.DataFrame) -> pd.DataFrame:
    """Apply genre and language normalisation to a raw catalogue DataFrame."""
    df = df.copy()
    df["genre"] = df["genre_raw"].apply(normalise_genre)
    df["language"] = df["language_raw"].apply(normalise_language)
    df["recency_weight"] = 1 / (2026 - df["release_year"] + 1)  # newer = higher weight
    return df


def build_combined_catalogue(platforms: list[str], n_per_platform: int = 500) -> pd.DataFrame:
    """Build and normalise catalogues for all platforms."""
    dfs = []
    for i, platform in enumerate(platforms):
        raw = generate_synthetic_catalogue(platform, n=n_per_platform, seed=42 + i * 17)
        normalised = normalise_catalogue(raw)
        dfs.append(normalised)
    return pd.concat(dfs, ignore_index=True)


if __name__ == "__main__":
    platforms = ["ours", "platform_a", "platform_b"]
    catalogue = build_combined_catalogue(platforms)

    print(f"Combined catalogue: {len(catalogue)} titles across {len(platforms)} platforms\n")

    print("Genre distribution (normalised):")
    dist = catalogue.groupby(["platform", "genre"]).size().unstack(fill_value=0)
    # Show top 6 genres
    top_genres = catalogue["genre"].value_counts().head(6).index.tolist()
    print(dist[top_genres].to_string())

    print("\nLanguage distribution:")
    lang_dist = catalogue.groupby(["platform", "language"]).size().unstack(fill_value=0)
    print(lang_dist.to_string())
