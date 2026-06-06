# Competitive Intelligence Engine

Automated content gap and competitor positioning tracker for streaming platforms. Monitors public content catalogues and social signals to surface whitespace opportunities.

## Problem

Streaming platforms compete on content exclusivity and release timing. When a competitor launches a major title, subscriber acquisition intent shifts within hours. The content team needs near-real-time signals: which genres are competitors doubling down on, what release windows are they targeting, and where is our catalogue thin relative to demand signals.

## Approach

Three-stage pipeline:

1. **Content Catalogue Ingestion**: Normalised schema across competitor datasets (public APIs, structured feeds). Title, genre, release date, language, content type.

2. **Gap Analysis**: TF-IDF weighted genre-language matrix comparison. Identify clusters where competitor density is high but our catalogue is sparse.

3. **Social Demand Scoring**: Keyword frequency across public social data to measure audience intent per genre/language cluster. Combined with catalogue gap score → opportunity index.

## Pipeline Architecture

```
Competitor Feeds → Normalise → Catalogue Matrix
                                     ↓
                            Genre-Language Gap Analysis
                                     ↓
Social Demand Signals → Intent Scoring → Opportunity Index
                                     ↓
                            Weekly Intelligence Report
```

## Files
- `catalogue_normaliser.py` — Schema normalisation and deduplication across sources
- `gap_analysis.py` — TF-IDF catalogue matrix, cosine similarity gap scoring
- `opportunity_scorer.py` — Combines gap score + demand signal → ranked opportunities
- `requirements.txt`

## Output Format
Per-cluster opportunity cards:
```
Genre: Tamil Drama | Language: Tamil
Gap Score: 0.71 (high — competitor catalogue 3x deeper)
Demand Index: 0.82 (strong social intent signal)
Opportunity Score: 0.76
Recommended action: Commission 2–3 Tamil drama originals, Q3 target
```

> **Note:** Educational implementation. Uses synthetic catalogue data. No competitor or user data is included.
