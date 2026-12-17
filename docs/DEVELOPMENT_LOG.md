# CineMatch AI — Development and Evaluation Log

This document records the main implementation milestones and model-selection decisions. The main README is intentionally concise for reviewers; this file keeps the technical development history visible.

## Project scope

CineMatch AI is a movie-discovery and recommendation application. It is not a streaming service. The production app uses MovieLens Latest Small metadata and ratings, with a Streamlit interface and local SQLite collection storage.

## Implementation timeline

| Milestone | Work completed |
|---|---|
| Days 1–2 | Dataset setup, exploration, cleaning, and feature preparation |
| Days 3–5 | TF-IDF vectorization, cosine similarity, and reusable content recommender |
| Days 6–8 | Streamlit application, initial tests, and dark dashboard design |
| Day 9 | Search, genre/year filters, and Surprise Me selection |
| Day 10 | SQLite favourites and personal collection |
| Day 11 | Movie details and explainable content recommendations |
| Day 12 | TF-IDF tokenization and recommendation refinements |
| Day 13 | User-based collaborative filtering and For You page |
| Day 14 | Initial hybrid recommender and configurable model weights |
| Day 15 | Independent candidate generation, available-signal hybrid scoring, and model comparison |
| Day 16 | Content-based experiments V2–V6 and five-split comparison |
| Day 17 | Hybrid candidate, shortlist, and rank-fusion experiments |
| Day 18 | User-profile content recommendation experiments |
| Day 19 | Five-split profile validation and paired user-cluster bootstrap |
| Day 20 | Profile seed-count sensitivity analysis |
| Final polish | Premium Streamlit home dashboard and deterministic original CSS artwork |

## Production-model decisions

### Content-based recommender

The production content recommender remains TF-IDF over cleaned movie titles and genres, ranked with cosine similarity. The Day 16 experiments evaluated additional feature variants. V3 had the highest mean NDCG@10 among the evaluated content variants, but it was kept experimental rather than promoted directly into production.

### Collaborative and hybrid recommenders

Collaborative filtering builds a user–movie rating matrix, mean-centres user ratings, finds positively similar users, and predicts ratings for unseen movies subject to a minimum-support threshold.

The hybrid recommender uses independent candidate generation and a union of content and collaborative candidates. It excludes the selected movie and movies already rated by the chosen user. Its available-signal scoring does not fabricate a collaborative prediction where none exists.

## Selected evaluation findings

### Day 15 — Independent model comparison

One deterministic 80:20 holdout split evaluated 600 eligible users. The collaborative-only baseline achieved NDCG@10 **0.1975**, Precision@10 **0.1548**, and Recall@10 **0.1339**. The 25% content / 75% collaborative hybrid achieved NDCG@10 **0.1814** and expanded catalogue coverage compared with collaborative-only. The result is a ranking-quality versus catalogue-coverage trade-off, not evidence that the hybrid ranks better.

### Day 16 — Content-model experiments

Across five repeated holdout splits, the separate title/genre TF-IDF V3 experiment had mean NDCG@10 **0.0115**, compared with **0.0105** for the baseline. The paired bootstrap interval included zero, so this was treated as an exploratory lead rather than a confirmed production improvement. Production content recommendation was left unchanged.

### Day 17 — Hybrid experiments

The five-split mean NDCG@10 was **0.18966** for collaborative filtering, **0.18072** for the original hybrid, and **0.17990** for the V3 hybrid. The experiments did not establish a hybrid ranking-quality improvement over collaborative filtering. The original 25/75 hybrid remained a configurable discovery option; rank-fusion alternatives were not promoted.

### Day 18–19 — User-profile experiments

Multi-seed user-profile content recommendations improved on the single-seed content baseline in the tested setup. However, the profile-hybrid result was lower than the original hybrid. In the five-split Day 19 comparison, mean NDCG@10 was **0.18966** for collaborative filtering, **0.18072** for the original hybrid, **0.17661** for profile hybrid, **0.02512** for multi-seed profile content, and **0.01049** for single-seed content.

### Day 20 — Seed-count sensitivity

The 10-seed profile configuration had the highest observed NDCG@10 (**0.03171**) among the tested profile-content configurations in one fixed split. It remains an experimental candidate only. Its comparison with the 20-seed configuration had a paired confidence interval that included zero, and further multi-split validation is required before a production decision.

## Evaluation caveats

- MovieLens Latest Small is a historical development dataset, not a live catalogue or a representative sample of all viewers.
- Repeated holdout splits on the same dataset are not independent datasets.
- Bootstrap intervals describe uncertainty conditional on the selected users/splits and do not establish generalization to other datasets or real-world satisfaction.
- Precision@K, Recall@K, NDCG@K, and catalogue coverage measure offline ranking behaviour under the chosen protocol, not product-market fit.
- The production app intentionally retains the original recommendation models rather than adopting experimental variants without sufficient validation.

## Artwork and metadata decision

The app now generates deterministic, locally rendered CSS illustrations from movie metadata. They are original CineMatch designs, not official movie posters, stills, or character artwork. No TMDb API integration is currently used. Any future provider integration must follow that provider's terms and documented permission requirements.

## Current state and next steps

- Local Streamlit app and core recommendation features: implemented.
- Automated local suite: last recorded run passed 109 tests and 24 unittest subtests (17 December 2026).
- Public deployment: not yet completed.
- Public multi-user storage: not implemented; the current SQLite collection is local/shared to an app instance.
- Next engineering priorities: update and maintain CI, resolve result-state refresh behaviour on the For You page, improve Hybrid table presentation for missing values, then design persistent per-user storage before public multi-user deployment.
