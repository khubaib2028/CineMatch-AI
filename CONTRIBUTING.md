# Contributing to CineMatch AI

Thanks for taking an interest in CineMatch AI. This repository is an educational movie-recommendation project; contributions should keep model behaviour, evaluation methodology, and data provenance clear.

## Development setup

1. Create and activate a Python virtual environment.
2. Install application and development dependencies:

   ```bash
   python -m pip install -r requirements-dev.txt
   ```

3. Download MovieLens Latest Small and place `movies.csv`, `ratings.csv`, `tags.csv`, and `links.csv` in `data/`.

## Before opening a change

Run the following checks from the repository root:

```bash
python -m py_compile app.py recommender.py collaborative_recommender.py hybrid_recommender.py cinematic_artwork.py
python -m pytest -q
 git diff --check
```

Keep changes focused. Add or update tests when recommendation logic, data handling, or UI integration changes.

## Model and evaluation contributions

- Keep exploratory models separate from the production recommender until evidence supports integration.
- Document dataset, split strategy, relevance threshold, ranking cutoff, random seeds, and candidate-generation method.
- Report ranking quality and catalogue coverage together where relevant.
- Do not describe similarity scores or predicted ratings as guaranteed user preferences.

## Data and secrets

- Do not commit local MovieLens CSV files, SQLite databases, API keys, access tokens, or `.streamlit/secrets.toml`.
- Preserve dataset attribution and review provider terms before redistributing data or artwork.
- CineMatch-generated CSS illustrations must remain clearly distinguished from official film posters.
