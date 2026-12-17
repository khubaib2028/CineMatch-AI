# 🎬 CineMatch AI

**A machine-learning movie discovery and recommendation app.**

Discover movies through content similarity, community rating patterns, and a hybrid recommendation approach.

[![Tests](https://github.com/khubaib2028/CineMatch-AI/actions/workflows/tests.yml/badge.svg)](https://github.com/khubaib2028/CineMatch-AI/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![SQLite](https://img.shields.io/badge/Database-SQLite-003B57?logo=sqlite&logoColor=white)

🚀 **Live Demo:** [Launch CineMatch AI](https://cinematch-ai-bgbfc9jtjylak98v2aalsc.streamlit.app/)

> **Project status:** CineMatch AI is publicly deployed on Streamlit Community Cloud. It provides content-based, collaborative, and hybrid movie recommendations. This is a movie discovery tool, not a movie-streaming service.

## Overview

CineMatch AI is a Python application built around the **MovieLens Latest Small** dataset. It helps users explore movies and generate recommendations using complementary recommendation techniques.

The project covers an end-to-end machine-learning workflow: data exploration, feature engineering, recommendation modelling, offline evaluation, application development, automated testing, and version control.

## Features

- **Content-based recommendations** — TF-IDF features from movie titles and genres, ranked with cosine similarity.
- **Personalized recommendations** — user-based collaborative filtering from MovieLens rating histories.
- **Hybrid recommendations** — combines content similarity and collaborative predictions with adjustable weights and available-signal scoring.
- **Recommendation explanations** — surfaces shared genres and matching text features.
- **Movie discovery** — title search, genre and year filters, and a Surprise Me selection.
- **Personal library** — save favourites and a collection using SQLite.
- **Cinematic artwork** — locally generated, deterministic CSS illustrations styled by genre. These are original CineMatch visuals, not official movie posters.
- **Evaluation research** — experiments compare ranking quality and catalogue coverage using Precision@K, Recall@K, NDCG@K, and paired user-level analysis.

## Application pages

| Page | Purpose |
|---|---|
| Home | Select a movie, discover similar titles, and save movies |
| For You | Explore recommendations for a selected MovieLens user profile |
| Hybrid | Combine content and collaborative signals with adjustable weights |
| Explore | Search by title and filter by genre or release year |
| Genres | Browse the catalogue by genre |
| Favourites | Review and manage favourite movies |
| My Collection | Manage the saved movie list |

The For You page uses anonymized MovieLens user IDs as example profiles. It is not a user-account or login system.

## How recommendations work

### 1. Content-based filtering

Movie titles and genre metadata are cleaned and combined into text features. A TF-IDF vectorizer converts those features into sparse vectors. Cosine similarity ranks movies that are close to the selected title in this feature space.

### 2. Collaborative filtering

A user–movie rating matrix is built from MovieLens ratings. User rating patterns are mean-centred, user similarities are calculated, and ratings from similar users are used to estimate scores for movies the selected user has not rated.

### 3. Hybrid recommendation

The hybrid recommender creates candidate lists from both models, combines them, excludes the selected and already-rated movies, and calculates a weighted score using only the signals available for each candidate. Missing collaborative predictions are not presented as actual ratings.

**Score interpretation:** A content match percentage is a similarity score, not a movie rating or a probability that someone will like the movie. Collaborative predicted ratings are estimates, not actual user ratings.

## Evaluation and model-selection notes

The repository contains reproducible scripts and CSV results for the 20-day development process. The experiments deliberately distinguish exploratory candidates from the model used by the application.

- In the five-split Day 19 comparison, user-based collaborative filtering had a mean NDCG@10 of **0.18966**, while the original 25% content / 75% collaborative hybrid had **0.18072**. The hybrid offered a different catalogue-coverage trade-off; it was not claimed to outperform collaborative filtering on ranking quality.
- Multi-seed user-profile content experiments improved on the single-seed content baseline in the evaluated setup, but the profile-hybrid experiment did not establish an improvement over the original hybrid.
- The Day 20 10-seed profile result is a **single-split experimental result**, not a production-model selection. Further validation is needed before integrating it.

These are offline results on one MovieLens development dataset. Repeated splits and user-level confidence intervals do not establish performance on other datasets or real-world users. Full methodology, tables, caveats, and the day-by-day build history are preserved in the [Development and Evaluation Log](docs/DEVELOPMENT_LOG.md).

## Tech stack

| Area | Tools |
|---|---|
| Language | Python |
| Data processing | Pandas, NumPy |
| Machine learning | scikit-learn |
| Web application | Streamlit |
| Local persistence | SQLite |
| Testing | pytest and Python unittest-compatible tests |
| Notebooks | Jupyter |
| Version control | Git and GitHub |

## Repository structure

```text
CineMatch-AI/
├── .github/workflows/tests.yml       # Automated test workflow
├── .streamlit/config.toml            # Streamlit theme
├── data/README.txt                   # MovieLens dataset information
├── notebooks/                        # Data exploration and preprocessing
├── app.py                             # Streamlit application
├── dataset_setup.py                  # Downloads missing MovieLens CSV files
├── recommender.py                     # TF-IDF content recommender
├── collaborative_recommender.py       # User-based collaborative filtering
├── hybrid_recommender.py              # Hybrid recommendation logic
├── movie_insights.py                  # Movie details and explanations
├── cinematic_artwork.py               # Original CSS artwork generator
├── collection_manager.py              # SQLite favourites and collection
├── evaluate_*.py                      # Offline evaluation scripts
├── test_*.py                          # Automated tests
├── day*_*.csv                         # Evaluation outputs and diagnostics
├── requirements.txt                   # Application dependencies
├── requirements-dev.txt               # Test/development dependencies
├── docs/DEVELOPMENT_LOG.md            # Detailed project and evaluation notes
└── README.md
```

The MovieLens CSV files and local SQLite database are intentionally not committed. The application creates its local database automatically.

## Run locally

### Requirements

- Python 3.12 or newer is recommended.
- Git.
- The MovieLens Latest Small dataset.

### 1. Clone the repository

```bash
git clone https://github.com/khubaib2028/CineMatch-AI.git
cd CineMatch-AI
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

For the application:

```bash
python -m pip install -r requirements.txt
```

For development and tests:

```bash
python -m pip install -r requirements-dev.txt
```

### 4. Prepare the MovieLens dataset

CineMatch AI uses the **MovieLens Latest Small** dataset from [GroupLens](https://grouplens.org/datasets/movielens/latest/). The `dataset_setup.py` helper automatically downloads the required `movies.csv` and `ratings.csv` files into `data/` when they are missing or empty. You do not need to commit the dataset files to GitHub.

The Home, Explore, and Genres pages require `movies.csv`. The For You and Hybrid pages also require `ratings.csv`.

To prepare the dataset manually instead, download and extract the MovieLens Latest Small archive and place the CSV files in the project's `data/` directory.

### 5. Start the application

```bash
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, usually http://localhost:8501.

## Run tests

Run the complete root-level test suite:

```bash
python -m pytest -q
```

The full test suite requires the MovieLens CSV files in `data/`. The GitHub Actions workflow downloads the dataset before running tests.

**Latest recorded local verification (17 December 2026):** 109 tests passed and 24 unittest subtests passed in the working copy. That local run also included additional Commons-artwork test files that are not part of the committed repository. The GitHub Actions workflow will report the result for the tracked repository test suite; check the badge above for that result.

## Data, artwork, and usage notes

- **MovieLens:** The project uses the Latest Small development dataset supplied by GroupLens. Review the dataset's included usage conditions before redistribution or commercial use, and acknowledge GroupLens when presenting results. The project is not endorsed by GroupLens or the University of Minnesota.
- **Artwork:** CineMatch cards are locally generated CSS illustrations based on movie metadata. They are not official posters, film stills, or character artwork.
- **TMDb:** No TMDb API integration is currently used. The application does not rely on an unapproved TMDb API key or poster feed.
- **Privacy:** The current SQLite collection is local to the application instance and is not a secure multi-user account store.

## Known limitations and next steps

- A public demo is available on Streamlit Community Cloud. The deployment is intended as a portfolio demo.
- The MovieLens sample is a research/development dataset, not a live catalogue or a measure of current user preferences.
- Collections are stored in one local SQLite database. Authentication, per-user data isolation, and a persistent multi-user database are required before a public multi-user deployment.
- Recommendation quality should be validated on additional datasets and protocols before making broader performance claims.
- Missing MovieLens CSV files are downloaded automatically at startup. Favourites and collections use a local SQLite database; data persistence across hosted app restarts is not guaranteed. Authentication, per-user data isolation, and persistent shared storage would be needed before offering this as a production multi-user service.

## Author

**Khubaib Alam**

- GitHub: [@khubaib2028](https://github.com/khubaib2028)
- LinkedIn: [Khubaib Alam](https://www.linkedin.com/in/khubaib454/)

---

Built as an educational and portfolio project to explore practical recommendation systems and machine learning.
