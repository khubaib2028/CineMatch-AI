
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics.pairwise import cosine_similarity


print("Content Recommender V4 imported successfully!")


# ==================================================
# STEP 1: BUILD TITLE TF-IDF AND GENRE BINARY MODEL
# ==================================================

def build_jaccard_model(movies):

    required_columns = {
        "movieId",
        "title",
        "genres"
    }

    if not required_columns.issubset(movies.columns):
        raise ValueError(
            "Movies dataset must contain movieId, title and genres."
        )

    movies = movies.copy()

    # ----------------------------------------------
    # TITLE FEATURES
    # ----------------------------------------------

    title_features = (
        movies["title"]
        .fillna("")
        .astype(str)
        .str.replace(r"\(\d{4}\)", "", regex=True)
        .str.strip()
    )

    title_vectorizer = TfidfVectorizer(
        token_pattern=r"(?u)\b(?:\w{2,}|[0-9])\b"
    )

    title_matrix = title_vectorizer.fit_transform(
        title_features
    )

    # ----------------------------------------------
    # GENRE FEATURES
    # ----------------------------------------------

    genre_sets = []

    for genre_text in movies["genres"].fillna("").astype(str):

        genres = {
            genre.strip()
            for genre in genre_text.split("|")
            if genre.strip()
            and genre.strip().lower() not in {
                "unknown",
                "(no genres listed)"
            }
        }

        genre_sets.append(sorted(genres))

    # Convert genres into binary feature vectors.
    genre_encoder = MultiLabelBinarizer(
        sparse_output=True
    )

    genre_matrix = genre_encoder.fit_transform(
        genre_sets
    ).tocsr()

    return (
        title_vectorizer,
        title_matrix,
        genre_encoder,
        genre_matrix
    )


# ==================================================
# STEP 2: CALCULATE JACCARD SIMILARITY
# ==================================================

def calculate_genre_jaccard(
    genre_matrix,
    movie_index
):

    if not 0 <= movie_index < genre_matrix.shape[0]:
        raise ValueError("Invalid movie index.")

    # Count common genres using sparse matrix multiplication.
    intersection = (
        genre_matrix @ genre_matrix[movie_index].T
    )

    intersection = np.asarray(
        intersection.toarray()
    ).ravel()

    # Count genres in each movie.
    genre_counts = np.asarray(
        genre_matrix.sum(axis=1)
    ).ravel()

    seed_genre_count = genre_counts[movie_index]

    # Jaccard union = A + B - intersection.
    union = (
        genre_counts
        + seed_genre_count
        - intersection
    )

    # Calculate Jaccard similarity.
    similarity = np.divide(
        intersection,
        union,
        out=np.zeros(
            len(genre_counts),
            dtype=float
        ),
        where=union > 0
    )

    return similarity


# ==================================================
# STEP 3: GENERATE RECOMMENDATIONS
# ==================================================

def recommend_movies_v4(
    movie_title,
    movies,
    title_matrix,
    genre_matrix,
    top_n=10,
    genre_weight=0.50
):

    # ----------------------------------------------
    # VALIDATE MOVIE TITLE
    # ----------------------------------------------

    if (
        not isinstance(movie_title, str)
        or not movie_title.strip()
    ):
        raise ValueError(
            "Please provide a valid movie title."
        )

    # ----------------------------------------------
    # VALIDATE TOP N
    # ----------------------------------------------

    if (
        not isinstance(top_n, int)
        or isinstance(top_n, bool)
        or top_n <= 0
    ):
        raise ValueError(
            "top_n must be a positive integer."
        )

    # ----------------------------------------------
    # VALIDATE GENRE WEIGHT
    # ----------------------------------------------

    if (
        isinstance(genre_weight, bool)
        or not isinstance(
            genre_weight,
            (int, float, np.integer, np.floating)
        )
        or not np.isfinite(genre_weight)
        or not 0.0 <= genre_weight <= 1.0
    ):
        raise ValueError(
            "genre_weight must be between 0 and 1."
        )

    if (
        title_matrix.shape[0] != len(movies)
        or genre_matrix.shape[0] != len(movies)
    ):
        raise ValueError(
            "Feature matrices must match the movie dataset."
        )

    # ----------------------------------------------
    # FIND SELECTED MOVIE
    # ----------------------------------------------

    matching_indices = np.flatnonzero(
        movies["title"].eq(movie_title).to_numpy()
    )

    if len(matching_indices) == 0:

        raise ValueError(
            f"Movie '{movie_title}' not found."
        )

    movie_index = matching_indices[0]

    # ----------------------------------------------
    # TITLE COSINE SIMILARITY
    # ----------------------------------------------

    title_scores = cosine_similarity(
        title_matrix[movie_index],
        title_matrix
    ).flatten()

    # ----------------------------------------------
    # GENRE JACCARD SIMILARITY
    # ----------------------------------------------

    genre_scores = calculate_genre_jaccard(
        genre_matrix,
        movie_index
    )

    # ----------------------------------------------
    # COMBINE SIMILARITY SCORES
    # ----------------------------------------------

    title_weight = 1.0 - genre_weight

    final_scores = (
        title_weight * title_scores
        + genre_weight * genre_scores
    )

    # ----------------------------------------------
    # EXCLUDE SELECTED MOVIE
    # ----------------------------------------------

    candidate_indices = np.arange(len(movies))

    candidate_indices = candidate_indices[
        candidate_indices != movie_index
    ]

    # ----------------------------------------------
    # CREATE RESULTS
    # ----------------------------------------------

    recommendations = movies.iloc[
        candidate_indices
    ][["movieId", "title"]].copy()

    recommendations["title_similarity"] = (
        title_scores[candidate_indices]
    )

    recommendations["genre_jaccard"] = (
        genre_scores[candidate_indices]
    )

    recommendations["similarity_score"] = (
        final_scores[candidate_indices]
    )

    # ----------------------------------------------
    # STABLE RANKING
    # ----------------------------------------------

    recommendations = recommendations.sort_values(
        ["similarity_score", "title"],
        ascending=[False, True],
        kind="mergesort"
    )

    return recommendations.head(
        top_n
    ).reset_index(drop=True)
