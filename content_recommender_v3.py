
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


print("Content Recommender V3 imported successfully!")


# ==================================================
# STEP 1: BUILD SEPARATE TITLE AND GENRE MODELS
# ==================================================

def build_separated_feature_model(movies):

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

    # Clean movie titles.
    title_features = (
        movies["title"]
        .fillna("")
        .astype(str)
        .str.replace(r"\(\d{4}\)", "", regex=True)
        .str.strip()
    )

    # Clean genre information.
    genre_features = (
        movies["genres"]
        .fillna("Unknown")
        .astype(str)
        .replace("(no genres listed)", "Unknown")
        .str.replace("|", " ", regex=False)
        .str.lower()
        .str.strip()
    )

    # Separate title vectorizer.
    title_vectorizer = TfidfVectorizer(
        token_pattern=r"(?u)\b(?:\w{2,}|[0-9])\b"
    )

    title_matrix = title_vectorizer.fit_transform(
        title_features
    )

    # Separate genre vectorizer.
    genre_vectorizer = TfidfVectorizer(
        token_pattern=r"(?u)\b(?:\w{2,}|[0-9])\b"
    )

    genre_matrix = genre_vectorizer.fit_transform(
        genre_features
    )

    return (
        title_vectorizer,
        title_matrix,
        genre_vectorizer,
        genre_matrix
    )


# ==================================================
# STEP 2: GENERATE RECOMMENDATIONS
# ==================================================

def recommend_movies_v3(
    movie_title,
    movies,
    title_matrix,
    genre_matrix,
    top_n=10,
    genre_weight=0.70
):

    # Validate movie title.
    if (
        not isinstance(movie_title, str)
        or not movie_title.strip()
    ):
        raise ValueError(
            "Please provide a valid movie title."
        )

    # Validate recommendation count.
    if (
        not isinstance(top_n, int)
        or isinstance(top_n, bool)
        or top_n <= 0
    ):
        raise ValueError(
            "top_n must be a positive integer."
        )

    # Validate genre weight.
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

    # Validate matrix dimensions.
    if (
        title_matrix.shape[0] != len(movies)
        or genre_matrix.shape[0] != len(movies)
    ):
        raise ValueError(
            "Feature matrices must match the movie dataset."
        )

    # Find selected movie.
    matching_indices = np.flatnonzero(
        movies["title"].eq(movie_title).to_numpy()
    )

    if len(matching_indices) == 0:
        raise ValueError(
            f"Movie '{movie_title}' not found."
        )

    movie_index = matching_indices[0]

    # Calculate title similarity.
    title_scores = cosine_similarity(
        title_matrix[movie_index],
        title_matrix
    ).flatten()

    # Calculate genre similarity.
    genre_scores = cosine_similarity(
        genre_matrix[movie_index],
        genre_matrix
    ).flatten()

    # Combine separate similarity scores.
    title_weight = 1.0 - genre_weight

    final_scores = (
        title_weight * title_scores
        + genre_weight * genre_scores
    )

    # Exclude selected movie.
    candidate_indices = np.arange(len(movies))

    candidate_indices = candidate_indices[
        candidate_indices != movie_index
    ]

    # Create result table.
    recommendations = movies.iloc[
        candidate_indices
    ][["movieId", "title"]].copy()

    recommendations["title_similarity"] = (
        title_scores[candidate_indices]
    )

    recommendations["genre_similarity"] = (
        genre_scores[candidate_indices]
    )

    recommendations["similarity_score"] = (
        final_scores[candidate_indices]
    )

    # Stable ranking.
    recommendations = recommendations.sort_values(
        ["similarity_score", "title"],
        ascending=[False, True],
        kind="mergesort"
    )

    return recommendations.head(
        top_n
    ).reset_index(drop=True)
