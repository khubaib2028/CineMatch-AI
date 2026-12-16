
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import content_recommender_v3 as v3


print("Content Recommender V6 imported successfully!")


# ==================================================
# STEP 1: BUILD CHARACTER TF-IDF + GENRE MODEL
# ==================================================

def build_char_ngram_model(movies):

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
    # CLEAN MOVIE TITLES
    # ----------------------------------------------

    title_features = (
        movies["title"]
        .fillna("")
        .astype(str)
        .str.replace(r"\(\d{4}\)", "", regex=True)
        .str.strip()
    )

    # ----------------------------------------------
    # CHARACTER-LEVEL TF-IDF
    # ----------------------------------------------

    char_vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        lowercase=True,
        min_df=1
    )

    char_matrix = char_vectorizer.fit_transform(
        title_features
    )

    # ----------------------------------------------
    # REUSE V3 GENRE REPRESENTATION
    # ----------------------------------------------

    (
        _,
        _,
        genre_vectorizer,
        genre_matrix
    ) = v3.build_separated_feature_model(movies)

    return (
        char_vectorizer,
        char_matrix,
        genre_vectorizer,
        genre_matrix
    )


# ==================================================
# STEP 2: GENERATE RECOMMENDATIONS
# ==================================================

def recommend_movies_v6(
    movie_title,
    movies,
    char_matrix,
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

    # ----------------------------------------------
    # VALIDATE MATRICES
    # ----------------------------------------------

    if (
        char_matrix.shape[0] != len(movies)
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
    # CHARACTER COSINE SIMILARITY
    # ----------------------------------------------

    char_scores = cosine_similarity(
        char_matrix[movie_index],
        char_matrix
    ).flatten()

    # ----------------------------------------------
    # GENRE COSINE SIMILARITY
    # ----------------------------------------------

    genre_scores = cosine_similarity(
        genre_matrix[movie_index],
        genre_matrix
    ).flatten()

    # ----------------------------------------------
    # COMBINE SCORES
    # ----------------------------------------------

    char_weight = 1.0 - genre_weight

    final_scores = (
        char_weight * char_scores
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
    # CREATE RECOMMENDATION RESULTS
    # ----------------------------------------------

    recommendations = movies.iloc[
        candidate_indices
    ][["movieId", "title"]].copy()

    recommendations["character_similarity"] = (
        char_scores[candidate_indices]
    )

    recommendations["genre_similarity"] = (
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

    return (
        recommendations
        .head(top_n)
        .reset_index(drop=True)
    )
