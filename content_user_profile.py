
"""Multi-seed user-profile content recommendations for CineMatch AI Day 18.

This experimental module builds a content profile from a user's training-set
movies rated at least min_rating. If none qualify, it uses the user's highest-
rated training movies. Recommendations exclude every movie in the supplied
training ratings, avoiding train/test leakage.
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from scipy import sparse


PROFILE_RESULT_COLUMNS = [
    "movieId",
    "title",
    "similarity_score",
    "profile_seed_count",
]


def _validate_positive_integer(value, name):
    if (
        not isinstance(value, (int, np.integer))
        or isinstance(value, (bool, np.bool_))
        or value <= 0
    ):
        raise ValueError(f"{name} must be a positive integer.")


def _validate_min_rating(value):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not np.isfinite(value)
        or not 0.5 <= float(value) <= 5.0
    ):
        raise ValueError("min_rating must be between 0.5 and 5.0.")


def select_profile_movies(
    user_ratings,
    movies,
    min_rating=4.0,
    max_seed_movies=20,
):
    """Select up to max_seed_movies liked training movies for the profile.

    Prefer ratings >= min_rating. If there are none, use all movies tied at the
    user's highest training rating, capped by max_seed_movies. Sorting by
    rating descending and movieId ascending makes selection deterministic.
    """
    _validate_min_rating(min_rating)
    _validate_positive_integer(max_seed_movies, "max_seed_movies")

    required_ratings = {"movieId", "rating"}
    required_movies = {"movieId", "title"}

    if not required_ratings.issubset(user_ratings.columns):
        raise ValueError("user_ratings must contain movieId and rating.")

    if not required_movies.issubset(movies.columns):
        raise ValueError("movies must contain movieId and title.")

    ratings = user_ratings[["movieId", "rating"]].copy()

    ratings["movieId"] = pd.to_numeric(
        ratings["movieId"],
        errors="coerce",
    )

    ratings["rating"] = pd.to_numeric(
        ratings["rating"],
        errors="coerce",
    )

    ratings = ratings.dropna(subset=["movieId", "rating"])
    ratings["movieId"] = ratings["movieId"].astype(int)
    ratings = ratings[ratings["rating"].between(0.5, 5.0)]

    ratings = ratings.groupby(
        "movieId",
        as_index=False,
    )["rating"].max()

    valid_ids = set(
        pd.to_numeric(
            movies["movieId"],
            errors="coerce",
        ).dropna().astype(int)
    )

    ratings = ratings[
        ratings["movieId"].isin(valid_ids)
    ].copy()

    if ratings.empty:
        raise ValueError(
            "No valid training-rated movies are available for the profile."
        )

    liked = ratings[
        ratings["rating"] >= float(min_rating)
    ].copy()

    if liked.empty:
        highest = ratings["rating"].max()
        liked = ratings[
            ratings["rating"] == highest
        ].copy()

    liked = liked.sort_values(
        ["rating", "movieId"],
        ascending=[False, True],
        kind="mergesort",
    ).head(max_seed_movies)

    return liked.reset_index(drop=True)


def recommend_from_user_profile(
    user_ratings,
    movies,
    tfidf_matrix,
    top_n=10,
    min_rating=4.0,
    max_seed_movies=20,
):
    """Recommend movies by cosine similarity to a multi-seed user profile.

    The profile is a rating-weighted average of TF-IDF vectors for selected
    training movies. Movie ratings are weighted by max(rating - (threshold-1),
    0.1), so stronger positive ratings contribute more. All movies appearing
    in user_ratings are excluded from recommendations.
    """
    _validate_positive_integer(top_n, "top_n")
    _validate_min_rating(min_rating)
    _validate_positive_integer(max_seed_movies, "max_seed_movies")

    if not {"movieId", "title"}.issubset(movies.columns):
        raise ValueError("movies must contain movieId and title.")

    if (
        not hasattr(tfidf_matrix, "shape")
        or len(tfidf_matrix.shape) != 2
    ):
        raise ValueError(
            "tfidf_matrix must be a two-dimensional matrix."
        )

    if tfidf_matrix.shape[0] != len(movies):
        raise ValueError(
            "TF-IDF matrix rows must match the movies dataset."
        )

    profile_movies = select_profile_movies(
        user_ratings=user_ratings,
        movies=movies,
        min_rating=min_rating,
        max_seed_movies=max_seed_movies,
    )

    # Map selected MovieLens IDs to row positions in the movie matrix.
    indexed_movies = movies[
        ["movieId"]
    ].copy().reset_index(drop=True)

    indexed_movies["_row_index"] = np.arange(len(indexed_movies))

    seed_rows = profile_movies.merge(
        indexed_movies,
        on="movieId",
        how="inner",
        validate="one_to_one",
    )

    if seed_rows.empty:
        raise ValueError(
            "Selected profile movies could not be mapped to TF-IDF rows."
        )

    row_indices = seed_rows["_row_index"].to_numpy(dtype=int)
    seed_ratings = seed_rows["rating"].to_numpy(dtype=float)

    weights = np.maximum(
        seed_ratings - (float(min_rating) - 1.0),
        0.1,
    )

    seed_matrix = tfidf_matrix[row_indices]

    if sparse.issparse(seed_matrix):
        weighted_sum = seed_matrix.multiply(
            weights.reshape(-1, 1)
        ).sum(axis=0)

        profile_vector = (
            np.asarray(weighted_sum, dtype=float) / weights.sum()
        )

    else:
        dense_seeds = np.asarray(
            seed_matrix,
            dtype=float,
        )

        profile_vector = np.average(
            dense_seeds,
            axis=0,
            weights=weights,
        ).reshape(1, -1)

    if profile_vector.ndim == 1:
        profile_vector = profile_vector.reshape(1, -1)

    scores = cosine_similarity(
        profile_vector,
        tfidf_matrix,
    ).ravel()

    if not np.isfinite(scores).all():
        raise ValueError(
            "Profile similarity calculation produced non-finite scores."
        )

    result = movies[
        ["movieId", "title"]
    ].copy().reset_index(drop=True)

    result["movieId"] = result["movieId"].astype(int)
    result["similarity_score"] = scores
    result["profile_seed_count"] = int(len(seed_rows))

    # Exclude all training-rated items, not just the profile's selected seeds.
    rated_ids = set(
        pd.to_numeric(
            user_ratings["movieId"],
            errors="coerce",
        ).dropna().astype(int).tolist()
    )

    result = result[
        ~result["movieId"].isin(rated_ids)
    ]

    result = result.sort_values(
        ["similarity_score", "title"],
        ascending=[False, True],
        kind="mergesort",
    )

    return (
        result[PROFILE_RESULT_COLUMNS]
        .head(top_n)
        .reset_index(drop=True)
    )
