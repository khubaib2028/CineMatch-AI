
"""
Experimental V3 hybrid recommender for CineMatch AI.

This module combines:
1. V3 content similarity (separate title and genre TF-IDF models)
2. User-based collaborative filtering

It is intentionally separate from the production hybrid_recommender.py.
"""

import numpy as np
import pandas as pd

import content_recommender_v3
import collaborative_recommender


print("Experimental V3 hybrid recommendation libraries imported successfully!")


RESULT_COLUMNS = [
    "movieId",
    "title",
    "title_similarity",
    "genre_similarity",
    "content_similarity",
    "predicted_rating",
    "collaborative_score",
    "similar_users_rated",
    "hybrid_score",
]


def empty_hybrid_v3_results():
    """Return an empty result with the standard V3 hybrid columns."""
    return pd.DataFrame(columns=RESULT_COLUMNS)


def _validate_positive_integer(value, name):
    if (
        not isinstance(value, (int, np.integer))
        or isinstance(value, (bool, np.bool_))
        or value <= 0
    ):
        raise ValueError(f"{name} must be a positive integer.")


def _validate_weight(value, name):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not np.isfinite(value)
        or not 0.0 <= value <= 1.0
    ):
        raise ValueError(f"{name} must be between 0 and 1.")


def rank_hybrid_v3_candidates(
    content_candidates,
    collaborative_candidates,
    movies,
    selected_movie_ids,
    rated_movie_ids,
    top_n=10,
    content_weight=0.5,
):
    """
    Merge independent V3-content and collaborative candidate lists.

    Candidate scores use only signals available for each movie. A missing
    collaborative prediction is never replaced with an artificial rating.
    """
    _validate_positive_integer(top_n, "top_n")
    _validate_weight(content_weight, "content_weight")

    required_content = {"movieId", "content_similarity"}
    required_collaborative = {
        "movieId",
        "predicted_rating",
        "similar_users_rated",
    }

    if not required_content.issubset(content_candidates.columns):
        raise ValueError(
            "Content candidates must contain movieId and content_similarity."
        )

    if not required_collaborative.issubset(
        collaborative_candidates.columns
    ):
        raise ValueError(
            "Collaborative candidates must contain movieId, "
            "predicted_rating and similar_users_rated."
        )

    if not {"movieId", "title"}.issubset(movies.columns):
        raise ValueError("Movies must contain movieId and title.")

    content_columns = [
        column
        for column in [
            "movieId",
            "title_similarity",
            "genre_similarity",
            "content_similarity",
        ]
        if column in content_candidates.columns
    ]

    content = content_candidates[content_columns].copy()
    collaborative = collaborative_candidates[
        [
            "movieId",
            "predicted_rating",
            "similar_users_rated",
        ]
    ].copy()

    content["movieId"] = content["movieId"].astype(int)
    collaborative["movieId"] = collaborative["movieId"].astype(int)

    content = content.drop_duplicates("movieId")
    collaborative = collaborative.drop_duplicates("movieId")

    candidates = pd.merge(
        content,
        collaborative,
        on="movieId",
        how="outer",
        validate="one_to_one",
    )

    if candidates.empty:
        return empty_hybrid_v3_results()

    movie_lookup = (
        movies[["movieId", "title"]]
        .drop_duplicates("movieId")
    )

    candidates = candidates.merge(
        movie_lookup,
        on="movieId",
        how="left",
        validate="many_to_one",
    )

    candidates = candidates.dropna(subset=["title"]).copy()

    if candidates.empty:
        return empty_hybrid_v3_results()

    # Record signal availability before filling missing values.
    candidates["has_content"] = candidates["content_similarity"].notna()
    candidates["has_collaborative"] = (
        candidates["predicted_rating"].notna()
    )

    # Exclude the selected seed movie and all movies rated in training.
    excluded_ids = set(selected_movie_ids) | set(rated_movie_ids)
    candidates = candidates[
        ~candidates["movieId"].astype(int).isin(excluded_ids)
    ].copy()

    if candidates.empty:
        return empty_hybrid_v3_results()

    # Preserve the original Day 15 endpoint behavior.
    if content_weight == 0:
        candidates = candidates[
            candidates["has_collaborative"]
        ].copy()
    elif content_weight == 1:
        candidates = candidates[
            candidates["has_content"]
        ].copy()

    if candidates.empty:
        return empty_hybrid_v3_results()

    # Missing content scores are zero for arithmetic, but their availability
    # flag ensures they receive no content weight.
    candidates["content_similarity"] = (
        candidates["content_similarity"]
        .fillna(0.0)
        .astype(float)
        .clip(0.0, 1.0)
    )

    # Missing collaborative estimates remain NaN.
    candidates["predicted_rating"] = (
        candidates["predicted_rating"]
        .astype(float)
        .clip(0.5, 5.0)
    )

    candidates["similar_users_rated"] = (
        pd.to_numeric(
            candidates["similar_users_rated"],
            errors="coerce",
        )
        .fillna(0)
        .astype(int)
    )

    candidates["collaborative_score"] = (
        (candidates["predicted_rating"] - 0.5) / 4.5
    ).clip(0.0, 1.0)

    content_available = candidates["has_content"].astype(float)
    collaborative_available = (
        candidates["has_collaborative"].astype(float)
    )

    collaborative_weight = 1.0 - float(content_weight)

    numerator = (
        float(content_weight)
        * candidates["content_similarity"]
        * content_available
        +
        collaborative_weight
        * candidates["collaborative_score"].fillna(0.0)
        * collaborative_available
    )

    denominator = (
        float(content_weight) * content_available
        + collaborative_weight * collaborative_available
    )

    candidates["hybrid_score"] = np.divide(
        numerator.to_numpy(dtype=float),
        denominator.to_numpy(dtype=float),
        out=np.zeros(len(candidates), dtype=float),
        where=denominator.to_numpy(dtype=float) > 0.0,
    )

    # Retain V3's component similarities for explainability.
    for column in ["title_similarity", "genre_similarity"]:
        if column not in candidates.columns:
            candidates[column] = np.nan

    candidates = candidates.sort_values(
        ["hybrid_score", "similar_users_rated", "title"],
        ascending=[False, False, True],
        kind="mergesort",
    )

    return (
        candidates[RESULT_COLUMNS]
        .head(top_n)
        .reset_index(drop=True)
    )


def recommend_hybrid_v3(
    selected_movie,
    user_id,
    movies,
    title_matrix,
    genre_matrix,
    rating_matrix,
    user_means,
    user_similarity,
    top_n=10,
    min_support=5,
    neighbor_count=20,
    regularization=1.0,
    content_weight=0.5,
    genre_weight=0.5,
):
    """
    Generate experimental V3 hybrid recommendations for one user and seed.

    The function does not modify the production recommender modules.
    """
    if not isinstance(selected_movie, str) or not selected_movie.strip():
        raise ValueError("Please provide a valid movie title.")

    _validate_positive_integer(top_n, "top_n")
    _validate_weight(content_weight, "content_weight")
    _validate_weight(genre_weight, "genre_weight")

    if user_id not in rating_matrix.index:
        raise ValueError(
            f"User ID {user_id} not found in the rating matrix."
        )

    if not {"movieId", "title", "genres"}.issubset(movies.columns):
        raise ValueError(
            "Movies must contain movieId, title and genres."
        )

    selected_rows = movies[movies["title"].eq(selected_movie)]

    if selected_rows.empty:
        raise ValueError(
            f"Movie '{selected_movie}' not found in the dataset."
        )

    selected_movie_id = int(selected_rows.iloc[0]["movieId"])

    rated_movie_ids = set(
        rating_matrix.loc[user_id]
        .dropna()
        .index.astype(int)
    )

    content_results = content_recommender_v3.recommend_movies_v3(
        movie_title=selected_movie,
        movies=movies,
        title_matrix=title_matrix,
        genre_matrix=genre_matrix,
        top_n=len(movies) - 1,
        genre_weight=genre_weight,
    )

    if content_results is None or content_results.empty:
        content_candidates = pd.DataFrame(
            columns=[
                "movieId",
                "title_similarity",
                "genre_similarity",
                "content_similarity",
            ]
        )
    else:
        required = {
            "movieId",
            "title_similarity",
            "genre_similarity",
            "similarity_score",
        }
        if not required.issubset(content_results.columns):
            raise ValueError(
                "V3 content output is missing one or more required columns: "
                f"{sorted(required)}"
            )

        content_candidates = content_results[
            [
                "movieId",
                "title_similarity",
                "genre_similarity",
                "similarity_score",
            ]
        ].rename(
            columns={"similarity_score": "content_similarity"}
        )

        content_candidates = content_candidates.dropna(
            subset=["movieId"]
        ).copy()

        content_candidates["movieId"] = (
            content_candidates["movieId"].astype(int)
        )

        for column in [
            "title_similarity",
            "genre_similarity",
            "content_similarity",
        ]:
            content_candidates[column] = (
                content_candidates[column]
                .astype(float)
                .clip(0.0, 1.0)
            )

        content_candidates = content_candidates.drop_duplicates(
            "movieId"
        )

    collaborative_results = (
        collaborative_recommender.recommend_for_user(
            user_id=user_id,
            rating_matrix=rating_matrix,
            user_means=user_means,
            user_similarity=user_similarity,
            movies=movies,
            top_n=len(movies),
            min_support=min_support,
            neighbor_count=neighbor_count,
            regularization=regularization,
        )
    )

    if collaborative_results is None or collaborative_results.empty:
        collaborative_candidates = pd.DataFrame(
            columns=[
                "movieId",
                "predicted_rating",
                "similar_users_rated",
            ]
        )
    else:
        required = {
            "movieId",
            "predicted_rating",
            "similar_users_rated",
        }
        if not required.issubset(collaborative_results.columns):
            raise ValueError(
                "Collaborative output is missing required columns: "
                f"{sorted(required)}"
            )

        collaborative_candidates = collaborative_results[
            [
                "movieId",
                "predicted_rating",
                "similar_users_rated",
            ]
        ].copy()

        collaborative_candidates["movieId"] = (
            collaborative_candidates["movieId"].astype(int)
        )

        collaborative_candidates["predicted_rating"] = (
            collaborative_candidates["predicted_rating"]
            .astype(float)
            .clip(0.5, 5.0)
        )

        collaborative_candidates["similar_users_rated"] = (
            collaborative_candidates["similar_users_rated"].astype(int)
        )

        collaborative_candidates = (
            collaborative_candidates.drop_duplicates("movieId")
        )

    return rank_hybrid_v3_candidates(
        content_candidates=content_candidates,
        collaborative_candidates=collaborative_candidates,
        movies=movies,
        selected_movie_ids={selected_movie_id},
        rated_movie_ids=rated_movie_ids,
        top_n=top_n,
        content_weight=content_weight,
    )
