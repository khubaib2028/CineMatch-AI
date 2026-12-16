
"""Percentile-rank fusion for CineMatch AI Day 17 experiments.

This module is experimental and does not modify production recommenders.
"""

import numpy as np
import pandas as pd


RESULT_COLUMNS = [
    "movieId",
    "title",
    "content_percentile",
    "collaborative_percentile",
    "similar_users_rated",
    "hybrid_rank_score",
]


def _validate_positive_integer(value, name):
    if (
        not isinstance(value, (int, np.integer))
        or isinstance(value, (bool, np.bool_))
        or value <= 0
    ):
        raise ValueError(f"{name} must be a positive integer.")


def _validate_weight(value):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not np.isfinite(value)
        or not 0.0 <= float(value) <= 1.0
    ):
        raise ValueError("content_weight must be between 0 and 1.")


def empty_rank_fusion_results():
    return pd.DataFrame(columns=RESULT_COLUMNS)


def rank_percentile_fusion(
    content_candidates,
    collaborative_candidates,
    movies,
    selected_movie_ids=None,
    rated_movie_ids=None,
    top_n=10,
    content_weight=0.5,
):
    """Fuse content and collaborative shortlists using within-list percentiles.

    Percentiles are calculated independently within each candidate list.
    Missing model signals are excluded from the weighted denominator, matching
    the available-signal behavior used in the Day 15/Day 17 experiments.
    Tied raw scores receive the same average percentile rank.
    """
    _validate_positive_integer(top_n, "top_n")
    _validate_weight(content_weight)

    selected_movie_ids = set(selected_movie_ids or [])
    rated_movie_ids = set(rated_movie_ids or [])

    if not {"movieId", "content_similarity"}.issubset(
        content_candidates.columns
    ):
        raise ValueError(
            "Content candidates must contain movieId and content_similarity."
        )

    required_cf = {"movieId", "predicted_rating", "similar_users_rated"}
    if not required_cf.issubset(collaborative_candidates.columns):
        raise ValueError(
            "Collaborative candidates must contain movieId, predicted_rating "
            "and similar_users_rated."
        )

    if not {"movieId", "title"}.issubset(movies.columns):
        raise ValueError("Movies must contain movieId and title.")

    content = content_candidates[["movieId", "content_similarity"]].copy()
    cf = collaborative_candidates[
        ["movieId", "predicted_rating", "similar_users_rated"]
    ].copy()

    content["movieId"] = pd.to_numeric(
        content["movieId"], errors="raise"
    ).astype(int)

    cf["movieId"] = pd.to_numeric(
        cf["movieId"], errors="raise"
    ).astype(int)

    content["content_similarity"] = pd.to_numeric(
        content["content_similarity"], errors="raise"
    ).astype(float)

    cf["predicted_rating"] = pd.to_numeric(
        cf["predicted_rating"], errors="raise"
    ).astype(float)

    cf["similar_users_rated"] = pd.to_numeric(
        cf["similar_users_rated"], errors="raise"
    ).astype(int)

    if not np.isfinite(content["content_similarity"]).all():
        raise ValueError("Content similarity values must be finite.")

    if not np.isfinite(cf["predicted_rating"]).all():
        raise ValueError("Predicted ratings must be finite.")

    content["content_similarity"] = (
        content["content_similarity"].clip(0.0, 1.0)
    )

    cf["predicted_rating"] = (
        cf["predicted_rating"].clip(0.5, 5.0)
    )

    content = content.drop_duplicates("movieId")
    cf = cf.drop_duplicates("movieId")

    # Calculate percentile ranks independently within each source shortlist.
    # Higher raw scores receive higher percentiles.
    # Tied scores receive average percentile ranks.

    if not content.empty:
        content["content_percentile"] = (
            content["content_similarity"].rank(
                method="average",
                ascending=True,
                pct=True,
            )
        )
    else:
        content["content_percentile"] = pd.Series(dtype=float)

    if not cf.empty:
        cf["collaborative_percentile"] = (
            cf["predicted_rating"].rank(
                method="average",
                ascending=True,
                pct=True,
            )
        )
    else:
        cf["collaborative_percentile"] = pd.Series(dtype=float)

    # Union of independent candidate lists.
    candidates = content[
        ["movieId", "content_percentile"]
    ].merge(
        cf[
            [
                "movieId",
                "collaborative_percentile",
                "similar_users_rated",
            ]
        ],
        on="movieId",
        how="outer",
        validate="one_to_one",
    )

    if candidates.empty:
        return empty_rank_fusion_results()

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
        return empty_rank_fusion_results()

    # Track signal availability before calculating weighted scores.
    candidates["has_content"] = (
        candidates["content_percentile"].notna()
    )

    candidates["has_collaborative"] = (
        candidates["collaborative_percentile"].notna()
    )

    # Exclude selected movie and previously rated movies.
    excluded = selected_movie_ids | rated_movie_ids

    candidates = candidates[
        ~candidates["movieId"].astype(int).isin(excluded)
    ].copy()

    content_weight = float(content_weight)
    collaborative_weight = 1.0 - content_weight

    # Handle endpoint weight combinations.
    if content_weight == 0.0:
        candidates = candidates[
            candidates["has_collaborative"]
        ].copy()

    elif content_weight == 1.0:
        candidates = candidates[
            candidates["has_content"]
        ].copy()

    if candidates.empty:
        return empty_rank_fusion_results()

    content_available = (
        candidates["has_content"].astype(float)
    )

    collaborative_available = (
        candidates["has_collaborative"].astype(float)
    )

    # Available-signal weighted percentile fusion.
    numerator = (
        content_weight
        * candidates["content_percentile"].fillna(0.0)
        * content_available
        +
        collaborative_weight
        * candidates["collaborative_percentile"].fillna(0.0)
        * collaborative_available
    )

    denominator = (
        content_weight * content_available
        +
        collaborative_weight * collaborative_available
    )

    candidates["hybrid_rank_score"] = np.divide(
        numerator.to_numpy(dtype=float),
        denominator.to_numpy(dtype=float),
        out=np.zeros(len(candidates), dtype=float),
        where=denominator.to_numpy(dtype=float) > 0.0,
    )

    candidates["similar_users_rated"] = (
        candidates["similar_users_rated"]
        .fillna(0)
        .astype(int)
    )

    candidates = candidates.sort_values(
        [
            "hybrid_rank_score",
            "similar_users_rated",
            "title",
        ],
        ascending=[False, False, True],
        kind="mergesort",
    )

    return (
        candidates[RESULT_COLUMNS]
        .head(top_n)
        .reset_index(drop=True)
    )
