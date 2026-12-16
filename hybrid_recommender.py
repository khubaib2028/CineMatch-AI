
# Import required libraries

import numpy as np
import pandas as pd

import recommender
import collaborative_recommender


print("Hybrid recommendation libraries imported successfully!")


# --------------------------------------------------
# GENERATE HYBRID MOVIE RECOMMENDATIONS
# --------------------------------------------------

def recommend_hybrid(
    selected_movie,
    user_id,
    movies,
    tfidf_matrix,
    rating_matrix,
    user_means,
    user_similarity,
    top_n=10,
    min_support=5,
    neighbor_count=20,
    regularization=1.0,
    content_weight=0.5
):

    """
    Generate hybrid recommendations using content-based
    and user-based collaborative filtering.

    Content similarity and collaborative predicted ratings
    are normalized to a common 0-1 scale before combination.
    """

    # --------------------------------------------------
    # VALIDATE CONTENT WEIGHT
    # --------------------------------------------------

    if (
        not isinstance(content_weight, (int, float, np.integer, np.floating))
        or isinstance(content_weight, (bool, np.bool_))
        or not np.isfinite(content_weight)
        or not 0 <= content_weight <= 1
    ):
        raise ValueError(
            "content_weight must be between 0 and 1."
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

    # --------------------------------------------------
    # CONTENT-BASED RECOMMENDATIONS
    # --------------------------------------------------

    content_results = recommender.recommend_movies(
        selected_movie,
        movies,
        tfidf_matrix,
        top_n=len(movies) - 1
    )

    if content_results is None or content_results.empty:

        return pd.DataFrame(
            columns=[
                "movieId",
                "title",
                "content_similarity",
                "predicted_rating",
                "collaborative_score",
                "similar_users_rated",
                "hybrid_score"
            ]
        )

    # Attach MovieLens IDs to content-based results.

    movie_lookup = movies[
        ["movieId", "title"]
    ].drop_duplicates("title")

    content_results = content_results.merge(
        movie_lookup,
        on="title",
        how="left"
    )

    # Keep only the required content-based information.

    content_results = content_results[
        ["movieId", "similarity_score"]
    ]

    # --------------------------------------------------
    # COLLABORATIVE FILTERING RECOMMENDATIONS
    # --------------------------------------------------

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
            regularization=regularization
        )
    )

    if collaborative_results.empty:

        return pd.DataFrame(
            columns=[
                "movieId",
                "title",
                "content_similarity",
                "predicted_rating",
                "collaborative_score",
                "similar_users_rated",
                "hybrid_score"
            ]
        )

    # --------------------------------------------------
    # COMBINE BOTH RECOMMENDATION RESULTS
    # --------------------------------------------------

    hybrid_results = collaborative_results.merge(
        content_results,
        on="movieId",
        how="inner"
    )

    if hybrid_results.empty:

        return pd.DataFrame(
            columns=[
                "movieId",
                "title",
                "content_similarity",
                "predicted_rating",
                "collaborative_score",
                "similar_users_rated",
                "hybrid_score"
            ]
        )

    # --------------------------------------------------
    # NORMALIZE SCORES
    # --------------------------------------------------

    # TF-IDF cosine similarity is already on a 0-1 scale.

    hybrid_results["content_similarity"] = (
        hybrid_results["similarity_score"].clip(0.0, 1.0)
    )

    # Convert predicted ratings from 0.5-5.0 to 0-1.

    hybrid_results["collaborative_score"] = (
        hybrid_results["predicted_rating"] - 0.5
    ) / 4.5

    hybrid_results["collaborative_score"] = (
        hybrid_results["collaborative_score"].clip(0.0, 1.0)
    )

    # --------------------------------------------------
    # CALCULATE HYBRID SCORE
    # --------------------------------------------------

    collaborative_weight = 1.0 - content_weight

    hybrid_results["hybrid_score"] = (
        content_weight
        * hybrid_results["content_similarity"]
        +
        collaborative_weight
        * hybrid_results["collaborative_score"]
    )

    # --------------------------------------------------
    # SORT AND RETURN RESULTS
    # --------------------------------------------------

    # The content_similarity column already exists.
    # Do not rename similarity_score to content_similarity again.

    hybrid_results = hybrid_results.sort_values(
        ["hybrid_score", "similar_users_rated"],
        ascending=[False, False]
    )

    return hybrid_results[
        [
            "movieId",
            "title",
            "content_similarity",
            "predicted_rating",
            "collaborative_score",
            "similar_users_rated",
            "hybrid_score"
        ]
    ].head(top_n).reset_index(drop=True)
