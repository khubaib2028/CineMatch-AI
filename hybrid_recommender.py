
# Import required libraries

import numpy as np
import pandas as pd

import recommender
import collaborative_recommender


print("Hybrid recommendation libraries imported successfully!")


# --------------------------------------------------
# EMPTY RESULT HELPER
# --------------------------------------------------

def empty_hybrid_results():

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

    Candidate generation uses the UNION of both models.

    Scores are combined using available-signal weighted
    normalization. Missing model predictions are not replaced
    with artificial scores.

    Already-rated movies and the selected movie are excluded.
    """

    # --------------------------------------------------
    # VALIDATE CONTENT WEIGHT
    # --------------------------------------------------

    if (
        not isinstance(
            content_weight,
            (int, float, np.integer, np.floating)
        )
        or isinstance(content_weight, (bool, np.bool_))
        or not np.isfinite(content_weight)
        or not 0 <= content_weight <= 1
    ):
        raise ValueError(
            "content_weight must be between 0 and 1."
        )

    # --------------------------------------------------
    # VALIDATE RECOMMENDATION COUNT
    # --------------------------------------------------

    if (
        not isinstance(top_n, int)
        or isinstance(top_n, bool)
        or top_n <= 0
    ):
        raise ValueError(
            "top_n must be a positive integer."
        )

    # --------------------------------------------------
    # VALIDATE USER
    # --------------------------------------------------

    if user_id not in rating_matrix.index:

        raise ValueError(
            f"User ID {user_id} not found in the rating matrix."
        )

    # --------------------------------------------------
    # GET USER'S RATING INFORMATION
    # --------------------------------------------------

    # Identify movies already rated by the user.

    rated_movie_ids = set(
        rating_matrix.loc[user_id]
        .dropna()
        .index.astype(int)
    )

    # Identify the selected movie ID.

    selected_movie_rows = movies[
        movies["title"] == selected_movie
    ]

    if selected_movie_rows.empty:

        raise ValueError(
            f"Movie '{selected_movie}' not found in the dataset."
        )

    selected_movie_ids = set(
        selected_movie_rows["movieId"].astype(int)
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

        content_results = pd.DataFrame(
            columns=["movieId", "content_similarity"]
        )

    else:

        # Attach MovieLens IDs.

        movie_lookup = movies[
            ["movieId", "title"]
        ].drop_duplicates("title")

        content_results = content_results.merge(
            movie_lookup,
            on="title",
            how="left",
            validate="many_to_one"
        )

        if "similarity_score" not in content_results.columns:

            raise ValueError(
                "Content recommender output must contain 'similarity_score'."
            )

        content_results = content_results[
            ["movieId", "similarity_score"]
        ].rename(
            columns={
                "similarity_score": "content_similarity"
            }
        )

        content_results = content_results.dropna(
            subset=["movieId"]
        )

        content_results["movieId"] = (
            content_results["movieId"].astype(int)
        )

        content_results["content_similarity"] = (
            content_results["content_similarity"]
            .astype(float)
            .clip(0.0, 1.0)
        )

        content_results = content_results.drop_duplicates(
            subset=["movieId"]
        )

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

    if collaborative_results is None or collaborative_results.empty:

        collaborative_results = pd.DataFrame(
            columns=[
                "movieId",
                "predicted_rating",
                "similar_users_rated"
            ]
        )

    else:

        collaborative_results = collaborative_results[
            [
                "movieId",
                "predicted_rating",
                "similar_users_rated"
            ]
        ].copy()

        collaborative_results["movieId"] = (
            collaborative_results["movieId"].astype(int)
        )

        collaborative_results["predicted_rating"] = (
            collaborative_results["predicted_rating"]
            .astype(float)
            .clip(0.5, 5.0)
        )

        collaborative_results["similar_users_rated"] = (
            collaborative_results["similar_users_rated"].astype(int)
        )

        collaborative_results = collaborative_results.drop_duplicates(
            subset=["movieId"]
        )

    # --------------------------------------------------
    # COMBINE CANDIDATES USING UNION
    # --------------------------------------------------

    hybrid_results = pd.merge(
        content_results,
        collaborative_results,
        on="movieId",
        how="outer",
        validate="one_to_one"
    )

    if hybrid_results.empty:
        return empty_hybrid_results()

    # --------------------------------------------------
    # RESTORE MOVIE TITLES AFTER UNION MERGE
    # --------------------------------------------------

    # Add the title back from the original MovieLens movie table.

    movie_lookup = movies[
        ["movieId", "title"]
    ].drop_duplicates("movieId")

    hybrid_results = hybrid_results.merge(
        movie_lookup,
        on="movieId",
        how="left",
        validate="many_to_one"
    )

    hybrid_results = hybrid_results.dropna(
        subset=["title"]
    )

    if hybrid_results.empty:
        return empty_hybrid_results()

    # Remember which model actually generated each candidate.
    # These flags must be created BEFORE filling or transforming scores.

    hybrid_results["has_content"] = (
        hybrid_results["content_similarity"].notna()
    )

    hybrid_results["has_collaborative"] = (
        hybrid_results["predicted_rating"].notna()
    )

    # --------------------------------------------------
    # HANDLE EXTREME WEIGHT COMBINATIONS
    # --------------------------------------------------

    # At 0% content, only collaborative candidates are eligible.

    if content_weight == 0:

        hybrid_results = hybrid_results[
            hybrid_results["has_collaborative"]
        ].copy()

    # At 100% content, only content candidates are eligible.

    elif content_weight == 1:

        hybrid_results = hybrid_results[
            hybrid_results["has_content"]
        ].copy()

    if hybrid_results.empty:
        return empty_hybrid_results()

    # --------------------------------------------------
    # EXCLUDE SELECTED AND ALREADY-RATED MOVIES
    # --------------------------------------------------

    excluded_movie_ids = (
        rated_movie_ids | selected_movie_ids
    )

    hybrid_results = hybrid_results[
        ~hybrid_results["movieId"].astype(int).isin(
            excluded_movie_ids
        )
    ].copy()

    if hybrid_results.empty:
        return empty_hybrid_results()

    # --------------------------------------------------
    # HANDLE MISSING CONTENT SIMILARITY
    # --------------------------------------------------

    # Missing content similarity is represented as zero for arithmetic.
    # The has_content flag ensures it receives no content weight.

    hybrid_results["content_similarity"] = (
        hybrid_results["content_similarity"]
        .fillna(0.0)
        .clip(0.0, 1.0)
    )

    # --------------------------------------------------
    # HANDLE MISSING COLLABORATIVE SCORES
    # --------------------------------------------------

    # Do NOT replace missing predicted ratings with the user's average.
    # A missing value means collaborative filtering did not produce
    # a prediction for this candidate.

    hybrid_results["predicted_rating"] = (
        hybrid_results["predicted_rating"]
        .clip(0.5, 5.0)
    )

    hybrid_results["similar_users_rated"] = (
        hybrid_results["similar_users_rated"]
        .fillna(0)
        .astype(int)
    )

    # Normalize actual collaborative predictions from 0.5-5.0 to 0-1.
    # Missing predictions remain NaN.

    hybrid_results["collaborative_score"] = (
        (hybrid_results["predicted_rating"] - 0.5) / 4.5
    ).clip(0.0, 1.0)

    # --------------------------------------------------
    # CALCULATE AVAILABLE-SIGNAL WEIGHTED SCORE
    # --------------------------------------------------

    collaborative_weight = 1.0 - content_weight

    content_available = (
        hybrid_results["has_content"].astype(float)
    )

    collaborative_available = (
        hybrid_results["has_collaborative"].astype(float)
    )

    # Give each candidate only the weight of signals that exist.

    numerator = (
        content_weight
        * hybrid_results["content_similarity"]
        * content_available
        +
        collaborative_weight
        * hybrid_results["collaborative_score"].fillna(0.0)
        * collaborative_available
    )

    denominator = (
        content_weight * content_available
        + collaborative_weight * collaborative_available
    )

    hybrid_results["hybrid_score"] = np.divide(
        numerator.to_numpy(dtype=float),
        denominator.to_numpy(dtype=float),
        out=np.zeros(len(hybrid_results), dtype=float),
        where=denominator.to_numpy(dtype=float) > 0
    )

    # --------------------------------------------------
    # SORT AND RETURN RESULTS
    # --------------------------------------------------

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
