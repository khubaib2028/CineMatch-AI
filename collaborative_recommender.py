
# Import required libraries

import pandas as pd
import numpy as np

from sklearn.metrics.pairwise import cosine_similarity


print("Collaborative filtering libraries imported successfully!")


# --------------------------------------------------
# BUILD USER-BASED COLLABORATIVE FILTERING MODEL
# --------------------------------------------------

def build_collaborative_model(ratings):

    """Build a user similarity model from movie ratings."""

    required_columns = {"userId", "movieId", "rating"}

    if not required_columns.issubset(ratings.columns):
        raise ValueError(
            "Ratings dataset must contain userId, movieId and rating."
        )

    if ratings[list(required_columns)].isnull().any().any():
        raise ValueError("Ratings dataset contains missing values.")

    if ratings.duplicated(["userId", "movieId"]).any():
        raise ValueError("Duplicate user-movie ratings were found.")

    # Create User-Movie Rating Matrix

    rating_matrix = ratings.pivot(
        index="userId",
        columns="movieId",
        values="rating"
    )

    # Calculate average rating for each user

    user_means = rating_matrix.mean(axis=1)

    # Center ratings around user averages

    centered_ratings = rating_matrix.sub(
        user_means,
        axis=0
    ).fillna(0)

    # Calculate cosine similarity between users

    similarity_values = cosine_similarity(centered_ratings)

    user_similarity = pd.DataFrame(
        similarity_values,
        index=rating_matrix.index,
        columns=rating_matrix.index
    )

    return rating_matrix, user_means, user_similarity


# --------------------------------------------------
# GENERATE PERSONALIZED MOVIE RECOMMENDATIONS
# --------------------------------------------------

def recommend_for_user(
    user_id,
    rating_matrix,
    user_means,
    user_similarity,
    movies,
    top_n=10,
    min_support=5,
    neighbor_count=20,
    regularization=1.0
):

    """Generate recommendations using similar users' ratings."""

    # Validate user ID

    if (
        not isinstance(user_id, (int, np.integer))
        or isinstance(user_id, (bool, np.bool_))
    ):
        raise ValueError("user_id must be an integer.")

    if user_id not in rating_matrix.index:
        raise ValueError(f"User ID {user_id} not found.")

    # Validate recommendation count

    if (
        not isinstance(top_n, int)
        or isinstance(top_n, bool)
        or top_n <= 0
    ):
        raise ValueError("top_n must be a positive integer.")

    # Validate minimum support

    if (
        not isinstance(min_support, int)
        or isinstance(min_support, bool)
        or min_support <= 0
    ):
        raise ValueError("min_support must be a positive integer.")

    # Validate neighbour count

    if (
        not isinstance(neighbor_count, int)
        or isinstance(neighbor_count, bool)
        or neighbor_count <= 0
    ):
        raise ValueError("neighbor_count must be a positive integer.")

    # Validate regularization

    if (
        not isinstance(regularization, (int, float, np.integer, np.floating))
        or isinstance(regularization, (bool, np.bool_))
        or not np.isfinite(regularization)
        or regularization < 0
    ):
        raise ValueError("regularization must be a non-negative number.")

    # Find similar users

    neighbors = user_similarity.loc[user_id].drop(user_id)

    neighbors = neighbors[
        neighbors > 0
    ].nlargest(neighbor_count)

    if neighbors.empty:
        return pd.DataFrame(
            columns=[
                "movieId",
                "title",
                "predicted_rating",
                "similar_users_rated"
            ]
        )

    # Get ratings from similar users

    neighbor_ratings = rating_matrix.loc[neighbors.index]

    # Calculate rating deviations

    neighbor_means = user_means.loc[neighbors.index]

    deviations = neighbor_ratings.sub(
        neighbor_means,
        axis=0
    ).fillna(0)

    # Calculate weighted prediction components

    numerator = deviations.mul(
        neighbors,
        axis=0
    ).sum(axis=0)

    rated_mask = neighbor_ratings.notna()

    denominator = rated_mask.mul(
        neighbors.abs(),
        axis=0
    ).sum(axis=0)

    # Count supporting users

    support = rated_mask.sum(axis=0)

    # Calculate regularized predicted ratings

    predictions = (
        user_means.loc[user_id]
        + numerator / (denominator + regularization)
    )

    # Consider only movies the target user has not rated

    unrated_mask = rating_matrix.loc[user_id].isna()

    candidate_mask = (
        unrated_mask
        & (support >= min_support)
    )

    predictions = predictions[candidate_mask].dropna()

    if predictions.empty:
        return pd.DataFrame(
            columns=[
                "movieId",
                "title",
                "predicted_rating",
                "similar_users_rated"
            ]
        )

    # Keep predicted values within the MovieLens rating scale

    predictions = predictions.clip(0.5, 5.0)

    # Build recommendation DataFrame

    recommendations = pd.DataFrame({
        "movieId": predictions.index,
        "predicted_rating": predictions.values,
        "similar_users_rated": support.loc[predictions.index].values
    })

    # Add movie titles

    recommendations = recommendations.merge(
        movies[["movieId", "title"]],
        on="movieId",
        how="inner"
    )

    # Sort by predicted rating and supporting users

    recommendations = recommendations.sort_values(
        ["predicted_rating", "similar_users_rated"],
        ascending=[False, False]
    )

    return recommendations.head(top_n).reset_index(drop=True)
