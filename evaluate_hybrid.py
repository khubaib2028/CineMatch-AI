
import math
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from recommender import load_movies, build_model, recommend_movies
from collaborative_recommender import (
    build_collaborative_model,
    recommend_for_user
)


# ==========================================
# CONFIGURATION
# ==========================================

TEST_SIZE = 0.20
RANDOM_STATE = 42

TOP_K = 10
RELEVANT_RATING = 4.0

MIN_SUPPORT = 5
NEIGHBOR_COUNT = 20
REGULARIZATION = 1.0

CONTENT_WEIGHTS = [0.0, 0.25, 0.50, 0.75, 1.0]


# ==========================================
# STEP 1: SPLIT RATINGS PER USER
# ==========================================

def split_ratings_per_user(ratings):

    train_parts = []
    test_parts = []

    for user_id, user_data in ratings.groupby("userId"):

        if len(user_data) < 2:
            continue

        user_train, user_test = train_test_split(
            user_data,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE
        )

        train_parts.append(user_train)
        test_parts.append(user_test)

    train_ratings = pd.concat(
        train_parts,
        ignore_index=True
    )

    test_ratings = pd.concat(
        test_parts,
        ignore_index=True
    )

    return train_ratings, test_ratings


# ==========================================
# STEP 2: RANKING METRICS
# ==========================================

def precision_at_k(recommended_ids, relevant_ids, k):

    recommended_ids = recommended_ids[:k]

    hits = sum(
        movie_id in relevant_ids
        for movie_id in recommended_ids
    )

    return hits / k


def recall_at_k(recommended_ids, relevant_ids, k):

    if not relevant_ids:
        return 0.0

    recommended_ids = recommended_ids[:k]

    hits = sum(
        movie_id in relevant_ids
        for movie_id in recommended_ids
    )

    return hits / len(relevant_ids)


def ndcg_at_k(recommended_ids, relevant_ids, k):

    recommended_ids = recommended_ids[:k]

    dcg = 0.0

    for rank, movie_id in enumerate(recommended_ids):

        if movie_id in relevant_ids:
            dcg += 1 / math.log2(rank + 2)

    ideal_hits = min(len(relevant_ids), k)

    if ideal_hits == 0:
        return 0.0

    ideal_dcg = sum(
        1 / math.log2(rank + 2)
        for rank in range(ideal_hits)
    )

    return dcg / ideal_dcg


# ==========================================
# STEP 3: MAIN EVALUATION
# ==========================================

def evaluate_hybrid():

    print("\nLoading MovieLens dataset...")

    movies = load_movies()

    ratings = pd.read_csv("data/ratings.csv")

    print("Movies:", len(movies))
    print("Ratings:", len(ratings))

    # Create an 80:20 split separately for every user
    train_ratings, test_ratings = split_ratings_per_user(
        ratings
    )

    print("\nTraining ratings:", len(train_ratings))
    print("Testing ratings:", len(test_ratings))

    # Build content-based model using movie information
    print("\nBuilding content-based model...")

    # build_model returns vectorizer and TF-IDF matrix
    tfidf, tfidf_matrix = build_model(movies)

    # Build collaborative model using ONLY training ratings
    print("Building collaborative model...")

    rating_matrix, user_means, user_similarity = (
        build_collaborative_model(train_ratings)
    )

    # Users having at least one relevant test rating
    eligible_users = (
        test_ratings[
            test_ratings["rating"] >= RELEVANT_RATING
        ]["userId"]
        .drop_duplicates()
        .tolist()
    )

    print("\nEligible users:", len(eligible_users))

    # Metric storage for every weight combination
    results = {}

    for weight in CONTENT_WEIGHTS:

        results[weight] = {
            "precision": [],
            "recall": [],
            "ndcg": [],
            "users_with_recommendations": 0
        }

    movies_lookup = movies.set_index("movieId")["title"]

    # ======================================
    # STEP 4: EVALUATE EACH USER
    # ======================================

    for index, user_id in enumerate(eligible_users, start=1):

        user_test = test_ratings[
            test_ratings["userId"] == user_id
        ]

        relevant_ids = set(
            user_test.loc[
                user_test["rating"] >= RELEVANT_RATING,
                "movieId"
            ].astype(int)
        )

        user_train = train_ratings[
            train_ratings["userId"] == user_id
        ]

        if user_train.empty:
            continue

        # Select a movie the user liked from training ratings.
        # This uses training data only and does not inspect test ratings.
        liked_train = user_train[
            user_train["rating"] >= RELEVANT_RATING
        ]

        # If the user has no training rating >= threshold,
        # select randomly from their highest-rated training movies.
        if liked_train.empty:

            seed_pool = user_train[
                user_train["rating"] == user_train["rating"].max()
            ]

        else:

            seed_pool = liked_train

        seed_row = seed_pool.sample(
            n=1,
            random_state=RANDOM_STATE
        ).iloc[0]

        seed_movie_id = int(seed_row["movieId"])

        if seed_movie_id not in movies_lookup.index:
            continue

        seed_movie_title = movies_lookup.loc[seed_movie_id]

        # Get content-based recommendations
        content_recs = recommend_movies(
            seed_movie_title,
            movies,
            tfidf_matrix,
            top_n=len(movies) - 1
        )

        # Handle content similarity column
        if "similarity_score" in content_recs.columns:

            content_recs = content_recs.rename(
                columns={
                    "similarity_score": "content_similarity"
                }
            )

        elif "content_similarity" not in content_recs.columns:

            raise ValueError(
                "Content recommendation score column not found."
            )

        # Attach movie IDs if not already present
        if "movieId" not in content_recs.columns:

            content_recs = content_recs.merge(
                movies[["movieId", "title"]],
                on="title",
                how="left"
            )

        content_recs = content_recs[
            ["movieId", "content_similarity"]
        ].drop_duplicates("movieId")

        # Get collaborative recommendations
        collaborative_recs = recommend_for_user(
            user_id,
            rating_matrix,
            user_means,
            user_similarity,
            movies,
            top_n=len(movies),
            min_support=MIN_SUPPORT,
            neighbor_count=NEIGHBOR_COUNT,
            regularization=REGULARIZATION
        )

        # Combine candidates from both models
        candidates = content_recs.merge(
            collaborative_recs[
                [
                    "movieId",
                    "predicted_rating",
                    "similar_users_rated"
                ]
            ],
            on="movieId",
            how="inner"
        )

        # Remove any duplicate movie records
        candidates = candidates.drop_duplicates("movieId")

        if not candidates.empty:

            # Normalize collaborative predictions to 0-1
            candidates["collaborative_score"] = (
                (candidates["predicted_rating"] - 0.5) / 4.5
            ).clip(0, 1)

        # ==================================
        # STEP 5: TEST DIFFERENT WEIGHTS
        # ==================================

        for weight in CONTENT_WEIGHTS:

            ranked = candidates.copy()

            if not ranked.empty:

                ranked["hybrid_score"] = (
                    weight * ranked["content_similarity"]
                    + (1 - weight)
                    * ranked["collaborative_score"]
                )

                ranked = ranked.sort_values(
                    ["hybrid_score", "similar_users_rated"],
                    ascending=[False, False]
                )

                recommended_ids = (
                    ranked["movieId"]
                    .head(TOP_K)
                    .astype(int)
                    .tolist()
                )

            else:

                recommended_ids = []

            # Calculate ranking metrics
            precision = precision_at_k(
                recommended_ids,
                relevant_ids,
                TOP_K
            )

            recall = recall_at_k(
                recommended_ids,
                relevant_ids,
                TOP_K
            )

            ndcg = ndcg_at_k(
                recommended_ids,
                relevant_ids,
                TOP_K
            )

            results[weight]["precision"].append(precision)
            results[weight]["recall"].append(recall)
            results[weight]["ndcg"].append(ndcg)

            if recommended_ids:
                results[weight][
                    "users_with_recommendations"
                ] += 1

        if index % 50 == 0:
            print(
                f"Processed {index}/{len(eligible_users)} users..."
            )

    # ======================================
    # STEP 6: DISPLAY RESULTS
    # ======================================

    result_rows = []

    total_users = len(eligible_users)

    for weight in CONTENT_WEIGHTS:

        current = results[weight]

        precision_values = current["precision"]
        recall_values = current["recall"]
        ndcg_values = current["ndcg"]

        evaluated_count = len(precision_values)

        result_rows.append({

            "Content Weight": weight,

            "Collaborative Weight": 1 - weight,

            "Precision@10": (
                np.mean(precision_values)
                if evaluated_count else 0
            ),

            "Recall@10": (
                np.mean(recall_values)
                if evaluated_count else 0
            ),

            "NDCG@10": (
                np.mean(ndcg_values)
                if evaluated_count else 0
            ),

            "Coverage (%)": (
                current["users_with_recommendations"]
                / total_users * 100
                if total_users else 0
            )

        })

    results_df = pd.DataFrame(result_rows)

    results_df = results_df.sort_values(
        "NDCG@10",
        ascending=False
    )

    print("\n" + "=" * 65)
    print("          HYBRID RECOMMENDATION EVALUATION")
    print("=" * 65)

    print("\nRelevant rating threshold:", RELEVANT_RATING)
    print("Top K:", TOP_K)
    print("Eligible users:", total_users)

    print("\nRESULT COMPARISON:\n")

    print(
        results_df.round(4).to_string(index=False)
    )

    # Best weight according to NDCG@10
    if not results_df.empty:

        best = results_df.iloc[0]

        print("\n" + "=" * 65)
        print("BEST WEIGHT COMBINATION (BY NDCG@10)")
        print("=" * 65)

        print(
            "Content Weight:",
            best["Content Weight"]
        )

        print(
            "Collaborative Weight:",
            best["Collaborative Weight"]
        )

        print(
            "NDCG@10:",
            round(best["NDCG@10"], 4)
        )

    # Save results
    results_df.to_csv(
        "hybrid_evaluation_results.csv",
        index=False
    )

    print("\nResults saved to hybrid_evaluation_results.csv")


# ==========================================
# PROGRAM ENTRY POINT
# ==========================================

if __name__ == "__main__":

    evaluate_hybrid()
