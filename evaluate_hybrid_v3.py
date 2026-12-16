
"""
Day 17: Compare the original content model and V3 inside hybrid ranking.

This is an offline experiment. It does not modify app.py or the production
recommender.py / hybrid_recommender.py modules.
"""

import math

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import recommender
import collaborative_recommender
import content_recommender_v3
from hybrid_recommender_v3 import rank_hybrid_v3_candidates


# ==================================================
# CONFIGURATION
# ==================================================

TEST_SIZE = 0.20
RANDOM_STATE = 42

TOP_K = 10
RELEVANT_RATING = 4.0

MIN_SUPPORT = 5
NEIGHBOR_COUNT = 20
REGULARIZATION = 1.0

# Day 16's leading V3 experimental setting.
V3_GENRE_WEIGHT = 0.50

# Match the Day 15 hybrid comparison.
CONTENT_WEIGHTS = [0.25, 0.50, 0.75]

OUTPUT_FILE = "day17_hybrid_v3_comparison.csv"


# ==================================================
# STEP 1: PER-USER TRAIN/TEST SPLIT
# ==================================================

def split_ratings_per_user(ratings):
    """Create the same deterministic per-user split used in Day 15."""
    train_parts = []
    test_parts = []

    for _, user_data in ratings.groupby("userId", sort=True):
        if len(user_data) < 2:
            continue

        user_train, user_test = train_test_split(
            user_data,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
        )

        train_parts.append(user_train)
        test_parts.append(user_test)

    if not train_parts or not test_parts:
        raise ValueError(
            "Not enough rating data to create a train/test split."
        )

    return (
        pd.concat(train_parts, ignore_index=True),
        pd.concat(test_parts, ignore_index=True),
    )


# ==================================================
# STEP 2: RANKING METRICS
# ==================================================

def precision_at_k(recommended_ids, relevant_ids, k=TOP_K):
    if k <= 0:
        raise ValueError("k must be a positive integer.")

    selected = recommended_ids[:k]
    hits = sum(movie_id in relevant_ids for movie_id in selected)
    return hits / k


def recall_at_k(recommended_ids, relevant_ids, k=TOP_K):
    if k <= 0:
        raise ValueError("k must be a positive integer.")

    if not relevant_ids:
        return 0.0

    selected = recommended_ids[:k]
    hits = sum(movie_id in relevant_ids for movie_id in selected)
    return hits / len(relevant_ids)


def ndcg_at_k(recommended_ids, relevant_ids, k=TOP_K):
    """Calculate NDCG@K using binary relevance."""
    if k <= 0:
        raise ValueError("k must be a positive integer.")

    selected = recommended_ids[:k]

    dcg = sum(
        1.0 / math.log2(rank + 2)
        for rank, movie_id in enumerate(selected)
        if movie_id in relevant_ids
    )

    ideal_hits = min(len(relevant_ids), k)
    if ideal_hits == 0:
        return 0.0

    ideal_dcg = sum(
        1.0 / math.log2(rank + 2)
        for rank in range(ideal_hits)
    )

    return dcg / ideal_dcg


# ==================================================
# STEP 3: METRIC STORAGE
# ==================================================

def create_metric_store(model_names):
    return {
        name: {
            "precision": [],
            "recall": [],
            "ndcg": [],
            "users_with_recommendations": 0,
            "recommended_movie_ids": set(),
        }
        for name in model_names
    }


def record_metrics(model_name, recommended_ids, relevant_ids, store):
    recommended_ids = [
        int(movie_id)
        for movie_id in recommended_ids[:TOP_K]
    ]

    store[model_name]["precision"].append(
        precision_at_k(recommended_ids, relevant_ids, TOP_K)
    )
    store[model_name]["recall"].append(
        recall_at_k(recommended_ids, relevant_ids, TOP_K)
    )
    store[model_name]["ndcg"].append(
        ndcg_at_k(recommended_ids, relevant_ids, TOP_K)
    )

    if recommended_ids:
        store[model_name]["users_with_recommendations"] += 1
        store[model_name]["recommended_movie_ids"].update(
            recommended_ids
        )


# ==================================================
# STEP 4: ORIGINAL CONTENT CANDIDATES
# ==================================================

def get_original_content_candidates(
    seed_movie_title,
    movies,
    tfidf_matrix,
    excluded_movie_ids,
    movie_title_lookup,
):
    """Generate the original Day 1-15 content candidate list."""
    content_recs = recommender.recommend_movies(
        seed_movie_title,
        movies,
        tfidf_matrix,
        top_n=len(movies) - 1,
    )

    if content_recs is None or content_recs.empty:
        return pd.DataFrame(
            columns=["movieId", "content_similarity"]
        )

    if "similarity_score" not in content_recs.columns:
        raise ValueError(
            "Original content output must contain similarity_score."
        )

    if "movieId" not in content_recs.columns:
        content_recs = content_recs.merge(
            movie_title_lookup,
            on="title",
            how="left",
            validate="many_to_one",
        )

    candidates = content_recs[
        ["movieId", "similarity_score"]
    ].rename(
        columns={"similarity_score": "content_similarity"}
    )

    candidates = candidates.dropna(subset=["movieId"]).copy()
    candidates["movieId"] = candidates["movieId"].astype(int)
    candidates["content_similarity"] = (
        candidates["content_similarity"]
        .astype(float)
        .clip(0.0, 1.0)
    )

    candidates = candidates.drop_duplicates("movieId")
    candidates = candidates[
        ~candidates["movieId"].isin(excluded_movie_ids)
    ]

    return candidates.sort_values(
        "content_similarity",
        ascending=False,
        kind="mergesort",
    ).reset_index(drop=True)


# ==================================================
# STEP 5: V3 CONTENT CANDIDATES
# ==================================================

def get_v3_content_candidates(
    seed_movie_title,
    movies,
    title_matrix,
    genre_matrix,
    excluded_movie_ids,
):
    """Generate candidates from Day 16 V3 title/genre similarity."""
    content_recs = content_recommender_v3.recommend_movies_v3(
        movie_title=seed_movie_title,
        movies=movies,
        title_matrix=title_matrix,
        genre_matrix=genre_matrix,
        top_n=len(movies) - 1,
        genre_weight=V3_GENRE_WEIGHT,
    )

    required_columns = {
        "movieId",
        "title_similarity",
        "genre_similarity",
        "similarity_score",
    }

    if content_recs is None or content_recs.empty:
        return pd.DataFrame(
            columns=[
                "movieId",
                "title_similarity",
                "genre_similarity",
                "content_similarity",
            ]
        )

    if not required_columns.issubset(content_recs.columns):
        raise ValueError(
            "V3 content output is missing required columns: "
            f"{sorted(required_columns)}"
        )

    candidates = content_recs[
        [
            "movieId",
            "title_similarity",
            "genre_similarity",
            "similarity_score",
        ]
    ].rename(
        columns={"similarity_score": "content_similarity"}
    )

    candidates = candidates.dropna(subset=["movieId"]).copy()
    candidates["movieId"] = candidates["movieId"].astype(int)

    for column in [
        "title_similarity",
        "genre_similarity",
        "content_similarity",
    ]:
        candidates[column] = (
            candidates[column].astype(float).clip(0.0, 1.0)
        )

    candidates = candidates.drop_duplicates("movieId")
    candidates = candidates[
        ~candidates["movieId"].isin(excluded_movie_ids)
    ]

    return candidates.sort_values(
        "content_similarity",
        ascending=False,
        kind="mergesort",
    ).reset_index(drop=True)


# ==================================================
# STEP 6: COLLABORATIVE CANDIDATES
# ==================================================

def get_collaborative_candidates(
    user_id,
    movies,
    rating_matrix,
    user_means,
    user_similarity,
    excluded_movie_ids,
):
    """Generate the same collaborative candidates used in Day 15."""
    collaborative_recs = (
        collaborative_recommender.recommend_for_user(
            user_id=int(user_id),
            rating_matrix=rating_matrix,
            user_means=user_means,
            user_similarity=user_similarity,
            movies=movies,
            top_n=len(movies),
            min_support=MIN_SUPPORT,
            neighbor_count=NEIGHBOR_COUNT,
            regularization=REGULARIZATION,
        )
    )

    required_columns = [
        "movieId",
        "predicted_rating",
        "similar_users_rated",
    ]

    if collaborative_recs is None or collaborative_recs.empty:
        return pd.DataFrame(columns=required_columns)

    missing_columns = [
        column
        for column in required_columns
        if column not in collaborative_recs.columns
    ]

    if missing_columns:
        raise ValueError(
            "Collaborative recommender output is missing columns: "
            f"{missing_columns}"
        )

    candidates = collaborative_recs[required_columns].copy()
    candidates["movieId"] = candidates["movieId"].astype(int)
    candidates["predicted_rating"] = (
        candidates["predicted_rating"]
        .astype(float)
        .clip(0.5, 5.0)
    )
    candidates["similar_users_rated"] = (
        candidates["similar_users_rated"].astype(int)
    )

    candidates = candidates.drop_duplicates("movieId")
    candidates = candidates[
        ~candidates["movieId"].isin(excluded_movie_ids)
    ]

    return candidates.sort_values(
        ["predicted_rating", "similar_users_rated"],
        ascending=[False, False],
        kind="mergesort",
    ).reset_index(drop=True)


# ==================================================
# STEP 7: MAIN EVALUATION
# ==================================================

def evaluate_models():
    print("\nLoading MovieLens dataset...")

    movies = recommender.load_movies()
    ratings = pd.read_csv("data/ratings.csv")

    print("Movies:", len(movies))
    print("Ratings:", len(ratings))

    print("\nCreating per-user 80:20 train/test split...")
    train_ratings, test_ratings = split_ratings_per_user(ratings)

    print("Training ratings:", len(train_ratings))
    print("Testing ratings:", len(test_ratings))

    # Build original content model.
    print("\nBuilding original content model...")
    _, original_tfidf_matrix = recommender.build_model(movies)

    # Build experimental V3 model using the selected Day 16 50/50 setting.
    print("Building experimental V3 title/genre model...")
    (
        _,
        title_matrix,
        _,
        genre_matrix,
    ) = content_recommender_v3.build_separated_feature_model(movies)

    # Build collaborative model from training ratings only.
    print("Building collaborative filtering model...")
    (
        rating_matrix,
        user_means,
        user_similarity,
    ) = collaborative_recommender.build_collaborative_model(
        train_ratings
    )

    eligible_users = (
        test_ratings.loc[
            test_ratings["rating"] >= RELEVANT_RATING,
            "userId",
        ]
        .drop_duplicates()
        .tolist()
    )

    print("\nEligible users:", len(eligible_users))

    original_hybrid_names = [
        f"Original Hybrid ({weight:.0%} Content / "
        f"{1.0 - weight:.0%} Collaborative)"
        for weight in CONTENT_WEIGHTS
    ]

    v3_hybrid_names = [
        f"V3 Hybrid ({weight:.0%} Content / "
        f"{1.0 - weight:.0%} Collaborative)"
        for weight in CONTENT_WEIGHTS
    ]

    model_names = [
        "Original Content-Based",
        "V3 Content-Based (Title 50 / Genre 50)",
        "Collaborative Filtering",
        *original_hybrid_names,
        *v3_hybrid_names,
    ]

    results = create_metric_store(model_names)

    movie_title_lookup = (
        movies[["movieId", "title"]]
        .drop_duplicates(subset=["title"])
    )

    movies_by_id = (
        movies.drop_duplicates(subset=["movieId"])
        .set_index("movieId")
    )

    evaluated_users = 0

    print("\nStarting Day 17 model comparison...\n")

    for index, user_id in enumerate(eligible_users, start=1):
        user_train = train_ratings[
            train_ratings["userId"] == user_id
        ]

        user_test = test_ratings[
            test_ratings["userId"] == user_id
        ]

        if user_train.empty or user_id not in rating_matrix.index:
            continue

        relevant_ids = set(
            user_test.loc[
                user_test["rating"] >= RELEVANT_RATING,
                "movieId",
            ].astype(int)
        )

        if not relevant_ids:
            continue

        # Choose one seed movie from this user's training ratings.
        liked_train = user_train[
            user_train["rating"] >= RELEVANT_RATING
        ]

        if liked_train.empty:
            highest_rating = user_train["rating"].max()
            seed_pool = user_train[
                user_train["rating"] == highest_rating
            ]
        else:
            seed_pool = liked_train

        seed_row = seed_pool.sample(
            n=1,
            random_state=RANDOM_STATE,
        ).iloc[0]

        seed_movie_id = int(seed_row["movieId"])

        if seed_movie_id not in movies_by_id.index:
            continue

        seed_movie_title = movies_by_id.loc[
            seed_movie_id,
            "title",
        ]

        rated_movie_ids = set(
            rating_matrix.loc[user_id]
            .dropna()
            .index.astype(int)
        )

        excluded_movie_ids = rated_movie_ids | {seed_movie_id}

        # Generate original content candidates.
        original_content = get_original_content_candidates(
            seed_movie_title,
            movies,
            original_tfidf_matrix,
            excluded_movie_ids,
            movie_title_lookup,
        )

        # Generate V3 content candidates using the same seed and exclusions.
        v3_content = get_v3_content_candidates(
            seed_movie_title,
            movies,
            title_matrix,
            genre_matrix,
            excluded_movie_ids,
        )

        # Generate one shared collaborative candidate list.
        collaborative = get_collaborative_candidates(
            user_id,
            movies,
            rating_matrix,
            user_means,
            user_similarity,
            excluded_movie_ids,
        )

        # Standalone original content baseline.
        record_metrics(
            "Original Content-Based",
            original_content["movieId"].head(TOP_K).tolist(),
            relevant_ids,
            results,
        )

        # Standalone V3 content baseline.
        record_metrics(
            "V3 Content-Based (Title 50 / Genre 50)",
            v3_content["movieId"].head(TOP_K).tolist(),
            relevant_ids,
            results,
        )

        # Shared collaborative filtering baseline.
        record_metrics(
            "Collaborative Filtering",
            collaborative["movieId"].head(TOP_K).tolist(),
            relevant_ids,
            results,
        )

        # Compare original-content hybrids and V3-content hybrids
        # under identical weights and collaborative candidates.
        for weight, original_name, v3_name in zip(
            CONTENT_WEIGHTS,
            original_hybrid_names,
            v3_hybrid_names,
        ):
            original_ranked = rank_hybrid_v3_candidates(
                content_candidates=original_content,
                collaborative_candidates=collaborative,
                movies=movies,
                selected_movie_ids={seed_movie_id},
                rated_movie_ids=rated_movie_ids,
                top_n=TOP_K,
                content_weight=weight,
            )

            v3_ranked = rank_hybrid_v3_candidates(
                content_candidates=v3_content,
                collaborative_candidates=collaborative,
                movies=movies,
                selected_movie_ids={seed_movie_id},
                rated_movie_ids=rated_movie_ids,
                top_n=TOP_K,
                content_weight=weight,
            )

            record_metrics(
                original_name,
                original_ranked["movieId"].tolist(),
                relevant_ids,
                results,
            )

            record_metrics(
                v3_name,
                v3_ranked["movieId"].tolist(),
                relevant_ids,
                results,
            )

        evaluated_users += 1

        if index % 50 == 0:
            print(
                f"Processed {index}/{len(eligible_users)} users..."
            )

    if evaluated_users == 0:
        raise RuntimeError(
            "No eligible users were successfully evaluated."
        )

    # Build the final comparison table.
    catalog_size = int(movies["movieId"].nunique())
    result_rows = []

    for model_name in model_names:
        current = results[model_name]
        user_count = len(current["precision"])

        result_rows.append(
            {
                "Model": model_name,
                "Evaluated Users": user_count,
                "Precision@10": float(
                    np.mean(current["precision"])
                ),
                "Recall@10": float(
                    np.mean(current["recall"])
                ),
                "NDCG@10": float(
                    np.mean(current["ndcg"])
                ),
                "User Coverage (%)": (
                    current["users_with_recommendations"]
                    / evaluated_users
                    * 100.0
                ),
                "Catalog Coverage (%)": (
                    len(current["recommended_movie_ids"])
                    / catalog_size
                    * 100.0
                ),
            }
        )

    results_df = (
        pd.DataFrame(result_rows)
        .sort_values(
            "NDCG@10",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    print("\n" + "=" * 100)
    print("DAY 17 - ORIGINAL HYBRID VS V3 HYBRID COMPARISON")
    print("=" * 100)

    print("\nDataset: MovieLens Latest Small")
    print("Movies:", len(movies))
    print("Training ratings:", len(train_ratings))
    print("Testing ratings:", len(test_ratings))
    print("Eligible users:", len(eligible_users))
    print("Successfully evaluated users:", evaluated_users)
    print("Relevant rating threshold:", RELEVANT_RATING)
    print("Ranking cutoff:", TOP_K)
    print("Train/test split: Per-user 80:20")
    print("Random state:", RANDOM_STATE)
    print("V3 genre weight:", V3_GENRE_WEIGHT)
    print("Collaborative minimum support:", MIN_SUPPORT)

    print("\nCandidate strategy: Independent content and CF lists + union")
    print("Hybrid scoring: Available-signal weighted normalization")

    print("\nMODEL COMPARISON (sorted by NDCG@10):\n")
    print(results_df.round(4).to_string(index=False))

    best = results_df.iloc[0]

    print("\n" + "=" * 100)
    print("BEST MODEL ACCORDING TO NDCG@10")
    print("=" * 100)
    print("Model:", best["Model"])
    print("NDCG@10:", round(best["NDCG@10"], 4))
    print("Precision@10:", round(best["Precision@10"], 4))
    print("Recall@10:", round(best["Recall@10"], 4))

    results_df.to_csv(OUTPUT_FILE, index=False)
    print("\nResults saved to:", OUTPUT_FILE)

    return results_df


if __name__ == "__main__":
    evaluate_models()
