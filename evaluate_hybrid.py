
import math
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

import recommender
import collaborative_recommender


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

# Hybrid combinations to compare
CONTENT_WEIGHTS = [0.25, 0.50, 0.75]

OUTPUT_FILE = "day15_model_comparison.csv"


# ==================================================
# STEP 1: PER-USER TRAIN/TEST SPLIT
# ==================================================

def split_ratings_per_user(ratings):
    """Create a deterministic train/test split for each user."""

    train_parts = []
    test_parts = []

    for _, user_data in ratings.groupby("userId", sort=True):

        if len(user_data) < 2:
            continue

        user_train, user_test = train_test_split(
            user_data,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE
        )

        train_parts.append(user_train)
        test_parts.append(user_test)

    if not train_parts or not test_parts:
        raise ValueError(
            "Not enough rating data to create a train/test split."
        )

    train_ratings = pd.concat(
        train_parts,
        ignore_index=True
    )

    test_ratings = pd.concat(
        test_parts,
        ignore_index=True
    )

    return train_ratings, test_ratings


# ==================================================
# STEP 2: RANKING METRICS
# ==================================================

def precision_at_k(recommended_ids, relevant_ids, k=TOP_K):

    if k <= 0:
        raise ValueError("k must be a positive integer.")

    selected = recommended_ids[:k]

    hits = sum(
        movie_id in relevant_ids
        for movie_id in selected
    )

    return hits / k


def recall_at_k(recommended_ids, relevant_ids, k=TOP_K):

    if k <= 0:
        raise ValueError("k must be a positive integer.")

    if not relevant_ids:
        return 0.0

    selected = recommended_ids[:k]

    hits = sum(
        movie_id in relevant_ids
        for movie_id in selected
    )

    return hits / len(relevant_ids)


def ndcg_at_k(recommended_ids, relevant_ids, k=TOP_K):
    """Binary-relevance NDCG@K."""

    if k <= 0:
        raise ValueError("k must be a positive integer.")

    selected = recommended_ids[:k]

    dcg = 0.0

    for rank, movie_id in enumerate(selected):

        if movie_id in relevant_ids:
            dcg += 1.0 / math.log2(rank + 2)

    ideal_hits = min(len(relevant_ids), k)

    if ideal_hits == 0:
        return 0.0

    ideal_dcg = sum(
        1.0 / math.log2(rank + 2)
        for rank in range(ideal_hits)
    )

    return dcg / ideal_dcg


# ==================================================
# STEP 3: RESULT STORAGE
# ==================================================

def create_metric_store(model_names):

    return {
        name: {
            "precision": [],
            "recall": [],
            "ndcg": [],
            "users_with_recommendations": 0,
            "recommended_movie_ids": set()
        }
        for name in model_names
    }


def record_metrics(
    model_name,
    recommended_ids,
    relevant_ids,
    store
):
    """Record per-user metrics and coverage information."""

    recommended_ids = [
        int(movie_id)
        for movie_id in recommended_ids[:TOP_K]
    ]

    store[model_name]["precision"].append(
        precision_at_k(
            recommended_ids,
            relevant_ids,
            TOP_K
        )
    )

    store[model_name]["recall"].append(
        recall_at_k(
            recommended_ids,
            relevant_ids,
            TOP_K
        )
    )

    store[model_name]["ndcg"].append(
        ndcg_at_k(
            recommended_ids,
            relevant_ids,
            TOP_K
        )
    )

    if recommended_ids:

        store[model_name]["users_with_recommendations"] += 1

        store[model_name][
            "recommended_movie_ids"
        ].update(recommended_ids)


# ==================================================
# STEP 4: CONTENT-BASED CANDIDATES
# ==================================================

def get_content_candidates(
    seed_movie_title,
    movies,
    tfidf_matrix,
    excluded_movie_ids,
    movie_title_lookup
):
    """Generate an independent content-based candidate list."""

    content_recs = recommender.recommend_movies(
        seed_movie_title,
        movies,
        tfidf_matrix,
        top_n=len(movies) - 1
    )

    if content_recs is None or content_recs.empty:

        return pd.DataFrame(
            columns=["movieId", "content_similarity"]
        )

    if "similarity_score" not in content_recs.columns:

        raise ValueError(
            "Content recommender output must contain "
            "'similarity_score'."
        )

    # Attach movie IDs through the title lookup.

    if "movieId" not in content_recs.columns:

        content_recs = content_recs.merge(
            movie_title_lookup,
            on="title",
            how="left",
            validate="many_to_one"
        )

    content_candidates = content_recs[
        ["movieId", "similarity_score"]
    ].rename(
        columns={
            "similarity_score": "content_similarity"
        }
    )

    content_candidates = (
        content_candidates.dropna(subset=["movieId"]).copy()
    )

    content_candidates["movieId"] = (
        content_candidates["movieId"].astype(int)
    )

    content_candidates["content_similarity"] = (
        content_candidates["content_similarity"]
        .astype(float)
        .clip(0.0, 1.0)
    )

    content_candidates = (
        content_candidates.drop_duplicates("movieId")
    )

    content_candidates = content_candidates[
        ~content_candidates["movieId"].isin(excluded_movie_ids)
    ]

    return content_candidates.sort_values(
        "content_similarity",
        ascending=False
    ).reset_index(drop=True)


# ==================================================
# STEP 5: COLLABORATIVE CANDIDATES
# ==================================================

def get_collaborative_candidates(
    user_id,
    movies,
    rating_matrix,
    user_means,
    user_similarity,
    excluded_movie_ids
):
    """Generate an independent collaborative candidate list."""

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
            regularization=REGULARIZATION
        )
    )

    required_columns = [
        "movieId",
        "predicted_rating",
        "similar_users_rated"
    ]

    if collaborative_recs is None or collaborative_recs.empty:

        return pd.DataFrame(
            columns=required_columns
        )

    missing_columns = [
        column
        for column in required_columns
        if column not in collaborative_recs.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Collaborative recommender output is missing "
            f"columns: {missing_columns}"
        )

    candidates = collaborative_recs[
        required_columns
    ].copy()

    candidates["movieId"] = (
        candidates["movieId"].astype(int)
    )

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
        [
            "predicted_rating",
            "similar_users_rated"
        ],
        ascending=[False, False]
    ).reset_index(drop=True)


# ==================================================
# STEP 6: HYBRID CANDIDATE RANKING
# ==================================================

def rank_hybrid_candidates(
    content_candidates,
    collaborative_candidates,
    content_weight
):
    """Rank the candidate union using only available model signals.

    Missing collaborative predictions are not replaced with a user-average
    rating. Each candidate is scored using only the signals available for it.
    """

    if isinstance(content_weight, bool) or not isinstance(
        content_weight, (int, float, np.integer, np.floating)
    ):
        raise ValueError(
            "content_weight must be a number between 0 and 1."
        )

    content_weight = float(content_weight)

    if not 0.0 <= content_weight <= 1.0:
        raise ValueError(
            "content_weight must be between 0 and 1."
        )

    candidates = pd.merge(
        content_candidates,
        collaborative_candidates,
        on="movieId",
        how="outer",
        validate="one_to_one"
    )

    if candidates.empty:
        return []

    # Identify available signals before filling missing values.

    has_content = (
        candidates["content_similarity"].notna()
    )

    has_collaborative = (
        candidates["predicted_rating"].notna()
    )

    # At weight 0, use only collaborative candidates.

    if content_weight == 0.0:

        candidates = candidates.loc[
            has_collaborative
        ].copy()

        has_content = has_content.loc[
            candidates.index
        ]

        has_collaborative = has_collaborative.loc[
            candidates.index
        ]

    # At weight 1, use only content-based candidates.

    elif content_weight == 1.0:

        candidates = candidates.loc[
            has_content
        ].copy()

        has_content = has_content.loc[
            candidates.index
        ]

        has_collaborative = has_collaborative.loc[
            candidates.index
        ]

    if candidates.empty:
        return []

    content_available = has_content.astype(float)

    collaborative_available = (
        has_collaborative.astype(float)
    )

    # Missing content similarity becomes zero, but its availability
    # is still tracked separately.

    candidates["content_similarity"] = (
        candidates["content_similarity"]
        .fillna(0.0)
        .astype(float)
        .clip(0.0, 1.0)
    )

    # Keep missing collaborative predictions as NaN.

    candidates["similar_users_rated"] = (
        candidates["similar_users_rated"]
        .fillna(0)
        .astype(int)
    )

    candidates["collaborative_score"] = (
        (candidates["predicted_rating"] - 0.5) / 4.5
    ).clip(0.0, 1.0)

    collaborative_weight = 1.0 - content_weight

    # Available-signal weighted scoring.

    numerator = (
        content_weight
        * candidates["content_similarity"]
        * content_available
        +
        collaborative_weight
        * candidates["collaborative_score"].fillna(0.0)
        * collaborative_available
    )

    denominator = (
        content_weight * content_available
        +
        collaborative_weight * collaborative_available
    )

    candidates["hybrid_score"] = np.divide(
        numerator.to_numpy(dtype=float),
        denominator.to_numpy(dtype=float),
        out=np.zeros(len(candidates), dtype=float),
        where=denominator.to_numpy(dtype=float) > 0.0
    )

    candidates = candidates.sort_values(
        [
            "hybrid_score",
            "similar_users_rated"
        ],
        ascending=[False, False]
    )

    return (
        candidates["movieId"]
        .head(TOP_K)
        .astype(int)
        .tolist()
    )


# ==================================================
# STEP 7: MAIN EVALUATION
# ==================================================

def evaluate_models():

    print("\nLoading MovieLens dataset...")

    movies = recommender.load_movies()

    ratings = pd.read_csv("data/ratings.csv")

    print("Movies:", len(movies))
    print("Ratings:", len(ratings))

    # ----------------------------------------------
    # TRAIN-TEST SPLIT
    # ----------------------------------------------

    print("\nCreating per-user 80:20 train/test split...")

    train_ratings, test_ratings = (
        split_ratings_per_user(ratings)
    )

    print("Training ratings:", len(train_ratings))
    print("Testing ratings:", len(test_ratings))

    # ----------------------------------------------
    # BUILD CONTENT-BASED MODEL
    # ----------------------------------------------

    print("\nBuilding content-based model...")

    tfidf, tfidf_matrix = recommender.build_model(movies)

    # ----------------------------------------------
    # BUILD COLLABORATIVE MODEL
    # ----------------------------------------------

    print("Building collaborative filtering model...")

    (
        rating_matrix,
        user_means,
        user_similarity
    ) = collaborative_recommender.build_collaborative_model(
        train_ratings
    )

    # ----------------------------------------------
    # SELECT ELIGIBLE USERS
    # ----------------------------------------------

    eligible_users = (
        test_ratings.loc[
            test_ratings["rating"] >= RELEVANT_RATING,
            "userId"
        ]
        .drop_duplicates()
        .tolist()
    )

    print("\nEligible users:", len(eligible_users))

    # ----------------------------------------------
    # MODEL NAMES
    # ----------------------------------------------

    hybrid_names = [
        (
            f"Hybrid ({weight:.0%} Content / "
            f"{1.0 - weight:.0%} Collaborative)"
        )
        for weight in CONTENT_WEIGHTS
    ]

    model_names = [
        "Content-Based",
        "Collaborative Filtering",
        *hybrid_names
    ]

    results = create_metric_store(model_names)

    # Content recommender returns movie titles.
    movie_title_lookup = movies[
        ["movieId", "title"]
    ].drop_duplicates(subset=["title"])

    movies_by_id = (
        movies.drop_duplicates(subset=["movieId"])
        .set_index("movieId")
    )

    evaluated_users = 0

    # ----------------------------------------------
    # EVALUATE EVERY USER
    # ----------------------------------------------

    print("\nStarting independent model comparison...\n")

    for index, user_id in enumerate(
        eligible_users,
        start=1
    ):

        user_train = train_ratings[
            train_ratings["userId"] == user_id
        ]

        user_test = test_ratings[
            test_ratings["userId"] == user_id
        ]

        if (
            user_train.empty
            or user_id not in rating_matrix.index
        ):
            continue

        # Relevant test items are used only for evaluation.

        relevant_ids = set(
            user_test.loc[
                user_test["rating"] >= RELEVANT_RATING,
                "movieId"
            ].astype(int)
        )

        if not relevant_ids:
            continue

        # ------------------------------------------
        # SELECT A LIKED TRAINING MOVIE
        # ------------------------------------------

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
            random_state=RANDOM_STATE
        ).iloc[0]

        seed_movie_id = int(seed_row["movieId"])

        if seed_movie_id not in movies_by_id.index:
            continue

        seed_movie_title = movies_by_id.loc[
            seed_movie_id,
            "title"
        ]

        # ------------------------------------------
        # EXCLUDE TRAINING-RATED AND SEED MOVIES
        # ------------------------------------------

        rated_movie_ids = set(
            rating_matrix.loc[user_id]
            .dropna()
            .index.astype(int)
        )

        excluded_movie_ids = (
            rated_movie_ids | {seed_movie_id}
        )

        # ------------------------------------------
        # GENERATE CONTENT CANDIDATES
        # ------------------------------------------

        content_candidates = get_content_candidates(
            seed_movie_title,
            movies,
            tfidf_matrix,
            excluded_movie_ids,
            movie_title_lookup
        )

        # ------------------------------------------
        # GENERATE COLLABORATIVE CANDIDATES
        # ------------------------------------------

        collaborative_candidates = (
            get_collaborative_candidates(
                user_id,
                movies,
                rating_matrix,
                user_means,
                user_similarity,
                excluded_movie_ids
            )
        )

        # ------------------------------------------
        # MODEL 1: CONTENT-BASED
        # ------------------------------------------

        content_ids = (
            content_candidates["movieId"]
            .head(TOP_K)
            .astype(int)
            .tolist()
        )

        record_metrics(
            "Content-Based",
            content_ids,
            relevant_ids,
            results
        )

        # ------------------------------------------
        # MODEL 2: COLLABORATIVE FILTERING
        # ------------------------------------------

        collaborative_ids = (
            collaborative_candidates["movieId"]
            .head(TOP_K)
            .astype(int)
            .tolist()
        )

        record_metrics(
            "Collaborative Filtering",
            collaborative_ids,
            relevant_ids,
            results
        )

        # ------------------------------------------
        # MODEL 3: HYBRID WEIGHT COMBINATIONS
        # ------------------------------------------

        for weight, model_name in zip(
            CONTENT_WEIGHTS,
            hybrid_names
        ):

            hybrid_ids = rank_hybrid_candidates(
                content_candidates,
                collaborative_candidates,
                weight
            )

            record_metrics(
                model_name,
                hybrid_ids,
                relevant_ids,
                results
            )

        evaluated_users += 1

        # ------------------------------------------
        # PROGRESS
        # ------------------------------------------

        if index % 50 == 0:

            print(
                f"Processed {index}/{len(eligible_users)} users..."
            )

    if evaluated_users == 0:

        raise RuntimeError(
            "No eligible users were successfully evaluated."
        )

    # ==================================================
    # STEP 8: BUILD COMPARISON TABLE
    # ==================================================

    result_rows = []

    catalog_size = int(
        movies["movieId"].nunique()
    )

    for model_name in model_names:

        current = results[model_name]

        result_rows.append({

            "Model": model_name,

            "Evaluated Users": len(
                current["precision"]
            ),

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
                / evaluated_users * 100
            ),

            "Catalog Coverage (%)": (
                len(current["recommended_movie_ids"])
                / catalog_size * 100
            )

        })

    results_df = pd.DataFrame(
        result_rows
    ).sort_values(
        "NDCG@10",
        ascending=False
    ).reset_index(drop=True)

    # ==================================================
    # STEP 9: DISPLAY RESULTS
    # ==================================================

    print("\n" + "=" * 88)
    print("        DAY 15 - INDEPENDENT MODEL COMPARISON")
    print("=" * 88)

    print("\nDataset: MovieLens Latest Small")
    print("Movies:", len(movies))
    print("Training ratings:", len(train_ratings))
    print("Testing ratings:", len(test_ratings))
    print("Eligible users:", len(eligible_users))
    print("Successfully evaluated users:", evaluated_users)
    print("Relevant rating threshold:", RELEVANT_RATING)
    print("Ranking cutoff:", TOP_K)

    print(
        "\nCandidate strategy: Independent base lists + union for hybrid"
    )

    print("\nHybrid scoring: Available-signal weighted normalization")

    print("\nMODEL COMPARISON (sorted by NDCG@10):\n")

    print(
        results_df.round(4).to_string(index=False)
    )

    # ----------------------------------------------
    # BEST MODEL
    # ----------------------------------------------

    best = results_df.iloc[0]

    print("\n" + "=" * 88)
    print("BEST MODEL ACCORDING TO NDCG@10")
    print("=" * 88)

    print("Model:", best["Model"])

    print(
        "NDCG@10:",
        round(best["NDCG@10"], 4)
    )

    print(
        "Precision@10:",
        round(best["Precision@10"], 4)
    )

    print(
        "Recall@10:",
        round(best["Recall@10"], 4)
    )

    # ==================================================
    # STEP 10: SAVE RESULTS
    # ==================================================

    results_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nResults saved to:", OUTPUT_FILE)


# ==================================================
# PROGRAM ENTRY POINT
# ==================================================

if __name__ == "__main__":

    evaluate_models()
