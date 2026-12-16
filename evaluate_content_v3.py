
import math
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity

import recommender
import content_recommender_v3 as v3


# ==================================================
# CONFIGURATION
# ==================================================

TEST_SIZE = 0.20
RANDOM_STATE = 42

TOP_K = 10
RELEVANT_RATING = 4.0

GENRE_WEIGHTS = [
    0.0,
    0.10,
    0.20,
    0.30,
    0.40,
    0.50,
    0.70
]

OUTPUT_FILE = "day16_title_genre_comparison.csv"


# ==================================================
# STEP 1: PER-USER TRAIN/TEST SPLIT
# ==================================================

def split_ratings_per_user(ratings):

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
            "Not enough rating data for train/test split."
        )

    return (
        pd.concat(train_parts, ignore_index=True),
        pd.concat(test_parts, ignore_index=True)
    )


# ==================================================
# STEP 2: RANKING METRICS
# ==================================================

def precision_at_k(recommended_ids, relevant_ids):

    selected = recommended_ids[:TOP_K]

    hits = sum(
        movie_id in relevant_ids
        for movie_id in selected
    )

    return hits / TOP_K


def recall_at_k(recommended_ids, relevant_ids):

    if not relevant_ids:
        return 0.0

    selected = recommended_ids[:TOP_K]

    hits = sum(
        movie_id in relevant_ids
        for movie_id in selected
    )

    return hits / len(relevant_ids)


def ndcg_at_k(recommended_ids, relevant_ids):

    selected = recommended_ids[:TOP_K]

    dcg = 0.0

    for rank, movie_id in enumerate(selected):

        if movie_id in relevant_ids:

            dcg += 1.0 / math.log2(rank + 2)

    ideal_hits = min(
        len(relevant_ids),
        TOP_K
    )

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
    results
):

    recommended_ids = [
        int(movie_id)
        for movie_id in recommended_ids[:TOP_K]
    ]

    results[model_name]["precision"].append(
        precision_at_k(recommended_ids, relevant_ids)
    )

    results[model_name]["recall"].append(
        recall_at_k(recommended_ids, relevant_ids)
    )

    results[model_name]["ndcg"].append(
        ndcg_at_k(recommended_ids, relevant_ids)
    )

    if recommended_ids:

        results[model_name][
            "users_with_recommendations"
        ] += 1

        results[model_name][
            "recommended_movie_ids"
        ].update(recommended_ids)


# ==================================================
# STEP 4: BASELINE RECOMMENDATIONS
# ==================================================

def get_baseline_candidates(
    seed_movie_title,
    movies,
    tfidf_matrix,
    excluded_movie_ids,
    movie_title_lookup
):

    recommendations = recommender.recommend_movies(
        seed_movie_title,
        movies,
        tfidf_matrix,
        top_n=len(movies) - 1
    )

    if recommendations is None or recommendations.empty:
        return []

    if "movieId" not in recommendations.columns:

        recommendations = recommendations.merge(
            movie_title_lookup,
            on="title",
            how="left",
            validate="many_to_one"
        )

    recommendations = recommendations.dropna(
        subset=["movieId"]
    ).copy()

    recommendations["movieId"] = (
        recommendations["movieId"].astype(int)
    )

    recommendations = recommendations[
        ~recommendations["movieId"].isin(excluded_movie_ids)
    ]

    return (
        recommendations
        .drop_duplicates("movieId")
        .head(TOP_K)["movieId"]
        .tolist()
    )


# ==================================================
# STEP 5: V3 TITLE + GENRE RECOMMENDATIONS
# ==================================================

def get_v3_candidates(
    seed_index,
    movies,
    title_matrix,
    genre_matrix,
    excluded_movie_ids,
    genre_weight
):
    """Generate V3 recommendations for a given feature weight."""

    title_scores = cosine_similarity(
        title_matrix[seed_index],
        title_matrix
    ).flatten()

    genre_scores = cosine_similarity(
        genre_matrix[seed_index],
        genre_matrix
    ).flatten()

    title_weight = 1.0 - genre_weight

    final_scores = (
        title_weight * title_scores
        + genre_weight * genre_scores
    )

    candidates = pd.DataFrame({

        "movieId": movies["movieId"].astype(int).to_numpy(),

        "title": movies["title"].to_numpy(),

        "similarity_score": final_scores

    })

    candidates = candidates[
        ~candidates["movieId"].isin(excluded_movie_ids)
    ]

    candidates = candidates.sort_values(
        ["similarity_score", "title"],
        ascending=[False, True],
        kind="mergesort"
    )

    return (
        candidates
        .head(TOP_K)["movieId"]
        .astype(int)
        .tolist()
    )


# ==================================================
# STEP 6: MAIN EVALUATION
# ==================================================

def evaluate_models():

    print("\nLoading MovieLens dataset...")

    movies = recommender.load_movies()

    ratings = pd.read_csv("data/ratings.csv")

    print("Movies:", len(movies))
    print("Ratings:", len(ratings))

    # ----------------------------------------------
    # TRAIN/TEST SPLIT
    # ----------------------------------------------

    print("\nCreating per-user 80:20 split...")

    train_ratings, test_ratings = (
        split_ratings_per_user(ratings)
    )

    print("Training ratings:", len(train_ratings))
    print("Testing ratings:", len(test_ratings))

    # ----------------------------------------------
    # BUILD ORIGINAL BASELINE MODEL
    # ----------------------------------------------

    print("\nBuilding original content-based model...")

    _, baseline_matrix = recommender.build_model(movies)

    # ----------------------------------------------
    # BUILD V3 FEATURE MODELS
    # ----------------------------------------------

    print("\nBuilding separate title and genre models...")

    (
        title_vectorizer,
        title_matrix,
        genre_vectorizer,
        genre_matrix
    ) = v3.build_separated_feature_model(movies)

    print("Title vocabulary:", len(title_vectorizer.vocabulary_))
    print("Genre vocabulary:", len(genre_vectorizer.vocabulary_))

    # ----------------------------------------------
    # ELIGIBLE USERS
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

    v3_model_names = [
        (
            f"V3 Title {1.0-weight:.0%} / "
            f"Genre {weight:.0%}"
        )
        for weight in GENRE_WEIGHTS
    ]

    model_names = [
        "Original Content Baseline",
        *v3_model_names
    ]

    results = create_metric_store(model_names)

    # ----------------------------------------------
    # LOOKUP TABLES
    # ----------------------------------------------

    movie_title_lookup = (
        movies[["movieId", "title"]]
        .drop_duplicates(subset=["title"])
    )

    movies_by_id = (
        movies.drop_duplicates(subset=["movieId"])
        .set_index("movieId")
    )

    movie_positions = {
        int(movie_id): position
        for position, movie_id in enumerate(
            movies["movieId"].to_numpy()
        )
    }

    evaluated_users = 0

    # ==================================================
    # EVALUATE EVERY USER
    # ==================================================

    print("\nStarting title/genre weight comparison...\n")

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

        if user_train.empty:
            continue

        # ----------------------------------------------
        # RELEVANT TEST MOVIES
        # ----------------------------------------------

        relevant_ids = set(
            user_test.loc[
                user_test["rating"] >= RELEVANT_RATING,
                "movieId"
            ].astype(int)
        )

        if not relevant_ids:
            continue

        # ----------------------------------------------
        # SELECT SEED MOVIE
        # ----------------------------------------------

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

        if seed_movie_id not in movie_positions:
            continue

        seed_movie_title = movies_by_id.loc[
            seed_movie_id,
            "title"
        ]

        seed_index = movie_positions[seed_movie_id]

        # ----------------------------------------------
        # EXCLUDE TRAINING-RATED MOVIES AND SEED
        # ----------------------------------------------

        excluded_movie_ids = set(
            user_train["movieId"].astype(int)
        )

        excluded_movie_ids.add(seed_movie_id)

        # ----------------------------------------------
        # MODEL A: ORIGINAL BASELINE
        # ----------------------------------------------

        baseline_ids = get_baseline_candidates(
            seed_movie_title,
            movies,
            baseline_matrix,
            excluded_movie_ids,
            movie_title_lookup
        )

        record_metrics(
            "Original Content Baseline",
            baseline_ids,
            relevant_ids,
            results
        )

        # ----------------------------------------------
        # MODELS B-H: TITLE/GENRE WEIGHTS
        # ----------------------------------------------

        for genre_weight, model_name in zip(
            GENRE_WEIGHTS,
            v3_model_names
        ):

            v3_ids = get_v3_candidates(
                seed_index,
                movies,
                title_matrix,
                genre_matrix,
                excluded_movie_ids,
                genre_weight
            )

            record_metrics(
                model_name,
                v3_ids,
                relevant_ids,
                results
            )

        evaluated_users += 1

        # ----------------------------------------------
        # PROGRESS
        # ----------------------------------------------

        if index % 50 == 0:

            print(
                f"Processed {index}/{len(eligible_users)} users..."
            )

    if evaluated_users == 0:

        raise RuntimeError(
            "No eligible users were successfully evaluated."
        )

    # ==================================================
    # STEP 7: BUILD COMPARISON TABLE
    # ==================================================

    catalog_size = int(
        movies["movieId"].nunique()
    )

    result_rows = []

    for model_name in model_names:

        current = results[model_name]

        if model_name == "Original Content Baseline":

            title_weight_label = "Baseline"
            genre_weight_label = "Baseline"

        else:

            genre_weight = next(
                weight
                for weight in GENRE_WEIGHTS
                if model_name.endswith(
                    f"Genre {weight:.0%}"
                )
            )

            title_weight_label = f"{1.0-genre_weight:.0%}"
            genre_weight_label = f"{genre_weight:.0%}"

        result_rows.append({

            "Model": model_name,

            "Title Weight": title_weight_label,

            "Genre Weight": genre_weight_label,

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
    # STEP 8: DISPLAY RESULTS
    # ==================================================

    print("\n" + "=" * 100)
    print("DAY 16 - TITLE AND GENRE WEIGHT COMPARISON")
    print("=" * 100)

    print("\nDataset: MovieLens Latest Small")
    print("Movies:", len(movies))
    print("Training ratings:", len(train_ratings))
    print("Testing ratings:", len(test_ratings))
    print("Eligible users:", len(eligible_users))
    print("Successfully evaluated:", evaluated_users)

    print("Relevant rating threshold:", RELEVANT_RATING)
    print("Ranking cutoff:", TOP_K)

    print("\nMODEL COMPARISON (sorted by NDCG@10):\n")

    print(
        results_df.round(4).to_string(index=False)
    )

    # ----------------------------------------------
    # BEST MODEL
    # ----------------------------------------------

    best = results_df.iloc[0]

    print("\n" + "=" * 100)
    print("BEST MODEL ACCORDING TO NDCG@10")
    print("=" * 100)

    print("Model:", best["Model"])
    print("NDCG@10:", round(best["NDCG@10"], 4))
    print("Precision@10:", round(best["Precision@10"], 4))
    print("Recall@10:", round(best["Recall@10"], 4))
    print(
        "Catalog Coverage:",
        round(best["Catalog Coverage (%)"], 4),
        "%"
    )

    # ==================================================
    # STEP 9: SAVE RESULTS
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
