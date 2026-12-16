
import math
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity

import recommender
import content_recommender_v3 as v3
import content_recommender_v4 as v4


# ==================================================
# CONFIGURATION
# ==================================================

TEST_SIZE = 0.20
RANDOM_STATES = [42, 2026, 7, 21, 100]

TOP_K = 10
RELEVANT_RATING = 4.0

GENRE_WEIGHT = 0.50

SPLIT_OUTPUT_FILE = "day16_content_v4_multisplit.csv"
SUMMARY_OUTPUT_FILE = "day16_content_v4_summary.csv"

MODEL_NAMES = [
    "Original Content Baseline",
    "V3 Title Cosine + Genre Cosine",
    "V4 Title Cosine + Genre Jaccard"
]


# ==================================================
# STEP 1: PER-USER TRAIN/TEST SPLIT
# ==================================================

def split_ratings_per_user(ratings, random_state):

    train_parts = []
    test_parts = []

    for _, user_data in ratings.groupby("userId", sort=True):

        if len(user_data) < 2:
            continue

        user_train, user_test = train_test_split(
            user_data,
            test_size=TEST_SIZE,
            random_state=random_state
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

def calculate_metrics(recommended_ids, relevant_ids):

    selected = recommended_ids[:TOP_K]

    hits = sum(
        movie_id in relevant_ids
        for movie_id in selected
    )

    precision = hits / TOP_K

    recall = (
        hits / len(relevant_ids)
        if relevant_ids
        else 0.0
    )

    dcg = sum(
        1.0 / math.log2(rank + 2)
        for rank, movie_id in enumerate(selected)
        if movie_id in relevant_ids
    )

    ideal_hits = min(len(relevant_ids), TOP_K)

    ideal_dcg = sum(
        1.0 / math.log2(rank + 2)
        for rank in range(ideal_hits)
    )

    ndcg = (
        dcg / ideal_dcg
        if ideal_dcg > 0
        else 0.0
    )

    return {
        "precision": precision,
        "recall": recall,
        "ndcg": ndcg
    }


# ==================================================
# STEP 3: RESULT STORAGE
# ==================================================

def create_metric_store():

    return {
        name: {
            "precision": [],
            "recall": [],
            "ndcg": [],
            "users_with_recommendations": 0,
            "recommended_movie_ids": set()
        }
        for name in MODEL_NAMES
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

    metrics = calculate_metrics(
        recommended_ids,
        relevant_ids
    )

    results[model_name]["precision"].append(
        metrics["precision"]
    )

    results[model_name]["recall"].append(
        metrics["recall"]
    )

    results[model_name]["ndcg"].append(
        metrics["ndcg"]
    )

    if recommended_ids:

        results[model_name][
            "users_with_recommendations"
        ] += 1

        results[model_name][
            "recommended_movie_ids"
        ].update(recommended_ids)


# ==================================================
# STEP 4: RANK CANDIDATES
# ==================================================

def rank_candidates(
    movies,
    scores,
    excluded_movie_ids
):

    candidates = pd.DataFrame({

        "movieId": movies["movieId"].astype(int).to_numpy(),

        "title": movies["title"].to_numpy(),

        "score": scores

    })

    candidates = candidates[
        ~candidates["movieId"].isin(excluded_movie_ids)
    ]

    candidates = candidates.sort_values(
        ["score", "title"],
        ascending=[False, True],
        kind="mergesort"
    )

    return (
        candidates.head(TOP_K)["movieId"]
        .astype(int)
        .tolist()
    )


# ==================================================
# STEP 5: EVALUATE ONE SPLIT
# ==================================================

def evaluate_one_split(
    random_state,
    movies,
    ratings,
    baseline_matrix,
    title_matrix,
    v3_genre_matrix,
    v4_genre_matrix,
    movies_by_id,
    movie_positions,
    movie_title_lookup
):

    print("\n" + "=" * 85)
    print(f"EVALUATING RANDOM STATE: {random_state}")
    print("=" * 85)

    train_ratings, test_ratings = (
        split_ratings_per_user(
            ratings,
            random_state
        )
    )

    eligible_users = (
        test_ratings.loc[
            test_ratings["rating"] >= RELEVANT_RATING,
            "userId"
        ]
        .drop_duplicates()
        .tolist()
    )

    print("Training ratings:", len(train_ratings))
    print("Testing ratings:", len(test_ratings))
    print("Eligible users:", len(eligible_users))

    results = create_metric_store()

    # ----------------------------------------------
    # EVALUATE EACH USER
    # ----------------------------------------------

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

        relevant_ids = set(
            user_test.loc[
                user_test["rating"] >= RELEVANT_RATING,
                "movieId"
            ].astype(int)
        )

        if not relevant_ids:
            continue

        # ------------------------------------------
        # SELECT SEED MOVIE FROM TRAINING DATA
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
            random_state=random_state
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

        # ------------------------------------------
        # EXCLUDE TRAINING-RATED MOVIES AND SEED
        # ------------------------------------------

        excluded_movie_ids = set(
            user_train["movieId"].astype(int)
        )

        excluded_movie_ids.add(seed_movie_id)

        # ------------------------------------------
        # MODEL A: ORIGINAL BASELINE
        # ------------------------------------------

        baseline_recs = recommender.recommend_movies(
            seed_movie_title,
            movies,
            baseline_matrix,
            top_n=len(movies) - 1
        )

        if baseline_recs is None or baseline_recs.empty:

            baseline_ids = []

        else:

            if "movieId" not in baseline_recs.columns:

                baseline_recs = baseline_recs.merge(
                    movie_title_lookup,
                    on="title",
                    how="left",
                    validate="many_to_one"
                )

            baseline_recs = baseline_recs.dropna(
                subset=["movieId"]
            ).copy()

            baseline_recs["movieId"] = (
                baseline_recs["movieId"].astype(int)
            )

            baseline_recs = baseline_recs[
                ~baseline_recs["movieId"].isin(
                    excluded_movie_ids
                )
            ]

            baseline_ids = (
                baseline_recs
                .drop_duplicates("movieId")
                .head(TOP_K)["movieId"]
                .astype(int)
                .tolist()
            )

        record_metrics(
            MODEL_NAMES[0],
            baseline_ids,
            relevant_ids,
            results
        )

        # ------------------------------------------
        # CALCULATE TITLE SIMILARITY
        # ------------------------------------------

        title_scores = cosine_similarity(
            title_matrix[seed_index],
            title_matrix
        ).flatten()

        # ------------------------------------------
        # MODEL B: V3 COSINE + COSINE
        # ------------------------------------------

        v3_genre_scores = cosine_similarity(
            v3_genre_matrix[seed_index],
            v3_genre_matrix
        ).flatten()

        v3_scores = (
            (1.0 - GENRE_WEIGHT) * title_scores
            + GENRE_WEIGHT * v3_genre_scores
        )

        v3_ids = rank_candidates(
            movies,
            v3_scores,
            excluded_movie_ids
        )

        record_metrics(
            MODEL_NAMES[1],
            v3_ids,
            relevant_ids,
            results
        )

        # ------------------------------------------
        # MODEL C: V4 COSINE + JACCARD
        # ------------------------------------------

        v4_genre_scores = v4.calculate_genre_jaccard(
            v4_genre_matrix,
            seed_index
        )

        v4_scores = (
            (1.0 - GENRE_WEIGHT) * title_scores
            + GENRE_WEIGHT * v4_genre_scores
        )

        v4_ids = rank_candidates(
            movies,
            v4_scores,
            excluded_movie_ids
        )

        record_metrics(
            MODEL_NAMES[2],
            v4_ids,
            relevant_ids,
            results
        )

        if index % 100 == 0:

            print(
                f"Processed {index}/{len(eligible_users)} users..."
            )

    # ----------------------------------------------
    # BUILD SPLIT RESULTS
    # ----------------------------------------------

    evaluated_users = len(
        results[MODEL_NAMES[0]]["precision"]
    )

    if evaluated_users == 0:

        raise RuntimeError(
            f"No users evaluated for random state {random_state}."
        )

    catalog_size = int(
        movies["movieId"].nunique()
    )

    split_rows = []

    for model_name in MODEL_NAMES:

        current = results[model_name]

        split_rows.append({

            "Random State": random_state,

            "Model": model_name,

            "Evaluated Users": len(
                current["precision"]
            ),

            "Precision@10": np.mean(
                current["precision"]
            ),

            "Recall@10": np.mean(
                current["recall"]
            ),

            "NDCG@10": np.mean(
                current["ndcg"]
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

    split_df = pd.DataFrame(split_rows)

    print("\nSplit results:")

    print(
        split_df.round(4).to_string(index=False)
    )

    return split_df


# ==================================================
# STEP 6: BUILD SUMMARY
# ==================================================

def build_summary(split_results):

    metrics = [
        "Precision@10",
        "Recall@10",
        "NDCG@10",
        "User Coverage (%)",
        "Catalog Coverage (%)"
    ]

    summary_rows = []

    for model_name, group in split_results.groupby(
        "Model",
        sort=False
    ):

        row = {
            "Model": model_name,
            "Splits": group["Random State"].nunique()
        }

        for metric in metrics:

            row[f"{metric} Mean"] = group[metric].mean()

            row[f"{metric} Std"] = group[metric].std(
                ddof=1
            )

        summary_rows.append(row)

    return pd.DataFrame(summary_rows).sort_values(
        "NDCG@10 Mean",
        ascending=False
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

    # ----------------------------------------------
    # BUILD ORIGINAL BASELINE
    # ----------------------------------------------

    print("\nBuilding original baseline model...")

    _, baseline_matrix = recommender.build_model(movies)

    # ----------------------------------------------
    # BUILD V3 TITLE + GENRE COSINE MODEL
    # ----------------------------------------------

    print("Building V3 title and genre models...")

    (
        _,
        title_matrix,
        _,
        v3_genre_matrix
    ) = v3.build_separated_feature_model(movies)

    # ----------------------------------------------
    # BUILD V4 TITLE + GENRE JACCARD MODEL
    # ----------------------------------------------

    print("Building V4 Jaccard model...")

    (
        _,
        v4_title_matrix,
        _,
        v4_genre_matrix
    ) = v4.build_jaccard_model(movies)

    # Use the V4 title matrix for both V3 and V4:
    # it uses the same title preprocessing and token pattern.

    print("Title vocabulary:", v4_title_matrix.shape[1])
    print("V3 genre vocabulary:", v3_genre_matrix.shape[1])
    print("V4 genre vocabulary:", v4_genre_matrix.shape[1])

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

    # ----------------------------------------------
    # RUN FIVE SPLITS
    # ----------------------------------------------

    all_split_results = []

    for random_state in RANDOM_STATES:

        split_df = evaluate_one_split(
            random_state=random_state,
            movies=movies,
            ratings=ratings,
            baseline_matrix=baseline_matrix,
            title_matrix=v4_title_matrix,
            v3_genre_matrix=v3_genre_matrix,
            v4_genre_matrix=v4_genre_matrix,
            movies_by_id=movies_by_id,
            movie_positions=movie_positions,
            movie_title_lookup=movie_title_lookup
        )

        all_split_results.append(split_df)

    split_results = pd.concat(
        all_split_results,
        ignore_index=True
    )

    # ----------------------------------------------
    # SAVE PER-SPLIT RESULTS
    # ----------------------------------------------

    split_results.to_csv(
        SPLIT_OUTPUT_FILE,
        index=False
    )

    # ----------------------------------------------
    # BUILD AGGREGATE SUMMARY
    # ----------------------------------------------

    summary = build_summary(split_results)

    summary.to_csv(
        SUMMARY_OUTPUT_FILE,
        index=False
    )

    # ==================================================
    # FINAL REPORT
    # ==================================================

    print("\n" + "=" * 105)
    print("DAY 16 - ORIGINAL vs V3 vs V4 MULTI-SPLIT COMPARISON")
    print("=" * 105)

    print("\nDataset: MovieLens Latest Small")
    print("Movies:", len(movies))
    print("Ratings:", len(ratings))
    print("Random states:", RANDOM_STATES)
    print("Train/Test ratio: 80:20")
    print("Relevance threshold:", RELEVANT_RATING)
    print("Ranking cutoff:", TOP_K)
    print("V3 genre method: TF-IDF cosine similarity")
    print("V4 genre method: Binary Jaccard similarity")
    print("Title/genre weights: 50% / 50%")

    print("\nPER-SPLIT RESULTS:\n")

    print(
        split_results.round(4).to_string(index=False)
    )

    print("\n" + "=" * 105)
    print("AGGREGATE RESULTS: MEAN AND STANDARD DEVIATION")
    print("=" * 105)

    display_columns = [
        "Model",
        "Splits",
        "Precision@10 Mean",
        "Recall@10 Mean",
        "NDCG@10 Mean",
        "NDCG@10 Std",
        "Catalog Coverage (%) Mean"
    ]

    print(
        summary[display_columns]
        .round(4)
        .to_string(index=False)
    )

    best = summary.iloc[0]

    print("\n" + "=" * 105)
    print("BEST MODEL BY MEAN NDCG@10")
    print("=" * 105)

    print("Model:", best["Model"])
    print("Mean NDCG@10:", round(best["NDCG@10 Mean"], 4))
    print("NDCG standard deviation:", round(best["NDCG@10 Std"], 4))
    print("Mean Precision@10:", round(best["Precision@10 Mean"], 4))
    print("Mean Recall@10:", round(best["Recall@10 Mean"], 4))

    print("\nFiles saved:")
    print(SPLIT_OUTPUT_FILE)
    print(SUMMARY_OUTPUT_FILE)


# ==================================================
# PROGRAM ENTRY POINT
# ==================================================

if __name__ == "__main__":

    evaluate_models()
