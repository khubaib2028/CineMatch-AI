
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
RANDOM_STATES = [42, 2026, 7, 21, 100]

TOP_K = 10
RELEVANT_RATING = 4.0

GENRE_WEIGHT = 0.50

BOOTSTRAP_ITERATIONS = 10000
BOOTSTRAP_RANDOM_STATE = 20261217

DETAIL_OUTPUT = "day16_content_v3_paired_split_results.csv"
USER_OUTPUT = "day16_content_v3_paired_user_results.csv"
SUMMARY_OUTPUT = "day16_content_v3_bootstrap_summary.csv"

BASELINE_NAME = "Original Content Baseline"
V3_NAME = "V3 Title 50% / Genre 50%"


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

    ideal_hits = min(
        len(relevant_ids),
        TOP_K
    )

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
        "Precision@10": precision,
        "Recall@10": recall,
        "NDCG@10": ndcg
    }


# ==================================================
# STEP 3: BASELINE RECOMMENDATIONS
# ==================================================

def get_baseline_candidates(
    seed_movie_title,
    movies,
    baseline_matrix,
    excluded_movie_ids,
    movie_title_lookup
):

    recommendations = recommender.recommend_movies(
        seed_movie_title,
        movies,
        baseline_matrix,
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
        .astype(int)
        .tolist()
    )


# ==================================================
# STEP 4: V3 TITLE + GENRE RECOMMENDATIONS
# ==================================================

def get_v3_candidates(
    seed_index,
    movies,
    title_matrix,
    genre_matrix,
    excluded_movie_ids
):

    title_scores = cosine_similarity(
        title_matrix[seed_index],
        title_matrix
    ).flatten()

    genre_scores = cosine_similarity(
        genre_matrix[seed_index],
        genre_matrix
    ).flatten()

    title_weight = 1.0 - GENRE_WEIGHT

    final_scores = (
        title_weight * title_scores
        + GENRE_WEIGHT * genre_scores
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
# STEP 5: EVALUATE ONE SPLIT
# ==================================================

def evaluate_one_split(
    random_state,
    movies,
    ratings,
    baseline_matrix,
    title_matrix,
    genre_matrix,
    movies_by_id,
    movie_positions,
    movie_title_lookup
):

    print("\n" + "=" * 80)
    print(f"EVALUATING RANDOM STATE: {random_state}")
    print("=" * 80)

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

    split_records = []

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

        # Relevant test items.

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

        baseline_ids = get_baseline_candidates(
            seed_movie_title,
            movies,
            baseline_matrix,
            excluded_movie_ids,
            movie_title_lookup
        )

        baseline_metrics = calculate_metrics(
            baseline_ids,
            relevant_ids
        )

        # ------------------------------------------
        # MODEL B: V3 50/50
        # ------------------------------------------

        v3_ids = get_v3_candidates(
            seed_index,
            movies,
            title_matrix,
            genre_matrix,
            excluded_movie_ids
        )

        v3_metrics = calculate_metrics(
            v3_ids,
            relevant_ids
        )

        # ------------------------------------------
        # STORE PAIRED USER RESULTS
        # ------------------------------------------

        split_records.append({

            "Random State": random_state,

            "User ID": int(user_id),

            "Baseline Precision@10": (
                baseline_metrics["Precision@10"]
            ),

            "V3 Precision@10": (
                v3_metrics["Precision@10"]
            ),

            "Baseline Recall@10": (
                baseline_metrics["Recall@10"]
            ),

            "V3 Recall@10": (
                v3_metrics["Recall@10"]
            ),

            "Baseline NDCG@10": (
                baseline_metrics["NDCG@10"]
            ),

            "V3 NDCG@10": (
                v3_metrics["NDCG@10"]
            ),

            "NDCG Difference": (
                v3_metrics["NDCG@10"]
                - baseline_metrics["NDCG@10"]
            )

        })

        if index % 100 == 0:

            print(
                f"Processed {index}/{len(eligible_users)} users..."
            )

    if not split_records:

        raise RuntimeError(
            f"No users evaluated for random state {random_state}."
        )

    split_df = pd.DataFrame(split_records)

    return split_df


# ==================================================
# STEP 6: AGGREGATE PAIRED USER RESULTS
# ==================================================

def aggregate_user_results(split_results):

    user_summary = (
        split_results.groupby("User ID")
        .agg(

            Splits_Evaluated=(
                "Random State",
                "nunique"
            ),

            Baseline_Precision=(
                "Baseline Precision@10",
                "mean"
            ),

            V3_Precision=(
                "V3 Precision@10",
                "mean"
            ),

            Baseline_Recall=(
                "Baseline Recall@10",
                "mean"
            ),

            V3_Recall=(
                "V3 Recall@10",
                "mean"
            ),

            Baseline_NDCG=(
                "Baseline NDCG@10",
                "mean"
            ),

            V3_NDCG=(
                "V3 NDCG@10",
                "mean"
            ),

            Mean_NDCG_Difference=(
                "NDCG Difference",
                "mean"
            )

        )
        .reset_index()
    )

    user_summary = user_summary.rename(
        columns={

            "Splits_Evaluated": "Splits Evaluated",

            "Baseline_Precision": "Baseline Precision@10",

            "V3_Precision": "V3 Precision@10",

            "Baseline_Recall": "Baseline Recall@10",

            "V3_Recall": "V3 Recall@10",

            "Baseline_NDCG": "Baseline NDCG@10",

            "V3_NDCG": "V3 NDCG@10",

            "Mean_NDCG_Difference": "Mean NDCG Difference"

        }
    )

    return user_summary


# ==================================================
# STEP 7: USER-LEVEL BOOTSTRAP
# ==================================================

def bootstrap_ndcg_difference(user_summary):

    differences = (
        user_summary["Mean NDCG Difference"]
        .to_numpy(dtype=float)
    )

    if len(differences) < 2:

        raise ValueError(
            "At least two users are required for bootstrap."
        )

    observed_difference = float(
        np.mean(differences)
    )

    rng = np.random.default_rng(
        BOOTSTRAP_RANDOM_STATE
    )

    bootstrap_means = np.empty(
        BOOTSTRAP_ITERATIONS,
        dtype=float
    )

    number_of_users = len(differences)

    # Resample users, not individual split observations.
    # Each user's repeated split results remain grouped.

    for iteration in range(BOOTSTRAP_ITERATIONS):

        sampled_differences = rng.choice(
            differences,
            size=number_of_users,
            replace=True
        )

        bootstrap_means[iteration] = (
            sampled_differences.mean()
        )

    lower_ci, upper_ci = np.percentile(
        bootstrap_means,
        [2.5, 97.5]
    )

    positive_users = int(
        np.sum(differences > 0)
    )

    negative_users = int(
        np.sum(differences < 0)
    )

    equal_users = int(
        np.sum(differences == 0)
    )

    return {

        "Users": number_of_users,

        "Bootstrap Iterations": BOOTSTRAP_ITERATIONS,

        "Mean NDCG Difference": observed_difference,

        "95% CI Lower": float(lower_ci),

        "95% CI Upper": float(upper_ci),

        "Users V3 Improved": positive_users,

        "Users Baseline Improved": negative_users,

        "Users Equal": equal_users,

        "Users V3 Improved (%)": (
            positive_users / number_of_users * 100
        )

    }


# ==================================================
# STEP 8: MAIN EVALUATION
# ==================================================

def evaluate_models():

    print("\nLoading MovieLens dataset...")

    movies = recommender.load_movies()

    ratings = pd.read_csv("data/ratings.csv")

    print("Movies:", len(movies))
    print("Ratings:", len(ratings))

    # ----------------------------------------------
    # BUILD MODELS ONCE
    # ----------------------------------------------

    print("\nBuilding original baseline model...")

    _, baseline_matrix = recommender.build_model(movies)

    print("Building V3 title and genre models...")

    (
        title_vectorizer,
        title_matrix,
        genre_vectorizer,
        genre_matrix
    ) = v3.build_separated_feature_model(movies)

    print("Title vocabulary:", len(title_vectorizer.vocabulary_))
    print("Genre vocabulary:", len(genre_vectorizer.vocabulary_))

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
    # RUN ALL FIVE SPLITS
    # ----------------------------------------------

    all_split_results = []

    for random_state in RANDOM_STATES:

        split_df = evaluate_one_split(
            random_state=random_state,
            movies=movies,
            ratings=ratings,
            baseline_matrix=baseline_matrix,
            title_matrix=title_matrix,
            genre_matrix=genre_matrix,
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
    # SAVE SPLIT-LEVEL RESULTS
    # ----------------------------------------------

    split_results.to_csv(
        DETAIL_OUTPUT,
        index=False
    )

    print("\nSplit-level results saved:", DETAIL_OUTPUT)

    # ----------------------------------------------
    # AGGREGATE BY USER
    # ----------------------------------------------

    user_summary = aggregate_user_results(
        split_results
    )

    user_summary.to_csv(
        USER_OUTPUT,
        index=False
    )

    print("Paired user results saved:", USER_OUTPUT)

    # ==================================================
    # STEP 9: DESCRIPTIVE METRICS
    # ==================================================

    baseline_ndcg = float(
        user_summary["Baseline NDCG@10"].mean()
    )

    v3_ndcg = float(
        user_summary["V3 NDCG@10"].mean()
    )

    baseline_precision = float(
        user_summary["Baseline Precision@10"].mean()
    )

    v3_precision = float(
        user_summary["V3 Precision@10"].mean()
    )

    baseline_recall = float(
        user_summary["Baseline Recall@10"].mean()
    )

    v3_recall = float(
        user_summary["V3 Recall@10"].mean()
    )

    # ----------------------------------------------
    # BOOTSTRAP CONFIDENCE INTERVAL
    # ----------------------------------------------

    bootstrap_result = bootstrap_ndcg_difference(
        user_summary
    )

    summary_df = pd.DataFrame([{

        "Random States": ", ".join(
            str(value) for value in RANDOM_STATES
        ),

        "Users": bootstrap_result["Users"],

        "Baseline Mean NDCG@10": baseline_ndcg,

        "V3 Mean NDCG@10": v3_ndcg,

        "Mean NDCG Difference": (
            bootstrap_result["Mean NDCG Difference"]
        ),

        "95% CI Lower": (
            bootstrap_result["95% CI Lower"]
        ),

        "95% CI Upper": (
            bootstrap_result["95% CI Upper"]
        ),

        "Baseline Mean Precision@10": baseline_precision,

        "V3 Mean Precision@10": v3_precision,

        "Baseline Mean Recall@10": baseline_recall,

        "V3 Mean Recall@10": v3_recall,

        "Users V3 Improved": (
            bootstrap_result["Users V3 Improved"]
        ),

        "Users Baseline Improved": (
            bootstrap_result["Users Baseline Improved"]
        ),

        "Users Equal": (
            bootstrap_result["Users Equal"]
        ),

        "Users V3 Improved (%)": (
            bootstrap_result["Users V3 Improved (%)"]
        )

    }])

    summary_df.to_csv(
        SUMMARY_OUTPUT,
        index=False
    )

    # ==================================================
    # STEP 10: DISPLAY FINAL RESULTS
    # ==================================================

    print("\n" + "=" * 100)
    print("DAY 16 - PAIRED USER-LEVEL VALIDATION")
    print("=" * 100)

    print("\nRandom states:", RANDOM_STATES)
    print("Total paired users:", bootstrap_result["Users"])
    print("Bootstrap iterations:", BOOTSTRAP_ITERATIONS)

    print("\nMEAN USER-LEVEL METRICS")

    comparison = pd.DataFrame({

        "Metric": [
            "Precision@10",
            "Recall@10",
            "NDCG@10"
        ],

        "Original Baseline": [
            baseline_precision,
            baseline_recall,
            baseline_ndcg
        ],

        "V3 50/50": [
            v3_precision,
            v3_recall,
            v3_ndcg
        ]

    })

    print(
        comparison.round(6).to_string(index=False)
    )

    print("\n" + "=" * 100)
    print("BOOTSTRAP NDCG@10 DIFFERENCE")
    print("=" * 100)

    print(
        "Mean difference (V3 - Baseline):",
        round(
            bootstrap_result["Mean NDCG Difference"],
            6
        )
    )

    print(
        "95% confidence interval:",
        (
            round(bootstrap_result["95% CI Lower"], 6),
            round(bootstrap_result["95% CI Upper"], 6)
        )
    )

    print(
        "Users where V3 improved:",
        bootstrap_result["Users V3 Improved"]
    )

    print(
        "Users where baseline improved:",
        bootstrap_result["Users Baseline Improved"]
    )

    print(
        "Users with equal NDCG:",
        bootstrap_result["Users Equal"]
    )

    print(
        "Users improved by V3 (%):",
        round(
            bootstrap_result["Users V3 Improved (%)"],
            2
        )
    )

    # ----------------------------------------------
    # INTERPRETATION
    # ----------------------------------------------

    lower = bootstrap_result["95% CI Lower"]
    upper = bootstrap_result["95% CI Upper"]

    print("\n" + "=" * 100)
    print("INTERPRETATION")
    print("=" * 100)

    if lower > 0:

        print(
            "The 95% bootstrap confidence interval is entirely positive."
        )

        print(
            "V3 shows evidence of higher mean user-level NDCG@10."
        )

    elif upper < 0:

        print(
            "The 95% bootstrap confidence interval is entirely negative."
        )

        print(
            "The original baseline shows evidence of higher mean user-level NDCG@10."
        )

    else:

        print(
            "The 95% bootstrap confidence interval includes zero."
        )

        print(
            "The observed difference is inconclusive under this bootstrap analysis."
        )

    print("\nFiles saved:")
    print(DETAIL_OUTPUT)
    print(USER_OUTPUT)
    print(SUMMARY_OUTPUT)


# ==================================================
# PROGRAM ENTRY POINT
# ==================================================

if __name__ == "__main__":

    evaluate_models()
