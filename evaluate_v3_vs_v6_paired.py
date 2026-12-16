
import math
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity

import recommender
import content_recommender_v3 as v3
import content_recommender_v6 as v6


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

V3_NAME = "V3 Word TF-IDF + Genre Cosine"
V6_NAME = "V6 Character TF-IDF + Genre Cosine"

DETAIL_OUTPUT = "day16_v3_v6_paired_split_results.csv"
USER_OUTPUT = "day16_v3_v6_paired_user_results.csv"
SUMMARY_OUTPUT = "day16_v3_v6_bootstrap_summary.csv"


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
        "precision": precision,
        "recall": recall,
        "ndcg": ndcg
    }


# ==================================================
# STEP 3: COMMON RANKING FUNCTION
# ==================================================

def rank_candidates(
    movies,
    scores,
    excluded_movie_ids
):

    candidates = pd.DataFrame({

        "movieId": (
            movies["movieId"].astype(int).to_numpy()
        ),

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
# STEP 4: EVALUATE ONE SPLIT
# ==================================================

def evaluate_one_split(
    random_state,
    movies,
    ratings,
    word_title_matrix,
    character_matrix,
    genre_matrix,
    movies_by_id,
    movie_positions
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

        seed_index = movie_positions[seed_movie_id]

        # ------------------------------------------
        # EXCLUDE TRAINING-RATED MOVIES AND SEED
        # ------------------------------------------

        excluded_movie_ids = set(
            user_train["movieId"].astype(int)
        )

        excluded_movie_ids.add(seed_movie_id)

        # ------------------------------------------
        # CALCULATE GENRE SIMILARITY
        # ------------------------------------------

        genre_scores = cosine_similarity(
            genre_matrix[seed_index],
            genre_matrix
        ).flatten()

        # ------------------------------------------
        # MODEL A: V3 WORD-LEVEL TITLE
        # ------------------------------------------

        word_scores = cosine_similarity(
            word_title_matrix[seed_index],
            word_title_matrix
        ).flatten()

        v3_scores = (
            (1.0 - GENRE_WEIGHT) * word_scores
            + GENRE_WEIGHT * genre_scores
        )

        v3_ids = rank_candidates(
            movies,
            v3_scores,
            excluded_movie_ids
        )

        v3_metrics = calculate_metrics(
            v3_ids,
            relevant_ids
        )

        # ------------------------------------------
        # MODEL B: V6 CHARACTER-LEVEL TITLE
        # ------------------------------------------

        character_scores = cosine_similarity(
            character_matrix[seed_index],
            character_matrix
        ).flatten()

        v6_scores = (
            (1.0 - GENRE_WEIGHT) * character_scores
            + GENRE_WEIGHT * genre_scores
        )

        v6_ids = rank_candidates(
            movies,
            v6_scores,
            excluded_movie_ids
        )

        v6_metrics = calculate_metrics(
            v6_ids,
            relevant_ids
        )

        # ------------------------------------------
        # STORE PAIRED RESULTS
        # ------------------------------------------

        split_records.append({

            "Random State": random_state,

            "User ID": int(user_id),

            "V3 Precision@10": v3_metrics["precision"],

            "V6 Precision@10": v6_metrics["precision"],

            "V3 Recall@10": v3_metrics["recall"],

            "V6 Recall@10": v6_metrics["recall"],

            "V3 NDCG@10": v3_metrics["ndcg"],

            "V6 NDCG@10": v6_metrics["ndcg"],

            "NDCG Difference (V3 - V6)": (
                v3_metrics["ndcg"] - v6_metrics["ndcg"]
            )

        })

        if index % 100 == 0:

            print(
                f"Processed {index}/{len(eligible_users)} users..."
            )

    if not split_records:

        raise RuntimeError(
            f"No paired users evaluated for random state {random_state}."
        )

    split_df = pd.DataFrame(split_records)

    print("\nPaired split observations:", len(split_df))

    print(
        "Mean V3 NDCG@10:",
        round(split_df["V3 NDCG@10"].mean(), 6)
    )

    print(
        "Mean V6 NDCG@10:",
        round(split_df["V6 NDCG@10"].mean(), 6)
    )

    return split_df


# ==================================================
# STEP 5: AGGREGATE USER-LEVEL RESULTS
# ==================================================

def aggregate_user_results(split_results):

    user_summary = (
        split_results.groupby("User ID")
        .agg(

            Splits_Evaluated=(
                "Random State",
                "nunique"
            ),

            V3_Precision=(
                "V3 Precision@10",
                "mean"
            ),

            V6_Precision=(
                "V6 Precision@10",
                "mean"
            ),

            V3_Recall=(
                "V3 Recall@10",
                "mean"
            ),

            V6_Recall=(
                "V6 Recall@10",
                "mean"
            ),

            V3_NDCG=(
                "V3 NDCG@10",
                "mean"
            ),

            V6_NDCG=(
                "V6 NDCG@10",
                "mean"
            ),

            Mean_NDCG_Difference=(
                "NDCG Difference (V3 - V6)",
                "mean"
            )

        )
        .reset_index()
    )

    user_summary = user_summary.rename(
        columns={

            "Splits_Evaluated": "Splits Evaluated",

            "V3_Precision": "V3 Precision@10",

            "V6_Precision": "V6 Precision@10",

            "V3_Recall": "V3 Recall@10",

            "V6_Recall": "V6 Recall@10",

            "V3_NDCG": "V3 NDCG@10",

            "V6_NDCG": "V6 NDCG@10",

            "Mean_NDCG_Difference": (
                "Mean NDCG Difference (V3 - V6)"
            )

        }
    )

    return user_summary


# ==================================================
# STEP 6: USER-CLUSTER BOOTSTRAP
# ==================================================

def bootstrap_ndcg_difference(user_summary):

    differences = (
        user_summary[
            "Mean NDCG Difference (V3 - V6)"
        ]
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

        "Users V6 Improved": negative_users,

        "Users Equal": equal_users,

        "Users V3 Improved (%)": (
            positive_users / number_of_users * 100
        )

    }


# ==================================================
# STEP 7: MAIN PROGRAM
# ==================================================

def evaluate_models():

    print("\nLoading MovieLens dataset...")

    movies = recommender.load_movies()

    ratings = pd.read_csv("data/ratings.csv")

    print("Movies:", len(movies))
    print("Ratings:", len(ratings))

    # ----------------------------------------------
    # BUILD V3 WORD-LEVEL MODEL
    # ----------------------------------------------

    print("\nBuilding V3 word-level title model...")

    (
        word_vectorizer,
        word_title_matrix,
        genre_vectorizer,
        genre_matrix
    ) = v3.build_separated_feature_model(movies)

    # ----------------------------------------------
    # BUILD V6 CHARACTER-LEVEL MODEL
    # ----------------------------------------------

    print("Building V6 character-level title model...")

    (
        char_vectorizer,
        character_matrix,
        _,
        _
    ) = v6.build_char_ngram_model(movies)

    print("\nFeature information:")
    print("V3 word vocabulary:", len(word_vectorizer.vocabulary_))
    print("V6 character vocabulary:", len(char_vectorizer.vocabulary_))
    print("Genre vocabulary:", len(genre_vectorizer.vocabulary_))

    # ----------------------------------------------
    # LOOKUP TABLES
    # ----------------------------------------------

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
            word_title_matrix=word_title_matrix,
            character_matrix=character_matrix,
            genre_matrix=genre_matrix,
            movies_by_id=movies_by_id,
            movie_positions=movie_positions
        )

        all_split_results.append(split_df)

    split_results = pd.concat(
        all_split_results,
        ignore_index=True
    )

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

    # ----------------------------------------------
    # DESCRIPTIVE METRICS
    # ----------------------------------------------

    mean_metrics = {

        "V3 Mean Precision@10": (
            user_summary["V3 Precision@10"].mean()
        ),

        "V6 Mean Precision@10": (
            user_summary["V6 Precision@10"].mean()
        ),

        "V3 Mean Recall@10": (
            user_summary["V3 Recall@10"].mean()
        ),

        "V6 Mean Recall@10": (
            user_summary["V6 Recall@10"].mean()
        ),

        "V3 Mean NDCG@10": (
            user_summary["V3 NDCG@10"].mean()
        ),

        "V6 Mean NDCG@10": (
            user_summary["V6 NDCG@10"].mean()
        )

    }

    # ----------------------------------------------
    # BOOTSTRAP
    # ----------------------------------------------

    bootstrap_result = bootstrap_ndcg_difference(
        user_summary
    )

    summary_df = pd.DataFrame([{

        "Random States": ", ".join(
            str(value) for value in RANDOM_STATES
        ),

        "Users": bootstrap_result["Users"],

        **mean_metrics,

        "Mean NDCG Difference (V3 - V6)": (
            bootstrap_result["Mean NDCG Difference"]
        ),

        "95% CI Lower": (
            bootstrap_result["95% CI Lower"]
        ),

        "95% CI Upper": (
            bootstrap_result["95% CI Upper"]
        ),

        "Users V3 Improved": (
            bootstrap_result["Users V3 Improved"]
        ),

        "Users V6 Improved": (
            bootstrap_result["Users V6 Improved"]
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
    # STEP 8: FINAL REPORT
    # ==================================================

    print("\n" + "=" * 100)
    print("DAY 16 - PAIRED V3 vs V6 VALIDATION")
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

        "V3 Word TF-IDF": [
            mean_metrics["V3 Mean Precision@10"],
            mean_metrics["V3 Mean Recall@10"],
            mean_metrics["V3 Mean NDCG@10"]
        ],

        "V6 Character TF-IDF": [
            mean_metrics["V6 Mean Precision@10"],
            mean_metrics["V6 Mean Recall@10"],
            mean_metrics["V6 Mean NDCG@10"]
        ]

    })

    print(
        comparison.round(6).to_string(index=False)
    )

    print("\n" + "=" * 100)
    print("BOOTSTRAP NDCG@10 DIFFERENCE (V3 - V6)")
    print("=" * 100)

    print(
        "Mean difference:",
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
        "Users where V6 improved:",
        bootstrap_result["Users V6 Improved"]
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
            "The 95% bootstrap interval is entirely positive."
        )

        print(
            "V3 shows evidence of higher mean user-level NDCG@10 than V6."
        )

    elif upper < 0:

        print(
            "The 95% bootstrap interval is entirely negative."
        )

        print(
            "V6 shows evidence of higher mean user-level NDCG@10 than V3."
        )

    else:

        print(
            "The 95% bootstrap interval includes zero."
        )

        print(
            "The observed ranking difference is inconclusive."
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
