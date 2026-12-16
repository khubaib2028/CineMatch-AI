
"""Day 18: evaluate single-seed vs multi-seed user-profile recommendations.

Models:
1. Single-seed content
2. Multi-seed user-profile content
3. Collaborative Filtering
4. Single-seed content + collaborative hybrid
5. User-profile content + collaborative hybrid

The user profile is built only from training ratings. Test ratings are used
only for relevance evaluation. This is a separate offline experiment.
"""

import numpy as np
import pandas as pd

import recommender
import collaborative_recommender

from content_user_profile import (
    recommend_from_user_profile,
    select_profile_movies,
)

from evaluate_hybrid_v3 import (
    RANDOM_STATE,
    RELEVANT_RATING,
    TOP_K,
    get_collaborative_candidates,
    get_original_content_candidates,
)

from hybrid_recommender_v3 import rank_hybrid_v3_candidates


TEST_SIZE = 0.20
CONTENT_CANDIDATE_LIMIT = 100
CONTENT_WEIGHT = 0.25
PROFILE_MIN_RATING = 4.0
MAX_PROFILE_SEEDS = 20

BOOTSTRAP_ITERATIONS = 10_000
BOOTSTRAP_RANDOM_STATE = 20261220

SUMMARY_OUTPUT = "day18_user_profile_comparison.csv"
USER_OUTPUT = "day18_user_profile_user_metrics.csv"
BOOTSTRAP_OUTPUT = "day18_user_profile_bootstrap.csv"
SEED_OUTPUT = "day18_user_profile_seed_diagnostics.csv"

MODEL_NAMES = [
    "Single-Seed Content",
    "Multi-Seed Profile Content",
    "Collaborative Filtering",
    "Single-Seed Hybrid (Top 100, 25/75)",
    "Profile Hybrid (Top 100, 25/75)",
]


def split_ratings_per_user(ratings):
    """Use the same deterministic 80:20 split as the Day 17 experiment."""
    train_parts = []
    test_parts = []

    for _, user_data in ratings.groupby("userId", sort=True):
        if len(user_data) < 2:
            continue

        user_train, user_test = __import__(
            "sklearn.model_selection",
            fromlist=["train_test_split"],
        ).train_test_split(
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


def _metrics(recommended_ids, relevant_ids):
    ids = [
        int(x)
        for x in recommended_ids[:TOP_K]
    ]

    hits = sum(
        x in relevant_ids
        for x in ids
    )

    precision = hits / TOP_K

    recall = (
        hits / len(relevant_ids)
        if relevant_ids
        else 0.0
    )

    dcg = sum(
        1.0 / np.log2(rank + 2)
        for rank, movie_id in enumerate(ids)
        if movie_id in relevant_ids
    )

    ideal_hits = min(
        len(relevant_ids),
        TOP_K,
    )

    ideal = sum(
        1.0 / np.log2(rank + 2)
        for rank in range(ideal_hits)
    )

    ndcg = dcg / ideal if ideal > 0 else 0.0

    return precision, recall, ndcg


def _bootstrap_paired(
    a,
    b,
    iterations,
    random_state,
):
    """User-level paired bootstrap; difference is profile minus baseline."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    if a.shape != b.shape or a.size == 0:
        raise ValueError(
            "Paired arrays must have equal nonzero length."
        )

    differences = b - a
    rng = np.random.default_rng(random_state)

    indices = rng.integers(
        0,
        len(differences),
        size=(iterations, len(differences)),
    )

    means = differences[indices].mean(axis=1)

    lower, upper = np.percentile(
        means,
        [2.5, 97.5],
    )

    return {
        "Users": int(len(differences)),
        "Baseline Mean": float(a.mean()),
        "Profile Mean": float(b.mean()),
        "Mean Difference (Profile - Baseline)": float(
            differences.mean()
        ),
        "95% CI Lower": float(lower),
        "95% CI Upper": float(upper),
        "Bootstrap P(Profile > Baseline)": float(
            np.mean(means > 0.0)
        ),
        "Profile Users Better": int(
            np.sum(differences > 1e-12)
        ),
        "Baseline Users Better": int(
            np.sum(differences < -1e-12)
        ),
        "Tied Users": int(
            np.sum(np.abs(differences) <= 1e-12)
        ),
    }


def evaluate_day18():
    print(
        "\nLoading MovieLens dataset for Day 18 user-profile experiment..."
    )

    movies = recommender.load_movies()
    ratings = pd.read_csv("data/ratings.csv")

    # Use this file's local split function. It matches Day 17's 80:20,
    # random-state-42 split and avoids a helper-signature mismatch.
    train_ratings, test_ratings = split_ratings_per_user(ratings)

    print("Movies:", len(movies))
    print("Ratings:", len(ratings))
    print("Training ratings:", len(train_ratings))
    print("Testing ratings:", len(test_ratings))

    print("\nBuilding original content model...")
    _, tfidf_matrix = recommender.build_model(movies)

    print("\nBuilding collaborative model...")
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

    print("Eligible users:", len(eligible_users))

    movies_by_id = (
        movies.drop_duplicates("movieId")
        .set_index("movieId")
    )

    movie_title_lookup = (
        movies[["movieId", "title"]]
        .drop_duplicates("title")
    )

    metric_store = {
        name: {
            "precision": [],
            "recall": [],
            "ndcg": [],
            "users_with_recs": 0,
            "items": set(),
        }
        for name in MODEL_NAMES
    }

    user_rows = []
    seed_rows = []
    evaluated_users = 0

    print(
        "\nStarting single-seed vs multi-seed profile evaluation...\n"
    )

    for index, user_id in enumerate(
        eligible_users,
        start=1,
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

        relevant_ids = set(
            user_test.loc[
                user_test["rating"] >= RELEVANT_RATING,
                "movieId",
            ].astype(int)
        )

        if not relevant_ids:
            continue

        liked_train = user_train[
            user_train["rating"] >= PROFILE_MIN_RATING
        ]

        if liked_train.empty:
            highest = user_train["rating"].max()

            seed_pool = user_train[
                user_train["rating"] == highest
            ]
        else:
            seed_pool = liked_train

        # Match the deterministic single-seed choice used in earlier experiments.
        seed_row = seed_pool.sample(
            n=1,
            random_state=RANDOM_STATE,
        ).iloc[0]

        seed_movie_id = int(seed_row["movieId"])

        if seed_movie_id not in movies_by_id.index:
            continue

        seed_title = movies_by_id.loc[
            seed_movie_id,
            "title",
        ]

        rated_ids = set(
            rating_matrix.loc[user_id]
            .dropna()
            .index.astype(int)
        )

        excluded_ids = rated_ids | {seed_movie_id}

        # ----------------------------------------------
        # SINGLE-SEED CONTENT CANDIDATES
        # ----------------------------------------------

        single_full = get_original_content_candidates(
            seed_title,
            movies,
            tfidf_matrix,
            excluded_ids,
            movie_title_lookup,
        )

        single_short = (
            single_full
            .head(CONTENT_CANDIDATE_LIMIT)
            .copy()
        )

        # ----------------------------------------------
        # MULTI-SEED USER PROFILE CANDIDATES
        # ----------------------------------------------

        profile_full = recommend_from_user_profile(
            user_ratings=user_train,
            movies=movies,
            tfidf_matrix=tfidf_matrix,
            top_n=CONTENT_CANDIDATE_LIMIT,
            min_rating=PROFILE_MIN_RATING,
            max_seed_movies=MAX_PROFILE_SEEDS,
        )

        profile_short = profile_full.rename(
            columns={
                "similarity_score": "content_similarity"
            }
        )[[
            "movieId",
            "content_similarity",
        ]].copy()

        profile_short = profile_short[
            ~profile_short["movieId"]
            .astype(int)
            .isin(excluded_ids)
        ].head(CONTENT_CANDIDATE_LIMIT)

        selected_profile_movies = select_profile_movies(
            user_train,
            movies,
            min_rating=PROFILE_MIN_RATING,
            max_seed_movies=MAX_PROFILE_SEEDS,
        )

        # ----------------------------------------------
        # SHARED COLLABORATIVE CANDIDATES
        # ----------------------------------------------

        collaborative = get_collaborative_candidates(
            user_id,
            movies,
            rating_matrix,
            user_means,
            user_similarity,
            excluded_ids,
        )

        collaborative_ids = (
            collaborative["movieId"]
            .head(TOP_K)
            .astype(int)
            .tolist()
        )

        # ----------------------------------------------
        # SINGLE-SEED HYBRID
        # ----------------------------------------------

        single_hybrid = rank_hybrid_v3_candidates(
            content_candidates=single_short,
            collaborative_candidates=collaborative,
            movies=movies,
            selected_movie_ids={seed_movie_id},
            rated_movie_ids=rated_ids,
            top_n=TOP_K,
            content_weight=CONTENT_WEIGHT,
        )

        # ----------------------------------------------
        # MULTI-SEED PROFILE HYBRID
        # ----------------------------------------------

        profile_hybrid = rank_hybrid_v3_candidates(
            content_candidates=profile_short,
            collaborative_candidates=collaborative,
            movies=movies,
            selected_movie_ids={seed_movie_id},
            rated_movie_ids=rated_ids,
            top_n=TOP_K,
            content_weight=CONTENT_WEIGHT,
        )

        # ----------------------------------------------
        # RECOMMENDATION MAP
        # ----------------------------------------------

        recommendation_map = {
            "Single-Seed Content": (
                single_short["movieId"]
                .head(TOP_K)
                .astype(int)
                .tolist()
            ),

            "Multi-Seed Profile Content": (
                profile_short["movieId"]
                .head(TOP_K)
                .astype(int)
                .tolist()
            ),

            "Collaborative Filtering": collaborative_ids,

            "Single-Seed Hybrid (Top 100, 25/75)": (
                single_hybrid["movieId"]
                .astype(int)
                .tolist()
            ),

            "Profile Hybrid (Top 100, 25/75)": (
                profile_hybrid["movieId"]
                .astype(int)
                .tolist()
            ),
        }

        row = {
            "User ID": int(user_id),
            "Seed Movie ID": seed_movie_id,
            "Seed Movie": seed_title,
            "Profile Seed Count": len(selected_profile_movies),
            "Profile Seed Movie IDs": ",".join(
                selected_profile_movies["movieId"]
                .astype(int)
                .astype(str)
            ),
        }

        # ----------------------------------------------
        # RECORD METRICS
        # ----------------------------------------------

        for model_name, ids in recommendation_map.items():

            precision, recall, ndcg = _metrics(
                ids,
                relevant_ids,
            )

            row[f"{model_name} Precision@10"] = precision
            row[f"{model_name} Recall@10"] = recall
            row[f"{model_name} NDCG@10"] = ndcg

            store = metric_store[model_name]

            store["precision"].append(precision)
            store["recall"].append(recall)
            store["ndcg"].append(ndcg)

            if ids:
                store["users_with_recs"] += 1
                store["items"].update(ids)

        row["Single-Profile Content Top10 Overlap"] = len(
            set(
                recommendation_map["Single-Seed Content"]
            )
            &
            set(
                recommendation_map["Multi-Seed Profile Content"]
            )
        )

        row["Single-Profile Hybrid Top10 Overlap"] = len(
            set(
                recommendation_map[
                    "Single-Seed Hybrid (Top 100, 25/75)"
                ]
            )
            &
            set(
                recommendation_map[
                    "Profile Hybrid (Top 100, 25/75)"
                ]
            )
        )

        user_rows.append(row)

        seed_rows.append(
            {
                "User ID": int(user_id),
                "Profile Seed Count": len(selected_profile_movies),
                "Used Fallback Highest Rated": bool(
                    liked_train.empty
                ),
            }
        )

        evaluated_users += 1

        if index % 50 == 0:
            print(
                f"Processed {index}/{len(eligible_users)} users..."
            )

    if evaluated_users == 0:
        raise RuntimeError(
            "No eligible users were evaluated."
        )

    # ----------------------------------------------
    # SUMMARY METRICS
    # ----------------------------------------------

    catalog_size = int(
        movies["movieId"].nunique()
    )

    summary_rows = []

    for model_name in MODEL_NAMES:
        store = metric_store[model_name]

        summary_rows.append(
            {
                "Model": model_name,
                "Evaluated Users": len(store["precision"]),
                "Precision@10": float(
                    np.mean(store["precision"])
                ),
                "Recall@10": float(
                    np.mean(store["recall"])
                ),
                "NDCG@10": float(
                    np.mean(store["ndcg"])
                ),
                "User Coverage (%)": (
                    store["users_with_recs"]
                    / evaluated_users
                    * 100.0
                ),
                "Catalog Coverage (%)": (
                    len(store["items"])
                    / catalog_size
                    * 100.0
                ),
            }
        )

    summary_df = (
        pd.DataFrame(summary_rows)
        .sort_values(
            "NDCG@10",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    user_df = pd.DataFrame(user_rows)
    seed_df = pd.DataFrame(seed_rows)

    # ----------------------------------------------
    # PAIRED USER-LEVEL BOOTSTRAP
    # ----------------------------------------------

    bootstrap_rows = []

    comparisons = [
        (
            "Profile Content - Single-Seed Content",
            "Single-Seed Content",
            "Multi-Seed Profile Content",
        ),
        (
            "Profile Hybrid - Single-Seed Hybrid",
            "Single-Seed Hybrid (Top 100, 25/75)",
            "Profile Hybrid (Top 100, 25/75)",
        ),
    ]

    for comparison_name, baseline, profile in comparisons:

        for metric in [
            "Precision@10",
            "Recall@10",
            "NDCG@10",
        ]:

            stats = _bootstrap_paired(
                user_df[f"{baseline} {metric}"].to_numpy(),
                user_df[f"{profile} {metric}"].to_numpy(),
                BOOTSTRAP_ITERATIONS,
                BOOTSTRAP_RANDOM_STATE + len(bootstrap_rows),
            )

            bootstrap_rows.append(
                {
                    "Comparison": comparison_name,
                    "Metric": metric,
                    "Bootstrap Iterations": BOOTSTRAP_ITERATIONS,
                    **stats,
                }
            )

    bootstrap_df = pd.DataFrame(bootstrap_rows)

    # ----------------------------------------------
    # PROFILE SEED DIAGNOSTICS
    # ----------------------------------------------

    seed_summary = pd.DataFrame(
        [
            {
                "Evaluated Users": evaluated_users,
                "Mean Profile Seeds": seed_df[
                    "Profile Seed Count"
                ].mean(),
                "Median Profile Seeds": seed_df[
                    "Profile Seed Count"
                ].median(),
                "Min Profile Seeds": seed_df[
                    "Profile Seed Count"
                ].min(),
                "Max Profile Seeds": seed_df[
                    "Profile Seed Count"
                ].max(),
                "Users Using Fallback": int(
                    seed_df["Used Fallback Highest Rated"].sum()
                ),
                "Max Profile Seeds Setting": MAX_PROFILE_SEEDS,
                "Profile Minimum Rating": PROFILE_MIN_RATING,
            }
        ]
    )

    # ----------------------------------------------
    # SAVE OUTPUT FILES
    # ----------------------------------------------

    summary_df.to_csv(
        SUMMARY_OUTPUT,
        index=False,
    )

    user_df.to_csv(
        USER_OUTPUT,
        index=False,
    )

    bootstrap_df.to_csv(
        BOOTSTRAP_OUTPUT,
        index=False,
    )

    seed_summary.to_csv(
        SEED_OUTPUT,
        index=False,
    )

    # ----------------------------------------------
    # DISPLAY RESULTS
    # ----------------------------------------------

    print("\n" + "=" * 100)
    print(
        "DAY 18 - SINGLE-SEED VS MULTI-SEED USER-PROFILE RECOMMENDATIONS"
    )
    print("=" * 100)

    print("Successfully evaluated users:", evaluated_users)
    print("Random state:", RANDOM_STATE)
    print("Relevant rating threshold:", RELEVANT_RATING)
    print("Profile rating threshold:", PROFILE_MIN_RATING)
    print("Maximum profile seeds:", MAX_PROFILE_SEEDS)
    print("Content shortlist:", CONTENT_CANDIDATE_LIMIT)
    print("Hybrid content weight:", CONTENT_WEIGHT)

    print("\nMODEL COMPARISON (sorted by NDCG@10):\n")
    print(
        summary_df.round(5).to_string(index=False)
    )

    print("\nPAIRED USER-LEVEL BOOTSTRAP (PROFILE - BASELINE):\n")
    print(
        bootstrap_df.round(5).to_string(index=False)
    )

    print("\nPROFILE SEED DIAGNOSTICS:\n")
    print(
        seed_summary.round(3).to_string(index=False)
    )

    print("\nSaved files:")

    for filename in [
        SUMMARY_OUTPUT,
        USER_OUTPUT,
        BOOTSTRAP_OUTPUT,
        SEED_OUTPUT,
    ]:
        print(" -", filename)

    print(
        "\nNote: bootstrap intervals are conditional on this MovieLens dataset "
        "and the fixed random-state split. They do not establish generalization "
        "to other datasets or split seeds."
    )

    return (
        summary_df,
        user_df,
        bootstrap_df,
        seed_summary,
    )


if __name__ == "__main__":
    evaluate_day18()
