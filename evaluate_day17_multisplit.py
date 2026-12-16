
"""Day 17: five-split validation of raw-score Top-100 hybrid models.

Compares Collaborative Filtering, Original Hybrid and V3 Hybrid using the
same per-user split, seed movie and collaborative candidate list within each
split. The content shortlist is Top 100 and the hybrid content/collaborative
weights are fixed at 25% / 75%.

This is an offline experiment. It does not modify production recommenders.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import recommender
import collaborative_recommender
import content_recommender_v3

from evaluate_hybrid_v3 import (
    MIN_SUPPORT,
    NEIGHBOR_COUNT,
    REGULARIZATION,
    RELEVANT_RATING,
    TOP_K,
    get_collaborative_candidates,
    get_original_content_candidates,
    get_v3_content_candidates,
)
from hybrid_recommender_v3 import rank_hybrid_v3_candidates


# ==================================================
# CONFIGURATION
# ==================================================

RANDOM_STATES = [42, 2026, 7, 21, 100]
TEST_SIZE = 0.20
CONTENT_CANDIDATE_LIMIT = 100
CONTENT_WEIGHT = 0.25
V3_GENRE_WEIGHT = 0.50
BOOTSTRAP_ITERATIONS = 10_000
BOOTSTRAP_RANDOM_STATE = 20261219

SPLIT_OUTPUT = "day17_multisplit_split_results.csv"
SUMMARY_OUTPUT = "day17_multisplit_model_summary.csv"
USER_OUTPUT = "day17_multisplit_paired_user_metrics.csv"
BOOTSTRAP_OUTPUT = "day17_multisplit_bootstrap_summary.csv"
CANDIDATE_OUTPUT = "day17_multisplit_candidate_diagnostics.csv"

MODEL_NAMES = [
    "Collaborative Filtering",
    "Original Hybrid (Top 100, 25/75)",
    "V3 Hybrid (Top 100, 25/75)",
]


def split_ratings_per_user(ratings, random_state):
    """Create a deterministic 80:20 train/test split separately per user."""
    train_parts = []
    test_parts = []

    for _, user_data in ratings.groupby("userId", sort=True):
        if len(user_data) < 2:
            continue

        user_train, user_test = train_test_split(
            user_data,
            test_size=TEST_SIZE,
            random_state=random_state,
        )
        train_parts.append(user_train)
        test_parts.append(user_test)

    if not train_parts or not test_parts:
        raise ValueError(
            f"Unable to create train/test split for random_state={random_state}."
        )

    return (
        pd.concat(train_parts, ignore_index=True),
        pd.concat(test_parts, ignore_index=True),
    )


def calculate_user_metrics(recommended_ids, relevant_ids):
    """Return Precision@K, Recall@K and binary NDCG@K."""
    selected = [int(movie_id) for movie_id in recommended_ids[:TOP_K]]
    hits = sum(movie_id in relevant_ids for movie_id in selected)

    precision = hits / TOP_K
    recall = hits / len(relevant_ids) if relevant_ids else 0.0

    dcg = sum(
        1.0 / np.log2(rank + 2)
        for rank, movie_id in enumerate(selected)
        if movie_id in relevant_ids
    )

    ideal_hits = min(len(relevant_ids), TOP_K)
    ideal_dcg = sum(
        1.0 / np.log2(rank + 2)
        for rank in range(ideal_hits)
    )
    ndcg = dcg / ideal_dcg if ideal_dcg > 0 else 0.0

    return precision, recall, ndcg


def calculate_catalog_coverage(recommended_ids, catalog_size):
    """Return catalogue coverage as a percentage."""
    return (
        len(set(recommended_ids)) / catalog_size * 100.0
        if catalog_size else 0.0
    )


def bootstrap_user_cluster_difference(
    user_metrics,
    model_a,
    model_b,
    metric,
    iterations,
    random_state,
):
    """Bootstrap paired user means; each user is resampled as one cluster.

    Repeated observations for a user across the five splits are averaged first,
    so a user's multiple split results are never treated as independent users.
    Difference is model_b minus model_a.
    """
    column_a = f"{model_a} {metric}"
    column_b = f"{model_b} {metric}"

    per_user = (
        user_metrics.groupby("User ID")[[column_a, column_b]]
        .mean()
        .dropna()
    )

    if per_user.empty:
        raise ValueError("No paired user observations available for bootstrap.")

    values_a = per_user[column_a].to_numpy(dtype=float)
    values_b = per_user[column_b].to_numpy(dtype=float)
    differences = values_b - values_a

    rng = np.random.default_rng(random_state)
    indices = rng.integers(
        0,
        len(differences),
        size=(iterations, len(differences)),
    )
    bootstrap_means = differences[indices].mean(axis=1)
    lower, upper = np.percentile(bootstrap_means, [2.5, 97.5])

    epsilon = 1e-12
    return {
        "Users": int(len(differences)),
        "Original Mean": float(values_a.mean()),
        "V3 Mean": float(values_b.mean()),
        "Mean Difference (B - A)": float(differences.mean()),
        "95% CI Lower": float(lower),
        "95% CI Upper": float(upper),
        "Bootstrap P(B > A)": float(np.mean(bootstrap_means > 0.0)),
        "V3 Users Better": int(np.sum(differences > epsilon)),
        "Original Users Better": int(np.sum(differences < -epsilon)),
        "Tied Users": int(np.sum(np.abs(differences) <= epsilon)),
    }


def evaluate_one_split(
    random_state,
    movies,
    ratings,
    original_tfidf_matrix,
    title_matrix,
    genre_matrix,
    movie_title_lookup,
    movies_by_id,
):
    """Evaluate the three models for one fixed split seed."""
    print(f"\n--- Random state {random_state} ---")

    train_ratings, test_ratings = split_ratings_per_user(
        ratings,
        random_state,
    )

    print(
        f"Training ratings: {len(train_ratings)} | "
        f"Testing ratings: {len(test_ratings)}"
    )

    rating_matrix, user_means, user_similarity = (
        collaborative_recommender.build_collaborative_model(train_ratings)
    )

    eligible_users = (
        test_ratings.loc[
            test_ratings["rating"] >= RELEVANT_RATING,
            "userId",
        ]
        .drop_duplicates()
        .tolist()
    )

    split_user_rows = []
    candidate_rows = []
    recommended_by_model = {name: set() for name in MODEL_NAMES}
    users_with_recommendations = {name: 0 for name in MODEL_NAMES}
    evaluated_users = 0

    for index, user_id in enumerate(eligible_users, start=1):
        user_train = train_ratings[train_ratings["userId"] == user_id]
        user_test = test_ratings[test_ratings["userId"] == user_id]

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
            random_state=random_state,
        ).iloc[0]
        seed_movie_id = int(seed_row["movieId"])

        if seed_movie_id not in movies_by_id.index:
            continue

        seed_title = movies_by_id.loc[seed_movie_id, "title"]
        rated_ids = set(
            rating_matrix.loc[user_id]
            .dropna()
            .index.astype(int)
        )
        excluded_ids = rated_ids | {seed_movie_id}

        # Generate independent content rankings then retain exactly Top 100.
        original_full = get_original_content_candidates(
            seed_title,
            movies,
            original_tfidf_matrix,
            excluded_ids,
            movie_title_lookup,
        )
        v3_full = get_v3_content_candidates(
            seed_title,
            movies,
            title_matrix,
            genre_matrix,
            excluded_ids,
        )
        original_short = original_full.head(CONTENT_CANDIDATE_LIMIT).copy()
        v3_short = v3_full.head(CONTENT_CANDIDATE_LIMIT).copy()

        # One collaborative candidate list is shared by all three models.
        collaborative = get_collaborative_candidates(
            user_id,
            movies,
            rating_matrix,
            user_means,
            user_similarity,
            excluded_ids,
        )

        cf_ranked_ids = (
            collaborative["movieId"].head(TOP_K).astype(int).tolist()
        )
        original_ranked = rank_hybrid_v3_candidates(
            content_candidates=original_short,
            collaborative_candidates=collaborative,
            movies=movies,
            selected_movie_ids={seed_movie_id},
            rated_movie_ids=rated_ids,
            top_n=TOP_K,
            content_weight=CONTENT_WEIGHT,
        )
        v3_ranked = rank_hybrid_v3_candidates(
            content_candidates=v3_short,
            collaborative_candidates=collaborative,
            movies=movies,
            selected_movie_ids={seed_movie_id},
            rated_movie_ids=rated_ids,
            top_n=TOP_K,
            content_weight=CONTENT_WEIGHT,
        )

        recommendations = {
            "Collaborative Filtering": cf_ranked_ids,
            "Original Hybrid (Top 100, 25/75)": (
                original_ranked["movieId"].astype(int).tolist()
            ),
            "V3 Hybrid (Top 100, 25/75)": (
                v3_ranked["movieId"].astype(int).tolist()
            ),
        }

        row = {
            "Random State": random_state,
            "User ID": int(user_id),
            "Seed Movie ID": seed_movie_id,
            "Seed Movie": seed_title,
        }

        for model_name, ids in recommendations.items():
            precision, recall, ndcg = calculate_user_metrics(
                ids,
                relevant_ids,
            )
            row[f"{model_name} Precision@10"] = precision
            row[f"{model_name} Recall@10"] = recall
            row[f"{model_name} NDCG@10"] = ndcg

            if ids:
                users_with_recommendations[model_name] += 1
                recommended_by_model[model_name].update(ids)

        original_set = set(recommendations[MODEL_NAMES[1]])
        v3_set = set(recommendations[MODEL_NAMES[2]])
        row["Original-V3 Top10 Overlap"] = len(original_set & v3_set)
        row["Original-V3 Top10 Jaccard"] = (
            len(original_set & v3_set) / len(original_set | v3_set)
            if original_set | v3_set else 1.0
        )
        split_user_rows.append(row)

        # Confirm that the collaborative-only portion of the union is nonzero.
        original_ids = set(original_short["movieId"].astype(int))
        v3_ids = set(v3_short["movieId"].astype(int))
        cf_ids = set(collaborative["movieId"].astype(int))
        candidate_rows.append(
            {
                "Random State": random_state,
                "User ID": int(user_id),
                "Original Content Candidates": len(original_ids),
                "V3 Content Candidates": len(v3_ids),
                "Collaborative Candidates": len(cf_ids),
                "Original Collaborative Only": len(cf_ids - original_ids),
                "V3 Collaborative Only": len(cf_ids - v3_ids),
                "Original Both Signals": len(cf_ids & original_ids),
                "V3 Both Signals": len(cf_ids & v3_ids),
            }
        )

        evaluated_users += 1
        if index % 100 == 0:
            print(f"Processed {index}/{len(eligible_users)} users...")

    if evaluated_users == 0:
        raise RuntimeError(
            f"No eligible users were evaluated for random_state={random_state}."
        )

    user_df = pd.DataFrame(split_user_rows)
    candidate_df = pd.DataFrame(candidate_rows)
    catalog_size = int(movies["movieId"].nunique())

    summary_rows = []
    for model_name in MODEL_NAMES:
        summary_rows.append(
            {
                "Random State": random_state,
                "Model": model_name,
                "Evaluated Users": evaluated_users,
                "Precision@10": user_df[
                    f"{model_name} Precision@10"
                ].mean(),
                "Recall@10": user_df[
                    f"{model_name} Recall@10"
                ].mean(),
                "NDCG@10": user_df[
                    f"{model_name} NDCG@10"
                ].mean(),
                "User Coverage (%)": (
                    users_with_recommendations[model_name]
                    / evaluated_users
                    * 100.0
                ),
                "Catalog Coverage (%)": calculate_catalog_coverage(
                    recommended_by_model[model_name],
                    catalog_size,
                ),
            }
        )

    print(f"Evaluated users for random_state={random_state}: {evaluated_users}")
    return (
        pd.DataFrame(summary_rows),
        user_df,
        candidate_df,
    )


def main():
    print("\nLoading MovieLens dataset for five-split validation...")
    movies = recommender.load_movies()
    ratings = pd.read_csv("data/ratings.csv")

    print("Movies:", len(movies))
    print("Ratings:", len(ratings))
    print("Random states:", RANDOM_STATES)
    print("Content shortlist:", CONTENT_CANDIDATE_LIMIT)
    print("Hybrid weights: 25% content / 75% collaborative")

    # Content matrices depend only on movie metadata and are identical across splits.
    print("\nBuilding original content model...")
    _, original_tfidf_matrix = recommender.build_model(movies)

    print("Building V3 content model (50% title / 50% genre)...")
    _, title_matrix, _, genre_matrix = (
        content_recommender_v3.build_separated_feature_model(movies)
    )

    movie_title_lookup = (
        movies[["movieId", "title"]]
        .drop_duplicates(subset=["title"])
    )
    movies_by_id = (
        movies.drop_duplicates(subset=["movieId"])
        .set_index("movieId")
    )

    all_split_summaries = []
    all_user_results = []
    all_candidate_results = []

    for random_state in RANDOM_STATES:
        split_summary, user_results, candidate_results = evaluate_one_split(
            random_state=random_state,
            movies=movies,
            ratings=ratings,
            original_tfidf_matrix=original_tfidf_matrix,
            title_matrix=title_matrix,
            genre_matrix=genre_matrix,
            movie_title_lookup=movie_title_lookup,
            movies_by_id=movies_by_id,
        )
        all_split_summaries.append(split_summary)
        all_user_results.append(user_results)
        all_candidate_results.append(candidate_results)

    split_df = pd.concat(all_split_summaries, ignore_index=True)
    user_df = pd.concat(all_user_results, ignore_index=True)
    candidate_df = pd.concat(all_candidate_results, ignore_index=True)

    # Average split-level means and standard deviations across the five seeds.
    metric_columns = [
        "Precision@10",
        "Recall@10",
        "NDCG@10",
        "User Coverage (%)",
        "Catalog Coverage (%)",
    ]
    summary_df = (
        split_df.groupby("Model")[metric_columns]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary_df.columns = [
        "Model" if column[0] == "Model" else f"{column[0]} {column[1]}"
        for column in summary_df.columns.to_flat_index()
    ]

    # Paired user-cluster bootstrap: aggregate each user's repeated split
    # observations first, then resample users as independent clusters.
    bootstrap_rows = []
    comparisons = [
        (
            "Original Hybrid",
            "V3 Hybrid",
        ),
        (
            "Collaborative Filtering",
            "Original Hybrid",
        ),
    ]
    metrics = ["Precision@10", "Recall@10", "NDCG@10"]

    for comparison_index, (model_a_short, model_b_short) in enumerate(comparisons):
        model_a = next(name for name in MODEL_NAMES if name.startswith(model_a_short))
        model_b = next(name for name in MODEL_NAMES if name.startswith(model_b_short))

        for metric_index, metric in enumerate(metrics):
            stats = bootstrap_user_cluster_difference(
                user_metrics=user_df,
                model_a=model_a,
                model_b=model_b,
                metric=metric,
                iterations=BOOTSTRAP_ITERATIONS,
                random_state=(
                    BOOTSTRAP_RANDOM_STATE
                    + comparison_index * 100
                    + metric_index
                ),
            )
            bootstrap_rows.append(
                {
                    "Comparison": f"{model_b_short} - {model_a_short}",
                    "Metric": metric,
                    "Bootstrap Iterations": BOOTSTRAP_ITERATIONS,
                    **stats,
                }
            )

    bootstrap_df = pd.DataFrame(bootstrap_rows)

    candidate_summary = (
        candidate_df.groupby("Random State", as_index=False)
        .agg(
            Users=("User ID", "nunique"),
            Mean_Original_Content_Candidates=(
                "Original Content Candidates", "mean"
            ),
            Mean_V3_Content_Candidates=("V3 Content Candidates", "mean"),
            Mean_Collaborative_Candidates=(
                "Collaborative Candidates", "mean"
            ),
            Mean_Original_Collaborative_Only=(
                "Original Collaborative Only", "mean"
            ),
            Mean_V3_Collaborative_Only=(
                "V3 Collaborative Only", "mean"
            ),
        )
    )

    # Save detailed and aggregated outputs.
    split_df.to_csv(SPLIT_OUTPUT, index=False)
    summary_df.to_csv(SUMMARY_OUTPUT, index=False)
    user_df.to_csv(USER_OUTPUT, index=False)
    bootstrap_df.to_csv(BOOTSTRAP_OUTPUT, index=False)
    candidate_summary.to_csv(CANDIDATE_OUTPUT, index=False)

    print("\n" + "=" * 105)
    print("DAY 17 - FIVE-SPLIT RAW HYBRID VALIDATION")
    print("=" * 105)
    print("Random states:", RANDOM_STATES)
    print("Top content candidates:", CONTENT_CANDIDATE_LIMIT)
    print("Hybrid weights: 25% content / 75% collaborative")
    print("V3 title/genre weights: 50% / 50%")
    print("\nMEAN AND STANDARD DEVIATION ACROSS SPLITS:\n")
    print(summary_df.round(5).to_string(index=False))

    print("\nPAIRED USER-CLUSTER BOOTSTRAP (MODEL B - MODEL A):\n")
    print(bootstrap_df.round(5).to_string(index=False))

    print("\nCANDIDATE DIAGNOSTICS BY SPLIT:\n")
    print(candidate_summary.round(3).to_string(index=False))

    print("\nSaved files:")
    for filename in [
        SPLIT_OUTPUT,
        SUMMARY_OUTPUT,
        USER_OUTPUT,
        BOOTSTRAP_OUTPUT,
        CANDIDATE_OUTPUT,
    ]:
        print(" -", filename)

    print(
        "\nInterpretation note: the bootstrap resamples users after averaging "
        "their repeated split observations. Inference remains conditional on "
        "this MovieLens dataset and the five selected random states."
    )


if __name__ == "__main__":
    main()
