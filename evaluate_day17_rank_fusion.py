
"""Day 17: compare raw-score fusion with percentile-rank fusion.

Uses a fixed MovieLens per-user 80:20 split and a Top-100 content shortlist.
Original and V3 content models receive the same users, seed movies, CF
candidates, shortlist cutoff and hybrid weights. This is offline only.
"""

import numpy as np
import pandas as pd

import recommender
import collaborative_recommender
import content_recommender_v3

from evaluate_hybrid_v3 import (
    CONTENT_WEIGHTS,
    MIN_SUPPORT,
    NEIGHBOR_COUNT,
    RANDOM_STATE,
    REGULARIZATION,
    RELEVANT_RATING,
    TOP_K,
    create_metric_store,
    get_collaborative_candidates,
    get_original_content_candidates,
    get_v3_content_candidates,
    record_metrics,
    split_ratings_per_user,
)

from hybrid_recommender_v3 import rank_hybrid_v3_candidates
from hybrid_rank_fusion import rank_percentile_fusion


CONTENT_CANDIDATE_LIMIT = 100
V3_GENRE_WEIGHT = 0.50

BOOTSTRAP_ITERATIONS = 10_000
BOOTSTRAP_RANDOM_STATE = 20261218

SUMMARY_OUTPUT = "day17_rank_fusion_comparison.csv"
USER_OUTPUT = "day17_rank_fusion_paired_users.csv"
BOOTSTRAP_OUTPUT = "day17_rank_fusion_bootstrap.csv"
OVERLAP_OUTPUT = "day17_rank_fusion_overlap.csv"


# ==================================================
# STEP 1: PAIRED BOOTSTRAP
# ==================================================

def bootstrap_difference(a, b, iterations, random_state):
    """Bootstrap the paired mean difference B - A across users."""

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
        differences.size,
        size=(iterations, differences.size),
    )

    means = differences[indices].mean(axis=1)

    lower, upper = np.percentile(
        means,
        [2.5, 97.5],
    )

    return {
        "Users": int(differences.size),
        "Mean Difference (B - A)": float(differences.mean()),
        "95% CI Lower": float(lower),
        "95% CI Upper": float(upper),
        "Bootstrap P(B > A)": float(np.mean(means > 0.0)),
        "A Better": int(np.sum(differences < 0.0)),
        "B Better": int(np.sum(differences > 0.0)),
        "Tied": int(np.sum(differences == 0.0)),
    }


# ==================================================
# STEP 2: PER-USER METRICS
# ==================================================

def _metric_values(ids, relevant_ids):

    hits = len(
        set(ids[:TOP_K]) & relevant_ids
    )

    precision = hits / TOP_K

    recall = (
        hits / len(relevant_ids)
        if relevant_ids
        else 0.0
    )

    dcg = sum(
        1.0 / np.log2(rank + 2)
        for rank, movie_id in enumerate(ids[:TOP_K])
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

    ndcg = (
        dcg / ideal
        if ideal > 0
        else 0.0
    )

    return precision, recall, ndcg


def _model_key(fusion, content_model, weight):

    return (
        f"{fusion} | {content_model} | "
        f"{weight:.0%}/{1-weight:.0%}"
    )


# ==================================================
# STEP 3: MAIN EVALUATION
# ==================================================

def evaluate_rank_fusion():

    print(
        "\nLoading MovieLens data for Day 17 rank-fusion experiment..."
    )

    movies = recommender.load_movies()

    ratings = pd.read_csv(
        "data/ratings.csv"
    )

    train_ratings, test_ratings = (
        split_ratings_per_user(ratings)
    )

    print("Movies:", len(movies))
    print("Ratings:", len(ratings))
    print("Training ratings:", len(train_ratings))
    print("Testing ratings:", len(test_ratings))

    # ----------------------------------------------
    # Build original content model
    # ----------------------------------------------

    print("\nBuilding original content model...")

    _, original_tfidf_matrix = (
        recommender.build_model(movies)
    )

    # ----------------------------------------------
    # Build V3 content model
    # ----------------------------------------------

    print("Building V3 content model...")

    (
        _,
        title_matrix,
        _,
        genre_matrix,
    ) = content_recommender_v3.build_separated_feature_model(
        movies
    )

    # ----------------------------------------------
    # Build collaborative model
    # ----------------------------------------------

    print("Building collaborative model...")

    (
        rating_matrix,
        user_means,
        user_similarity,
    ) = collaborative_recommender.build_collaborative_model(
        train_ratings
    )

    # ----------------------------------------------
    # Eligible users
    # ----------------------------------------------

    eligible_users = (
        test_ratings.loc[
            test_ratings["rating"] >= RELEVANT_RATING,
            "userId",
        ]
        .drop_duplicates()
        .tolist()
    )

    print("Eligible users:", len(eligible_users))

    content_models = [
        "Original",
        "V3",
    ]

    fusion_methods = [
        "Raw",
        "Rank Percentile",
    ]

    model_names = [
        "Collaborative Filtering"
    ]

    for fusion in fusion_methods:

        for content_model in content_models:

            for weight in CONTENT_WEIGHTS:

                model_names.append(
                    _model_key(
                        fusion,
                        content_model,
                        weight,
                    )
                )

    store = create_metric_store(
        model_names
    )

    paired_rows = []

    movie_title_lookup = (
        movies[["movieId", "title"]]
        .drop_duplicates("title")
    )

    movies_by_id = (
        movies.drop_duplicates("movieId")
        .set_index("movieId")
    )

    evaluated_users = 0

    print(
        "\nStarting paired raw-score vs percentile-rank evaluation...\n"
    )

    # ==================================================
    # STEP 4: EVALUATE EVERY USER
    # ==================================================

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

        # ------------------------------------------
        # Select training seed movie
        # ------------------------------------------

        liked_train = user_train[
            user_train["rating"] >= RELEVANT_RATING
        ]

        if liked_train.empty:

            highest = user_train["rating"].max()

            seed_pool = user_train[
                user_train["rating"] == highest
            ]

        else:

            seed_pool = liked_train

        seed_row = seed_pool.sample(
            n=1,
            random_state=RANDOM_STATE,
        ).iloc[0]

        seed_movie_id = int(
            seed_row["movieId"]
        )

        if seed_movie_id not in movies_by_id.index:
            continue

        seed_title = movies_by_id.loc[
            seed_movie_id,
            "title",
        ]

        # ------------------------------------------
        # Exclude training-rated movies and seed
        # ------------------------------------------

        rated_ids = set(
            rating_matrix.loc[user_id]
            .dropna()
            .index.astype(int)
        )

        excluded_ids = (
            rated_ids | {seed_movie_id}
        )

        # ------------------------------------------
        # Generate content candidates
        # ------------------------------------------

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

        # Use the same Top 100 shortlist cutoff.
        original_short = (
            original_full.head(CONTENT_CANDIDATE_LIMIT).copy()
        )

        v3_short = (
            v3_full.head(CONTENT_CANDIDATE_LIMIT).copy()
        )

        # ------------------------------------------
        # Generate shared collaborative candidates
        # ------------------------------------------

        collaborative = get_collaborative_candidates(
            user_id,
            movies,
            rating_matrix,
            user_means,
            user_similarity,
            excluded_ids,
        )

        cf_ids = (
            collaborative["movieId"]
            .head(TOP_K)
            .astype(int)
            .tolist()
        )

        record_metrics(
            "Collaborative Filtering",
            cf_ids,
            relevant_ids,
            store,
        )

        candidate_map = {
            "Original": original_short,
            "V3": v3_short,
        }

        outputs = {}

        # ==================================================
        # STEP 5: RAW AND PERCENTILE FUSION
        # ==================================================

        for content_model, candidates in candidate_map.items():

            for weight in CONTENT_WEIGHTS:

                # Raw-score fusion
                raw = rank_hybrid_v3_candidates(
                    content_candidates=candidates,
                    collaborative_candidates=collaborative,
                    movies=movies,
                    selected_movie_ids={seed_movie_id},
                    rated_movie_ids=rated_ids,
                    top_n=TOP_K,
                    content_weight=weight,
                )

                # Percentile-rank fusion
                rank = rank_percentile_fusion(
                    content_candidates=candidates,
                    collaborative_candidates=collaborative,
                    movies=movies,
                    selected_movie_ids={seed_movie_id},
                    rated_movie_ids=rated_ids,
                    top_n=TOP_K,
                    content_weight=weight,
                )

                raw_ids = (
                    raw["movieId"]
                    .astype(int)
                    .tolist()
                )

                rank_ids = (
                    rank["movieId"]
                    .astype(int)
                    .tolist()
                )

                raw_name = _model_key(
                    "Raw",
                    content_model,
                    weight,
                )

                rank_name = _model_key(
                    "Rank Percentile",
                    content_model,
                    weight,
                )

                record_metrics(
                    raw_name,
                    raw_ids,
                    relevant_ids,
                    store,
                )

                record_metrics(
                    rank_name,
                    rank_ids,
                    relevant_ids,
                    store,
                )

                outputs[
                    ("Raw", content_model, weight)
                ] = raw_ids

                outputs[
                    ("Rank Percentile", content_model, weight)
                ] = rank_ids

        # ==================================================
        # STEP 6: STORE PAIRED USER RESULTS
        # ==================================================

        for weight in CONTENT_WEIGHTS:

            row = {
                "User ID": int(user_id),
                "Seed Movie ID": seed_movie_id,
                "Content Candidate Limit": CONTENT_CANDIDATE_LIMIT,
                "Content Weight": weight,
            }

            for fusion in fusion_methods:

                for content_model in content_models:

                    ids = outputs[
                        (fusion, content_model, weight)
                    ]

                    p, r, n = _metric_values(
                        ids,
                        relevant_ids,
                    )

                    prefix = (
                        f"{fusion} {content_model}"
                    )

                    row[f"{prefix} Precision@10"] = p
                    row[f"{prefix} Recall@10"] = r
                    row[f"{prefix} NDCG@10"] = n

                    row[
                        f"{prefix} Recommended IDs"
                    ] = ",".join(map(str, ids))

            for fusion in fusion_methods:

                original_ids = set(
                    outputs[(fusion, "Original", weight)]
                )

                v3_ids = set(
                    outputs[(fusion, "V3", weight)]
                )

                row[
                    f"{fusion} Top10 Overlap"
                ] = len(original_ids & v3_ids)

            paired_rows.append(row)

        evaluated_users += 1

        if index % 50 == 0:

            print(
                f"Processed {index}/{len(eligible_users)} users..."
            )

    if evaluated_users == 0:

        raise RuntimeError(
            "No eligible users were successfully evaluated."
        )

    # ==================================================
    # STEP 7: AGGREGATE MODEL METRICS
    # ==================================================

    catalog_size = int(
        movies["movieId"].nunique()
    )

    summary_rows = []

    for name in model_names:

        current = store[name]

        summary_rows.append(
            {
                "Model": name,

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

    summary_df = (
        pd.DataFrame(summary_rows)
        .sort_values(
            "NDCG@10",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    paired_df = (
        pd.DataFrame(paired_rows)
        .sort_values(
            ["User ID", "Content Weight"]
        )
        .reset_index(drop=True)
    )

    # ==================================================
    # STEP 8: PAIRED BOOTSTRAP COMPARISONS
    # ==================================================

    bootstrap_rows = []

    rng_offset = 0

    metric_names = [
        "Precision@10",
        "Recall@10",
        "NDCG@10",
    ]

    comparisons = [
        (
            "V3 - Original | Raw",
            "Raw V3",
            "Raw Original",
        ),
        (
            "V3 - Original | Rank Percentile",
            "Rank Percentile V3",
            "Rank Percentile Original",
        ),
        (
            "Rank Percentile - Raw | Original",
            "Rank Percentile Original",
            "Raw Original",
        ),
        (
            "Rank Percentile - Raw | V3",
            "Rank Percentile V3",
            "Raw V3",
        ),
    ]

    for weight in CONTENT_WEIGHTS:

        subset = paired_df[
            paired_df["Content Weight"] == weight
        ].sort_values("User ID")

        for comparison_name, b_prefix, a_prefix in comparisons:

            for metric in metric_names:

                a_col = f"{a_prefix} {metric}"
                b_col = f"{b_prefix} {metric}"

                stats = bootstrap_difference(
                    subset[a_col].to_numpy(),
                    subset[b_col].to_numpy(),
                    BOOTSTRAP_ITERATIONS,
                    BOOTSTRAP_RANDOM_STATE + rng_offset,
                )

                rng_offset += 1

                bootstrap_rows.append(
                    {
                        "Content Weight": weight,
                        "Comparison": comparison_name,
                        "Metric": metric,
                        "Bootstrap Iterations": BOOTSTRAP_ITERATIONS,
                        **stats,
                    }
                )

    bootstrap_df = pd.DataFrame(
        bootstrap_rows
    )

    # ==================================================
    # STEP 9: TOP-10 OVERLAP SUMMARY
    # ==================================================

    overlap_rows = []

    for weight in CONTENT_WEIGHTS:

        subset = paired_df[
            paired_df["Content Weight"] == weight
        ]

        for fusion in fusion_methods:

            overlap_col = f"{fusion} Top10 Overlap"

            overlap_rows.append(
                {
                    "Content Weight": weight,
                    "Fusion Method": fusion,
                    "Users": subset["User ID"].nunique(),

                    "Mean Shared Movies in Top10": float(
                        subset[overlap_col].mean()
                    ),

                    "Mean Overlap Rate": float(
                        subset[overlap_col].mean() / TOP_K
                    ),
                }
            )

    overlap_df = pd.DataFrame(
        overlap_rows
    )

    # ==================================================
    # STEP 10: SAVE OUTPUT FILES
    # ==================================================

    summary_df.to_csv(
        SUMMARY_OUTPUT,
        index=False,
    )

    paired_df.to_csv(
        USER_OUTPUT,
        index=False,
    )

    bootstrap_df.to_csv(
        BOOTSTRAP_OUTPUT,
        index=False,
    )

    overlap_df.to_csv(
        OVERLAP_OUTPUT,
        index=False,
    )

    # ==================================================
    # STEP 11: DISPLAY RESULTS
    # ==================================================

    print("\n" + "=" * 105)

    print(
        "DAY 17 - RAW SCORE FUSION VS PERCENTILE RANK FUSION"
    )

    print("=" * 105)

    print(
        "Successfully evaluated users:",
        evaluated_users,
    )

    print(
        "Content shortlist size:",
        CONTENT_CANDIDATE_LIMIT,
    )

    print(
        "V3 title/genre weight: 50% / 50%"
    )

    print(
        "Bootstrap iterations:",
        BOOTSTRAP_ITERATIONS,
    )

    print(
        "\nMODEL COMPARISON (sorted by NDCG@10):\n"
    )

    print(
        summary_df.round(4).to_string(index=False)
    )

    print(
        "\nPAIRED BOOTSTRAP COMPARISONS (B - A):\n"
    )

    print(
        bootstrap_df.round(5).to_string(index=False)
    )

    print(
        "\nORIGINAL VS V3 TOP-10 OVERLAP:\n"
    )

    print(
        overlap_df.round(4).to_string(index=False)
    )

    print("\nSaved files:")

    for filename in [
        SUMMARY_OUTPUT,
        USER_OUTPUT,
        BOOTSTRAP_OUTPUT,
        OVERLAP_OUTPUT,
    ]:
        print(" -", filename)

    print(
        "\nInterpretation note: bootstrap intervals are conditional on this "
        "MovieLens dataset and the fixed random-state split. They do not "
        "establish generalization to other datasets or split seeds."
    )

    return (
        summary_df,
        paired_df,
        bootstrap_df,
        overlap_df,
    )


if __name__ == "__main__":
    evaluate_rank_fusion()
