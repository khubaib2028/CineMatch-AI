
"""
Day 17 follow-up: compare original and V3 hybrids with real content shortlists.

Uses the same MovieLens split, users, seed selection and collaborative model as
Day 17. Instead of passing almost the entire catalogue as content candidates,
this experiment keeps the top N content candidates and unions them with the
collaborative candidates. It does not modify production modules.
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


# Evaluate several shortlist sizes with the same content weights.
CONTENT_CANDIDATE_LIMITS = [100, 250, 500, 1000]
V3_GENRE_WEIGHT = 0.50

SUMMARY_OUTPUT = "day17_shortlist_comparison.csv"
USER_OUTPUT = "day17_shortlist_user_metrics.csv"
CANDIDATE_OUTPUT = "day17_shortlist_candidate_diagnostics.csv"


def _candidate_counts(content_candidates, collaborative_candidates):
    """Return the composition of a true content/CF candidate union."""
    content_ids = set(content_candidates["movieId"].astype(int))
    collaborative_ids = set(collaborative_candidates["movieId"].astype(int))

    return {
        "Content Candidates": len(content_ids),
        "Collaborative Candidates": len(collaborative_ids),
        "Union Candidates": len(content_ids | collaborative_ids),
        "Content Only": len(content_ids - collaborative_ids),
        "Collaborative Only": len(collaborative_ids - content_ids),
        "Both Signals": len(content_ids & collaborative_ids),
    }


def evaluate_shortlists():
    print("\nLoading MovieLens dataset for shortlist experiment...")

    movies = recommender.load_movies()
    ratings = pd.read_csv("data/ratings.csv")

    print("Movies:", len(movies))
    print("Ratings:", len(ratings))

    train_ratings, test_ratings = split_ratings_per_user(ratings)

    print("Training ratings:", len(train_ratings))
    print("Testing ratings:", len(test_ratings))

    print("\nBuilding original content model...")
    _, original_tfidf_matrix = recommender.build_model(movies)

    print("Building V3 content model (50% title / 50% genre)...")

    (
        _,
        title_matrix,
        _,
        genre_matrix,
    ) = content_recommender_v3.build_separated_feature_model(movies)

    print("Building collaborative model...")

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

    # One collaborative baseline plus original/V3 hybrid rows per limit/weight.
    model_names = ["Collaborative Filtering"]

    for limit in CONTENT_CANDIDATE_LIMITS:

        for weight in CONTENT_WEIGHTS:

            model_names.append(
                f"Original Hybrid | Top {limit} | "
                f"{weight:.0%}/{1-weight:.0%}"
            )

            model_names.append(
                f"V3 Hybrid | Top {limit} | "
                f"{weight:.0%}/{1-weight:.0%}"
            )

    results = create_metric_store(model_names)

    user_rows = []
    candidate_rows = []

    movie_title_lookup = (
        movies[["movieId", "title"]]
        .drop_duplicates(subset=["title"])
    )

    movies_by_id = (
        movies.drop_duplicates(subset=["movieId"])
        .set_index("movieId")
    )

    evaluated_users = 0

    print("\nStarting shortlist comparison...\n")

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

        excluded_ids = rated_movie_ids | {seed_movie_id}

        # Generate full original content ranking.
        original_full = get_original_content_candidates(
            seed_movie_title,
            movies,
            original_tfidf_matrix,
            excluded_ids,
            movie_title_lookup,
        )

        # Generate full V3 content ranking.
        v3_full = get_v3_content_candidates(
            seed_movie_title,
            movies,
            title_matrix,
            genre_matrix,
            excluded_ids,
        )

        # Generate collaborative candidates once and reuse them.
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

        record_metrics(
            "Collaborative Filtering",
            collaborative_ids,
            relevant_ids,
            results,
        )

        # Test each content shortlist size.
        for limit in CONTENT_CANDIDATE_LIMITS:

            original_shortlist = original_full.head(limit).copy()
            v3_shortlist = v3_full.head(limit).copy()

            # Record candidate union composition.
            for content_name, shortlist in [
                ("Original", original_shortlist),
                ("V3", v3_shortlist),
            ]:

                counts = _candidate_counts(
                    shortlist,
                    collaborative,
                )

                candidate_rows.append(
                    {
                        "User ID": int(user_id),
                        "Content Model": content_name,
                        "Content Candidate Limit": limit,
                        **counts,
                    }
                )

            # Compare original and V3 hybrid at identical weights.
            for weight in CONTENT_WEIGHTS:

                original_name = (
                    f"Original Hybrid | Top {limit} | "
                    f"{weight:.0%}/{1-weight:.0%}"
                )

                v3_name = (
                    f"V3 Hybrid | Top {limit} | "
                    f"{weight:.0%}/{1-weight:.0%}"
                )

                original_ranked = rank_hybrid_v3_candidates(
                    content_candidates=original_shortlist,
                    collaborative_candidates=collaborative,
                    movies=movies,
                    selected_movie_ids={seed_movie_id},
                    rated_movie_ids=rated_movie_ids,
                    top_n=TOP_K,
                    content_weight=weight,
                )

                v3_ranked = rank_hybrid_v3_candidates(
                    content_candidates=v3_shortlist,
                    collaborative_candidates=collaborative,
                    movies=movies,
                    selected_movie_ids={seed_movie_id},
                    rated_movie_ids=rated_movie_ids,
                    top_n=TOP_K,
                    content_weight=weight,
                )

                original_ids = (
                    original_ranked["movieId"]
                    .astype(int)
                    .tolist()
                )

                v3_ids = (
                    v3_ranked["movieId"]
                    .astype(int)
                    .tolist()
                )

                record_metrics(
                    original_name,
                    original_ids,
                    relevant_ids,
                    results,
                )

                record_metrics(
                    v3_name,
                    v3_ids,
                    relevant_ids,
                    results,
                )

                user_rows.append(
                    {
                        "User ID": int(user_id),
                        "Seed Movie ID": seed_movie_id,
                        "Content Candidate Limit": limit,
                        "Content Weight": weight,

                        "Original Precision@10": (
                            len(set(original_ids) & relevant_ids) / TOP_K
                        ),

                        "V3 Precision@10": (
                            len(set(v3_ids) & relevant_ids) / TOP_K
                        ),

                        "Original Recall@10": (
                            len(set(original_ids) & relevant_ids)
                            / len(relevant_ids)
                        ),

                        "V3 Recall@10": (
                            len(set(v3_ids) & relevant_ids)
                            / len(relevant_ids)
                        ),

                        "Original NDCG@10": (
                            results[original_name]["ndcg"][-1]
                        ),

                        "V3 NDCG@10": (
                            results[v3_name]["ndcg"][-1]
                        ),

                        "Original Recommended IDs": (
                            ",".join(map(str, original_ids))
                        ),

                        "V3 Recommended IDs": (
                            ",".join(map(str, v3_ids))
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
            "No eligible users were successfully evaluated."
        )

    # ==================================================
    # BUILD MODEL COMPARISON
    # ==================================================

    catalog_size = int(movies["movieId"].nunique())

    summary_rows = []

    for model_name in model_names:

        current = results[model_name]

        summary_rows.append(
            {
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

    user_df = pd.DataFrame(user_rows)
    candidate_df = pd.DataFrame(candidate_rows)

    # Aggregate candidate union diagnostics.
    candidate_summary = (
        candidate_df.groupby(
            ["Content Model", "Content Candidate Limit"],
            as_index=False,
        )
        .agg(
            Users=("User ID", "nunique"),

            Mean_Content_Candidates=(
                "Content Candidates",
                "mean",
            ),

            Mean_Collaborative_Candidates=(
                "Collaborative Candidates",
                "mean",
            ),

            Mean_Union_Candidates=(
                "Union Candidates",
                "mean",
            ),

            Mean_Content_Only=(
                "Content Only",
                "mean",
            ),

            Mean_Collaborative_Only=(
                "Collaborative Only",
                "mean",
            ),

            Mean_Both_Signals=(
                "Both Signals",
                "mean",
            ),
        )
    )

    # ==================================================
    # SAVE OUTPUT FILES
    # ==================================================

    summary_df.to_csv(
        SUMMARY_OUTPUT,
        index=False,
    )

    user_df.to_csv(
        USER_OUTPUT,
        index=False,
    )

    candidate_summary.to_csv(
        CANDIDATE_OUTPUT,
        index=False,
    )

    # ==================================================
    # DISPLAY RESULTS
    # ==================================================

    print("\n" + "=" * 105)

    print(
        "DAY 17 - TRUE CONTENT SHORTLIST + COLLABORATIVE UNION"
    )

    print("=" * 105)

    print(
        "Successfully evaluated users:",
        evaluated_users,
    )

    print(
        "Content candidate limits:",
        CONTENT_CANDIDATE_LIMITS,
    )

    print(
        "Content weights:",
        CONTENT_WEIGHTS,
    )

    print(
        "V3 title/genre setting: 50% / 50%"
    )

    print(
        "\nMODEL COMPARISON (sorted by NDCG@10):\n"
    )

    print(
        summary_df.round(4).to_string(index=False)
    )

    print(
        "\nCANDIDATE UNION DIAGNOSTICS:\n"
    )

    print(
        candidate_summary.round(2).to_string(index=False)
    )

    print("\nSaved files:")

    print(" -", SUMMARY_OUTPUT)
    print(" -", USER_OUTPUT)
    print(" -", CANDIDATE_OUTPUT)

    return (
        summary_df,
        user_df,
        candidate_summary,
    )


if __name__ == "__main__":
    evaluate_shortlists()
