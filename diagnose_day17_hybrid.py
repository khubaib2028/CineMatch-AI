
"""Day 17 diagnostics: understand why the V3 hybrid ranked below the original.

Uses the same MovieLens data, per-user 80:20 split, random state, seed-movie
selection, collaborative candidates, and available-signal ranking used by
evaluate_hybrid_v3.py. This is an offline diagnostic; it does not modify
production recommender files.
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
    TEST_SIZE,
    TOP_K,
    get_collaborative_candidates,
    get_original_content_candidates,
    get_v3_content_candidates,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    split_ratings_per_user,
)
from hybrid_recommender_v3 import rank_hybrid_v3_candidates


V3_GENRE_WEIGHT = 0.50
BOOTSTRAP_ITERATIONS = 10_000
BOOTSTRAP_RANDOM_STATE = 20261217

USER_OUTPUT = "day17_hybrid_paired_user_metrics.csv"
BOOTSTRAP_OUTPUT = "day17_hybrid_bootstrap_summary.csv"
OVERLAP_OUTPUT = "day17_hybrid_overlap_summary.csv"
CONTENT_DIAGNOSTICS_OUTPUT = "day17_content_score_diagnostics.csv"
CANDIDATE_DIAGNOSTICS_OUTPUT = "day17_candidate_signal_diagnostics.csv"
FINAL_SCORE_OUTPUT = "day17_hybrid_final_score_diagnostics.csv"


def distribution_row(model_name, scope, scores):
    """Summarize a numeric score distribution without emitting empty stats."""
    values = np.asarray(scores, dtype=float)
    values = values[np.isfinite(values)]

    if values.size == 0:
        return {
            "Model": model_name,
            "Scope": scope,
            "Count": 0,
            "Mean": np.nan,
            "Std": np.nan,
            "Min": np.nan,
            "P10": np.nan,
            "Median": np.nan,
            "P90": np.nan,
            "Max": np.nan,
        }

    return {
        "Model": model_name,
        "Scope": scope,
        "Count": int(values.size),
        "Mean": float(np.mean(values)),
        "Std": float(np.std(values)),
        "Min": float(np.min(values)),
        "P10": float(np.percentile(values, 10)),
        "Median": float(np.median(values)),
        "P90": float(np.percentile(values, 90)),
        "Max": float(np.max(values)),
    }


def candidate_signal_counts(content_candidates, collaborative_candidates):
    """Count content-only, CF-only, and shared candidates in the union."""
    content_ids = set(content_candidates["movieId"].astype(int))
    collaborative_ids = set(
        collaborative_candidates["movieId"].astype(int)
    )
    union_ids = content_ids | collaborative_ids

    return {
        "Content Candidates": len(content_ids),
        "Collaborative Candidates": len(collaborative_ids),
        "Union Candidates": len(union_ids),
        "Content Only": len(content_ids - collaborative_ids),
        "Collaborative Only": len(collaborative_ids - content_ids),
        "Both Signals": len(content_ids & collaborative_ids),
    }


def bootstrap_paired_difference(original, v3, iterations, random_state):
    """User-level paired bootstrap CI for V3 minus original metric values."""
    original = np.asarray(original, dtype=float)
    v3 = np.asarray(v3, dtype=float)

    if original.shape != v3.shape or original.size == 0:
        raise ValueError("Paired metric arrays must have equal nonzero length.")

    differences = v3 - original
    rng = np.random.default_rng(random_state)
    sampled_indices = rng.integers(
        0,
        differences.size,
        size=(iterations, differences.size),
    )
    bootstrap_means = differences[sampled_indices].mean(axis=1)

    lower, upper = np.percentile(bootstrap_means, [2.5, 97.5])
    epsilon = 1e-12

    return {
        "Original Mean": float(np.mean(original)),
        "V3 Mean": float(np.mean(v3)),
        "V3 - Original Mean Difference": float(np.mean(differences)),
        "95% CI Lower": float(lower),
        "95% CI Upper": float(upper),
        "Bootstrap P(V3 > Original)": float(np.mean(bootstrap_means > 0)),
        "V3 Users Better": int(np.sum(differences > epsilon)),
        "Original Users Better": int(np.sum(differences < -epsilon)),
        "Tied Users": int(np.sum(np.abs(differences) <= epsilon)),
    }


def main():
    print("\nLoading MovieLens dataset for Day 17 diagnostics...")
    movies = recommender.load_movies()
    ratings = pd.read_csv("data/ratings.csv")

    print("Movies:", len(movies))
    print("Ratings:", len(ratings))
    print("\nRecreating the Day 17 per-user 80:20 split...")
    train_ratings, test_ratings = split_ratings_per_user(ratings)
    print("Training ratings:", len(train_ratings))
    print("Testing ratings:", len(test_ratings))

    print("\nBuilding original content model...")
    _, original_tfidf_matrix = recommender.build_model(movies)

    print("Building V3 content model (50% title / 50% genre)...")
    _, title_matrix, _, genre_matrix = (
        content_recommender_v3.build_separated_feature_model(movies)
    )

    print("Building collaborative model...")
    rating_matrix, user_means, user_similarity = (
        collaborative_recommender.build_collaborative_model(train_ratings)
    )

    eligible_users = (
        test_ratings.loc[
            test_ratings["rating"] >= RELEVANT_RATING, "userId"
        ]
        .drop_duplicates()
        .tolist()
    )

    movie_title_lookup = movies[["movieId", "title"]].drop_duplicates(
        subset=["title"]
    )
    movies_by_id = (
        movies.drop_duplicates(subset=["movieId"])
        .set_index("movieId")
    )

    paired_rows = []
    content_score_values = {
        ("Original", "All Candidates"): [],
        ("Original", "Top 10 Content Candidates"): [],
        ("V3", "All Candidates"): [],
        ("V3", "Top 10 Content Candidates"): [],
    }
    candidate_signal_rows = []
    final_score_rows = []
    evaluated_users = 0

    print("\nRunning paired per-user diagnostics...")

    for index, user_id in enumerate(eligible_users, start=1):
        user_train = train_ratings[train_ratings["userId"] == user_id]
        user_test = test_ratings[test_ratings["userId"] == user_id]

        if user_train.empty or user_id not in rating_matrix.index:
            continue

        relevant_ids = set(
            user_test.loc[
                user_test["rating"] >= RELEVANT_RATING, "movieId"
            ].astype(int)
        )
        if not relevant_ids:
            continue

        liked_train = user_train[user_train["rating"] >= RELEVANT_RATING]
        if liked_train.empty:
            highest_rating = user_train["rating"].max()
            seed_pool = user_train[user_train["rating"] == highest_rating]
        else:
            seed_pool = liked_train

        seed_row = seed_pool.sample(
            n=1, random_state=RANDOM_STATE
        ).iloc[0]
        seed_movie_id = int(seed_row["movieId"])

        if seed_movie_id not in movies_by_id.index:
            continue

        seed_movie_title = movies_by_id.loc[seed_movie_id, "title"]
        rated_movie_ids = set(
            rating_matrix.loc[user_id].dropna().index.astype(int)
        )
        excluded_ids = rated_movie_ids | {seed_movie_id}

        original_content = get_original_content_candidates(
            seed_movie_title,
            movies,
            original_tfidf_matrix,
            excluded_ids,
            movie_title_lookup,
        )
        v3_content = get_v3_content_candidates(
            seed_movie_title,
            movies,
            title_matrix,
            genre_matrix,
            excluded_ids,
        )
        collaborative = get_collaborative_candidates(
            user_id,
            movies,
            rating_matrix,
            user_means,
            user_similarity,
            excluded_ids,
        )

        # Store score distributions for all candidates and the content top 10.
        content_score_values[("Original", "All Candidates")].extend(
            original_content["content_similarity"].tolist()
        )
        content_score_values[("Original", "Top 10 Content Candidates")].extend(
            original_content["content_similarity"].head(TOP_K).tolist()
        )
        content_score_values[("V3", "All Candidates")].extend(
            v3_content["content_similarity"].tolist()
        )
        content_score_values[("V3", "Top 10 Content Candidates")].extend(
            v3_content["content_similarity"].head(TOP_K).tolist()
        )

        for model_name, content_candidates in [
            ("Original", original_content),
            ("V3", v3_content),
        ]:
            counts = candidate_signal_counts(
                content_candidates, collaborative
            )
            candidate_signal_rows.append(
                {"User ID": int(user_id), "Content Model": model_name, **counts}
            )

        for weight in CONTENT_WEIGHTS:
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

            original_ids = original_ranked["movieId"].astype(int).tolist()
            v3_ids = v3_ranked["movieId"].astype(int).tolist()
            original_set = set(original_ids)
            v3_set = set(v3_ids)
            intersection = original_set & v3_set
            union = original_set | v3_set

            original_precision = precision_at_k(
                original_ids, relevant_ids, TOP_K
            )
            v3_precision = precision_at_k(v3_ids, relevant_ids, TOP_K)
            original_recall = recall_at_k(
                original_ids, relevant_ids, TOP_K
            )
            v3_recall = recall_at_k(v3_ids, relevant_ids, TOP_K)
            original_ndcg = ndcg_at_k(original_ids, relevant_ids, TOP_K)
            v3_ndcg = ndcg_at_k(v3_ids, relevant_ids, TOP_K)

            paired_rows.append(
                {
                    "User ID": int(user_id),
                    "Seed Movie ID": seed_movie_id,
                    "Seed Movie": seed_movie_title,
                    "Content Weight": weight,
                    "Original Precision@10": original_precision,
                    "V3 Precision@10": v3_precision,
                    "Precision Difference": v3_precision - original_precision,
                    "Original Recall@10": original_recall,
                    "V3 Recall@10": v3_recall,
                    "Recall Difference": v3_recall - original_recall,
                    "Original NDCG@10": original_ndcg,
                    "V3 NDCG@10": v3_ndcg,
                    "NDCG Difference": v3_ndcg - original_ndcg,
                    "Overlap Count@10": len(intersection),
                    "Overlap Rate@10": len(intersection) / TOP_K,
                    "Jaccard Overlap": (
                        len(intersection) / len(union) if union else 1.0
                    ),
                    "Original Top10 Mean Hybrid Score": (
                        float(original_ranked["hybrid_score"].mean())
                        if not original_ranked.empty else np.nan
                    ),
                    "V3 Top10 Mean Hybrid Score": (
                        float(v3_ranked["hybrid_score"].mean())
                        if not v3_ranked.empty else np.nan
                    ),
                }
            )

            final_score_rows.append(
                {
                    "User ID": int(user_id),
                    "Content Weight": weight,
                    "Original Top10 Mean Hybrid Score": (
                        float(original_ranked["hybrid_score"].mean())
                        if not original_ranked.empty else np.nan
                    ),
                    "V3 Top10 Mean Hybrid Score": (
                        float(v3_ranked["hybrid_score"].mean())
                        if not v3_ranked.empty else np.nan
                    ),
                    "Original Top10 Min Hybrid Score": (
                        float(original_ranked["hybrid_score"].min())
                        if not original_ranked.empty else np.nan
                    ),
                    "V3 Top10 Min Hybrid Score": (
                        float(v3_ranked["hybrid_score"].min())
                        if not v3_ranked.empty else np.nan
                    ),
                }
            )

        evaluated_users += 1
        if index % 50 == 0:
            print(f"Processed {index}/{len(eligible_users)} users...")

    if evaluated_users == 0:
        raise RuntimeError("No eligible users were successfully evaluated.")

    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(USER_OUTPUT, index=False)

    # Paired user bootstrap, stratified separately by content weight/metric.
    bootstrap_rows = []
    rng_seed_offset = 0
    metric_pairs = [
        ("Precision@10", "Original Precision@10", "V3 Precision@10"),
        ("Recall@10", "Original Recall@10", "V3 Recall@10"),
        ("NDCG@10", "Original NDCG@10", "V3 NDCG@10"),
    ]

    for weight in CONTENT_WEIGHTS:
        subset = paired_df[paired_df["Content Weight"] == weight].sort_values(
            "User ID"
        )
        for metric_name, original_col, v3_col in metric_pairs:
            summary = bootstrap_paired_difference(
                subset[original_col].to_numpy(),
                subset[v3_col].to_numpy(),
                BOOTSTRAP_ITERATIONS,
                BOOTSTRAP_RANDOM_STATE + rng_seed_offset,
            )
            rng_seed_offset += 1
            bootstrap_rows.append(
                {
                    "Content Weight": weight,
                    "Metric": metric_name,
                    "Users": len(subset),
                    "Bootstrap Iterations": BOOTSTRAP_ITERATIONS,
                    **summary,
                }
            )

    bootstrap_df = pd.DataFrame(bootstrap_rows)
    bootstrap_df.to_csv(BOOTSTRAP_OUTPUT, index=False)

    # Recommendation overlap summaries.
    overlap_df = (
        paired_df.groupby("Content Weight", as_index=False)
        .agg(
            Users=("User ID", "nunique"),
            Mean_Overlap_Count_at_10=("Overlap Count@10", "mean"),
            Mean_Overlap_Rate_at_10=("Overlap Rate@10", "mean"),
            Mean_Jaccard_Overlap=("Jaccard Overlap", "mean"),
        )
    )
    overlap_df.to_csv(OVERLAP_OUTPUT, index=False)

    # Content-score distribution summaries.
    content_diagnostics = pd.DataFrame(
        [
            distribution_row(model, scope, scores)
            for (model, scope), scores in content_score_values.items()
        ]
    )
    content_diagnostics.to_csv(CONTENT_DIAGNOSTICS_OUTPUT, index=False)

    # Candidate union composition, aggregated over users.
    candidate_df = pd.DataFrame(candidate_signal_rows)
    candidate_summary = (
        candidate_df.groupby("Content Model", as_index=False)
        .agg(
            Users=("User ID", "nunique"),
            Mean_Content_Candidates=("Content Candidates", "mean"),
            Mean_Collaborative_Candidates=("Collaborative Candidates", "mean"),
            Mean_Union_Candidates=("Union Candidates", "mean"),
            Mean_Content_Only=("Content Only", "mean"),
            Mean_Collaborative_Only=("Collaborative Only", "mean"),
            Mean_Both_Signals=("Both Signals", "mean"),
        )
    )
    candidate_summary.to_csv(CANDIDATE_DIAGNOSTICS_OUTPUT, index=False)

    final_score_df = pd.DataFrame(final_score_rows)
    final_score_summary = (
        final_score_df.groupby("Content Weight", as_index=False)
        .agg(
            Original_Mean_Top10_Hybrid_Score=(
                "Original Top10 Mean Hybrid Score", "mean"
            ),
            V3_Mean_Top10_Hybrid_Score=(
                "V3 Top10 Mean Hybrid Score", "mean"
            ),
            Original_Mean_Top10_Min_Score=(
                "Original Top10 Min Hybrid Score", "mean"
            ),
            V3_Mean_Top10_Min_Score=(
                "V3 Top10 Min Hybrid Score", "mean"
            ),
        )
    )
    final_score_summary.to_csv(FINAL_SCORE_OUTPUT, index=False)

    print("\n" + "=" * 100)
    print("DAY 17 - PAIRED HYBRID DIAGNOSTICS")
    print("=" * 100)
    print("Successfully evaluated users:", evaluated_users)
    print("Bootstrap iterations:", BOOTSTRAP_ITERATIONS)
    print("Bootstrap unit: paired users from this single fixed split")

    print("\nPAIRED BOOTSTRAP SUMMARY (V3 minus Original):\n")
    print(bootstrap_df.round(5).to_string(index=False))

    print("\nRECOMMENDATION OVERLAP:\n")
    print(overlap_df.round(4).to_string(index=False))

    print("\nCONTENT SCORE DISTRIBUTIONS:\n")
    print(content_diagnostics.round(5).to_string(index=False))

    print("\nCANDIDATE UNION COMPOSITION:\n")
    print(candidate_summary.round(3).to_string(index=False))

    print("\nTOP-10 FINAL HYBRID SCORE DIAGNOSTICS:\n")
    print(final_score_summary.round(5).to_string(index=False))

    print("\nSaved diagnostic files:")
    for filename in [
        USER_OUTPUT,
        BOOTSTRAP_OUTPUT,
        OVERLAP_OUTPUT,
        CONTENT_DIAGNOSTICS_OUTPUT,
        CANDIDATE_DIAGNOSTICS_OUTPUT,
        FINAL_SCORE_OUTPUT,
    ]:
        print(" -", filename)

    print(
        "\nInterpretation note: confidence intervals are conditional on this "
        "MovieLens dataset and this one fixed train/test split. They do not "
        "establish generalization to other datasets or split seeds."
    )


if __name__ == "__main__":
    main()
