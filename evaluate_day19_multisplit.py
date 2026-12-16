
"""
Day 19: Multi-split validation of user-profile recommendations.

Reuses the Day 18 experimental evaluator without modifying its source files.
Runs five per-user 80:20 splits and aggregates paired user observations
before bootstrap resampling.

This is an offline experiment. It does not modify production recommenders.
"""

import contextlib
import io
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate_day18_user_profile as day18


# ==================================================
# CONFIGURATION
# ==================================================

RANDOM_STATES = [42, 2026, 7, 21, 100]

BOOTSTRAP_ITERATIONS = 10_000
BOOTSTRAP_RANDOM_STATE = 20261221

METRICS = [
    "Precision@10",
    "Recall@10",
    "NDCG@10",
]

COMPARISONS = [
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

SPLIT_OUTPUT = "day19_multisplit_split_results.csv"
MODEL_OUTPUT = "day19_multisplit_model_summary.csv"
USER_OUTPUT = "day19_multisplit_user_metrics.csv"
BOOTSTRAP_OUTPUT = "day19_multisplit_bootstrap_summary.csv"
SEED_OUTPUT = "day19_seed_diagnostics.csv"


# ==================================================
# STEP 1: RUN ONE DAY 18 EVALUATION SPLIT
# ==================================================

def run_single_split(random_state):
    """
    Run the Day 18 evaluator with a supplied random state.

    Temporary output paths prevent the Day 18 CSV files already tracked
    in the repository from being overwritten.
    """

    original_settings = {
        "RANDOM_STATE": day18.RANDOM_STATE,
        "BOOTSTRAP_ITERATIONS": day18.BOOTSTRAP_ITERATIONS,
        "SUMMARY_OUTPUT": day18.SUMMARY_OUTPUT,
        "USER_OUTPUT": day18.USER_OUTPUT,
        "BOOTSTRAP_OUTPUT": day18.BOOTSTRAP_OUTPUT,
        "SEED_OUTPUT": day18.SEED_OUTPUT,
    }

    try:
        # Parameterize the existing Day 18 evaluator.
        day18.RANDOM_STATE = int(random_state)

        # Day 19 calculates its own paired bootstrap across all splits.
        # Keep the internal Day 18 bootstrap small because it is not used.
        day18.BOOTSTRAP_ITERATIONS = 100

        with tempfile.TemporaryDirectory(
            prefix="cinematch_day19_"
        ) as temporary_directory:

            temp_path = Path(temporary_directory)

            day18.SUMMARY_OUTPUT = str(
                temp_path / "temporary_summary.csv"
            )
            day18.USER_OUTPUT = str(
                temp_path / "temporary_users.csv"
            )
            day18.BOOTSTRAP_OUTPUT = str(
                temp_path / "temporary_bootstrap.csv"
            )
            day18.SEED_OUTPUT = str(
                temp_path / "temporary_seeds.csv"
            )

            # Suppress detailed Day 18 console output.
            with contextlib.redirect_stdout(io.StringIO()):
                (
                    summary_df,
                    user_df,
                    _,
                    seed_df,
                ) = day18.evaluate_day18()

        summary_df = summary_df.copy()
        user_df = user_df.copy()
        seed_df = seed_df.copy()

        summary_df.insert(
            0,
            "Random State",
            int(random_state),
        )

        user_df.insert(
            0,
            "Random State",
            int(random_state),
        )

        seed_df.insert(
            0,
            "Random State",
            int(random_state),
        )

        return summary_df, user_df, seed_df

    finally:
        # Restore the original Day 18 configuration.
        for name, value in original_settings.items():
            setattr(day18, name, value)


# ==================================================
# STEP 2: PAIRED USER-CLUSTER BOOTSTRAP
# ==================================================

def paired_user_bootstrap(
    user_df,
    baseline_name,
    profile_name,
    metric,
    random_state,
):
    """
    Compare profile and baseline models using paired user observations.

    First average each user's repeated split observations. Then resample
    users, keeping the user's observations together. This avoids treating
    repeated split observations from one user as independent users.
    """

    baseline_column = f"{baseline_name} {metric}"
    profile_column = f"{profile_name} {metric}"

    required_columns = {
        "User ID",
        baseline_column,
        profile_column,
    }

    missing = required_columns - set(user_df.columns)

    if missing:
        raise ValueError(
            f"Missing columns for bootstrap: {sorted(missing)}"
        )

    paired = user_df[
        ["User ID", baseline_column, profile_column]
    ].dropna().copy()

    if paired.empty:
        raise ValueError(
            f"No paired observations for {baseline_name} "
            f"and {profile_name}."
        )

    # Aggregate repeated split observations within each user.
    per_user = (
        paired.groupby("User ID", as_index=False)
        .agg(
            Baseline=(baseline_column, "mean"),
            Profile=(profile_column, "mean"),
        )
    )

    differences = (
        per_user["Profile"].to_numpy(dtype=float)
        - per_user["Baseline"].to_numpy(dtype=float)
    )

    if len(differences) == 0:
        raise ValueError("No users available for bootstrap.")

    rng = np.random.default_rng(random_state)

    indices = rng.integers(
        0,
        len(differences),
        size=(
            BOOTSTRAP_ITERATIONS,
            len(differences),
        ),
    )

    bootstrap_means = differences[indices].mean(axis=1)

    lower, upper = np.percentile(
        bootstrap_means,
        [2.5, 97.5],
    )

    return {
        "Comparison": (
            f"{profile_name} - {baseline_name}"
        ),
        "Metric": metric,
        "Bootstrap Iterations": BOOTSTRAP_ITERATIONS,
        "Users": int(len(per_user)),
        "Split Observations": int(len(paired)),
        "Baseline Mean": float(per_user["Baseline"].mean()),
        "Profile Mean": float(per_user["Profile"].mean()),
        "Mean Difference (Profile - Baseline)": float(
            differences.mean()
        ),
        "95% CI Lower": float(lower),
        "95% CI Upper": float(upper),
        "Bootstrap P(Profile > Baseline)": float(
            np.mean(bootstrap_means > 0.0)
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


# ==================================================
# STEP 3: AGGREGATE FIVE-SPLIT MODEL RESULTS
# ==================================================

def build_model_summary(split_results):
    """
    Calculate mean and standard deviation across the five split-level
    model metrics. These are repeated splits of one dataset.
    """

    rows = []

    for model_name, group in split_results.groupby(
        "Model",
        sort=False,
    ):

        row = {
            "Model": model_name,
            "Number of Splits": int(
                group["Random State"].nunique()
            ),
            "Evaluated Users Mean": float(
                group["Evaluated Users"].mean()
            ),
        }

        for metric in [
            "Precision@10",
            "Recall@10",
            "NDCG@10",
            "User Coverage (%)",
            "Catalog Coverage (%)",
        ]:
            row[f"{metric} Mean"] = float(
                group[metric].mean()
            )

            row[f"{metric} Std"] = float(
                group[metric].std(ddof=1)
            )

        rows.append(row)

    return (
        pd.DataFrame(rows)
        .sort_values(
            "NDCG@10 Mean",
            ascending=False,
        )
        .reset_index(drop=True)
    )


# ==================================================
# STEP 4: MAIN DAY 19 EVALUATION
# ==================================================

def evaluate_day19():

    split_summaries = []
    user_results = []
    seed_diagnostics = []

    print("\n" + "=" * 80)
    print("CINEMATCH AI - DAY 19 MULTI-SPLIT VALIDATION")
    print("=" * 80)

    print("\nRandom states:", RANDOM_STATES)
    print("Bootstrap iterations:", BOOTSTRAP_ITERATIONS)
    print("Models: Day 18 single-seed, profile and hybrid baselines")

    # ----------------------------------------------
    # RUN ALL FIVE SPLITS
    # ----------------------------------------------

    for index, random_state in enumerate(
        RANDOM_STATES,
        start=1,
    ):

        print(
            f"\nRunning split {index}/{len(RANDOM_STATES)} "
            f"(random state = {random_state})..."
        )

        summary_df, user_df, seed_df = run_single_split(
            random_state
        )

        split_summaries.append(summary_df)
        user_results.append(user_df)
        seed_diagnostics.append(seed_df)

        evaluated_users = int(
            summary_df["Evaluated Users"].max()
        )

        print(
            f"Completed random state {random_state}: "
            f"{evaluated_users} evaluated users."
        )

    # ----------------------------------------------
    # COMBINE SPLIT OUTPUTS
    # ----------------------------------------------

    split_results_df = pd.concat(
        split_summaries,
        ignore_index=True,
    )

    user_df = pd.concat(
        user_results,
        ignore_index=True,
    )

    seed_df = pd.concat(
        seed_diagnostics,
        ignore_index=True,
    )

    # ----------------------------------------------
    # FIVE-SPLIT MODEL SUMMARY
    # ----------------------------------------------

    model_summary_df = build_model_summary(
        split_results_df
    )

    # ----------------------------------------------
    # PAIRED USER-CLUSTER BOOTSTRAP
    # ----------------------------------------------

    bootstrap_rows = []

    bootstrap_seed = BOOTSTRAP_RANDOM_STATE

    for comparison_name, baseline, profile in COMPARISONS:

        for metric in METRICS:

            print(
                f"\nBootstrap: {comparison_name} | {metric}"
            )

            stats = paired_user_bootstrap(
                user_df=user_df,
                baseline_name=baseline,
                profile_name=profile,
                metric=metric,
                random_state=bootstrap_seed,
            )

            stats["Comparison Label"] = comparison_name
            bootstrap_rows.append(stats)

            bootstrap_seed += 1

    bootstrap_df = pd.DataFrame(
        bootstrap_rows
    )

    # ----------------------------------------------
    # SAVE RESULTS
    # ----------------------------------------------

    split_results_df.to_csv(
        SPLIT_OUTPUT,
        index=False,
    )

    model_summary_df.to_csv(
        MODEL_OUTPUT,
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

    seed_df.to_csv(
        SEED_OUTPUT,
        index=False,
    )

    # ----------------------------------------------
    # DISPLAY RESULTS
    # ----------------------------------------------

    print("\n" + "=" * 100)
    print("DAY 19 - FIVE-SPLIT MODEL SUMMARY")
    print("=" * 100)

    print(
        model_summary_df.round(5).to_string(index=False)
    )

    print("\n" + "=" * 100)
    print("DAY 19 - PAIRED USER-CLUSTER BOOTSTRAP")
    print("=" * 100)

    display_columns = [
        "Comparison",
        "Metric",
        "Users",
        "Mean Difference (Profile - Baseline)",
        "95% CI Lower",
        "95% CI Upper",
        "Profile Users Better",
        "Baseline Users Better",
        "Tied Users",
    ]

    print(
        bootstrap_df[display_columns]
        .round(5)
        .to_string(index=False)
    )

    print("\n" + "=" * 100)
    print("DAY 19 - SEED DIAGNOSTICS")
    print("=" * 100)

    print(
        seed_df.round(3).to_string(index=False)
    )

    # ----------------------------------------------
    # INTERPRETATION
    # ----------------------------------------------

    print("\n" + "=" * 100)
    print("DAY 19 - INTERPRETATION")
    print("=" * 100)

    print(
        "\nCompare the NDCG@10 mean and standard deviation "
        "to assess split-level stability."
    )

    print(
        "For paired bootstrap comparisons, a 95% confidence "
        "interval containing zero does not establish a clear "
        "ranking difference under this analysis."
    )

    print(
        "The five random states are repeated holdout splits "
        "of the same MovieLens dataset, not five independent datasets."
    )

    print(
        "Do not integrate an experimental model into production "
        "based on these results alone."
    )

    # ----------------------------------------------
    # OUTPUT FILES
    # ----------------------------------------------

    print("\nSaved Day 19 output files:")

    for filename in [
        SPLIT_OUTPUT,
        MODEL_OUTPUT,
        USER_OUTPUT,
        BOOTSTRAP_OUTPUT,
        SEED_OUTPUT,
    ]:
        print(" -", filename)

    return (
        split_results_df,
        model_summary_df,
        user_df,
        bootstrap_df,
        seed_df,
    )


if __name__ == "__main__":
    evaluate_day19()
