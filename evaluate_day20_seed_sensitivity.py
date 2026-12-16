
"""
Day 20: User-profile seed-count sensitivity analysis.

Compares multi-seed content profiles using 5, 10, 20 and 40
maximum seed movies.

Uses the same MovieLens dataset and random-state-42 split
for all configurations. Existing Day 18/19 files and
production recommenders are not modified.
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

SEED_COUNTS = [5, 10, 20, 40]

FIXED_RANDOM_STATE = 42

BOOTSTRAP_ITERATIONS = 10_000
BOOTSTRAP_RANDOM_STATE = 20261222

METRICS = [
    "Precision@10",
    "Recall@10",
    "NDCG@10",
]

SUMMARY_OUTPUT = "day20_seed_sensitivity_summary.csv"
USER_OUTPUT = "day20_seed_sensitivity_user_metrics.csv"
BOOTSTRAP_OUTPUT = "day20_seed_sensitivity_bootstrap.csv"
SEED_OUTPUT = "day20_seed_sensitivity_seed_diagnostics.csv"


# ==================================================
# STEP 1: VALIDATE INPUTS
# ==================================================

def _validate_bootstrap_inputs(
    baseline,
    candidate,
    iterations,
):
    baseline = np.asarray(baseline, dtype=float).reshape(-1)
    candidate = np.asarray(candidate, dtype=float).reshape(-1)

    if baseline.size == 0 or candidate.size == 0:
        raise ValueError("Bootstrap inputs cannot be empty.")

    if baseline.shape != candidate.shape:
        raise ValueError(
            "Baseline and candidate arrays must have equal lengths."
        )

    if not np.isfinite(baseline).all():
        raise ValueError("Baseline contains non-finite values.")

    if not np.isfinite(candidate).all():
        raise ValueError("Candidate contains non-finite values.")

    if (
        not isinstance(iterations, (int, np.integer))
        or isinstance(iterations, (bool, np.bool_))
        or iterations <= 0
    ):
        raise ValueError(
            "iterations must be a positive integer."
        )

    return baseline, candidate


# ==================================================
# STEP 2: PAIRED USER-LEVEL BOOTSTRAP
# ==================================================

def paired_user_bootstrap(
    baseline,
    candidate,
    iterations=BOOTSTRAP_ITERATIONS,
    random_state=BOOTSTRAP_RANDOM_STATE,
):
    """
    Compare two configurations using paired user observations.

    Difference is candidate minus baseline.
    """

    baseline, candidate = _validate_bootstrap_inputs(
        baseline,
        candidate,
        iterations,
    )

    differences = candidate - baseline

    rng = np.random.default_rng(random_state)

    indices = rng.integers(
        0,
        len(differences),
        size=(iterations, len(differences)),
    )

    bootstrap_means = differences[indices].mean(axis=1)

    lower, upper = np.percentile(
        bootstrap_means,
        [2.5, 97.5],
    )

    return {
        "Users": int(len(differences)),
        "Bootstrap Iterations": int(iterations),
        "Baseline Mean": float(baseline.mean()),
        "Candidate Mean": float(candidate.mean()),
        "Mean Difference (Candidate - Baseline)": float(
            differences.mean()
        ),
        "95% CI Lower": float(lower),
        "95% CI Upper": float(upper),
        "Bootstrap P(Candidate > Baseline)": float(
            np.mean(bootstrap_means > 0.0)
        ),
        "Candidate Users Better": int(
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
# STEP 3: BUILD SUMMARY TABLE
# ==================================================

def build_sensitivity_summary(rows):
    """Validate and sort the seed-count summary."""

    required_columns = {
        "Seed Count",
        "Model",
        "Evaluated Users",
        "Precision@10",
        "Recall@10",
        "NDCG@10",
        "User Coverage (%)",
        "Catalog Coverage (%)",
    }

    if not isinstance(rows, pd.DataFrame):
        raise ValueError("rows must be a pandas DataFrame.")

    missing = required_columns - set(rows.columns)

    if missing:
        raise ValueError(
            f"Missing summary columns: {sorted(missing)}"
        )

    if rows.empty:
        raise ValueError("Summary cannot be empty.")

    result = rows.copy()

    result["Seed Count"] = pd.to_numeric(
        result["Seed Count"],
        errors="raise",
    )

    if (result["Seed Count"] <= 0).any():
        raise ValueError("Seed counts must be positive.")

    return (
        result.sort_values(
            ["Seed Count", "Model"],
            kind="mergesort",
        )
        .reset_index(drop=True)
    )


# ==================================================
# STEP 4: RUN ONE SEED CONFIGURATION
# ==================================================

def run_seed_configuration(seed_count):
    """
    Reuse the Day 18 evaluator with a different maximum
    profile seed count.

    Temporary output locations ensure that Day 18 CSV
    files are not overwritten.
    """

    if (
        not isinstance(seed_count, (int, np.integer))
        or isinstance(seed_count, (bool, np.bool_))
        or seed_count <= 0
    ):
        raise ValueError("seed_count must be a positive integer.")

    original_settings = {
        "RANDOM_STATE": day18.RANDOM_STATE,
        "MAX_PROFILE_SEEDS": day18.MAX_PROFILE_SEEDS,
        "BOOTSTRAP_ITERATIONS": day18.BOOTSTRAP_ITERATIONS,
        "SUMMARY_OUTPUT": day18.SUMMARY_OUTPUT,
        "USER_OUTPUT": day18.USER_OUTPUT,
        "BOOTSTRAP_OUTPUT": day18.BOOTSTRAP_OUTPUT,
        "SEED_OUTPUT": day18.SEED_OUTPUT,
    }

    try:
        day18.RANDOM_STATE = FIXED_RANDOM_STATE
        day18.MAX_PROFILE_SEEDS = int(seed_count)

        # Day 20 calculates its own bootstrap comparisons.
        # Reduce the unused internal Day 18 bootstrap workload.
        day18.BOOTSTRAP_ITERATIONS = 100

        with tempfile.TemporaryDirectory(
            prefix="cinematch_day20_"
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

            with contextlib.redirect_stdout(io.StringIO()):
                (
                    summary_df,
                    user_df,
                    _,
                    seed_df,
                ) = day18.evaluate_day18()

        return (
            summary_df.copy(),
            user_df.copy(),
            seed_df.copy(),
        )

    finally:
        # Restore all original Day 18 settings.
        for name, value in original_settings.items():
            setattr(day18, name, value)


# ==================================================
# STEP 5: EXTRACT MODEL SUMMARY
# ==================================================

def get_model_summary_row(
    summary_df,
    model_name,
    seed_count,
):
    matching = summary_df[
        summary_df["Model"] == model_name
    ]

    if len(matching) != 1:
        raise ValueError(
            f"Expected exactly one row for model: {model_name}"
        )

    row = matching.iloc[0].to_dict()

    row["Seed Count"] = int(seed_count)

    return row


# ==================================================
# STEP 6: BUILD USER-LEVEL METRICS
# ==================================================

def build_user_metric_rows(
    user_df,
    seed_count,
):
    """Keep paired single-seed and profile metrics per user."""

    required_columns = [
        "User ID",
        "Single-Seed Content Precision@10",
        "Single-Seed Content Recall@10",
        "Single-Seed Content NDCG@10",
        "Multi-Seed Profile Content Precision@10",
        "Multi-Seed Profile Content Recall@10",
        "Multi-Seed Profile Content NDCG@10",
    ]

    missing = set(required_columns) - set(user_df.columns)

    if missing:
        raise ValueError(
            f"Missing user metric columns: {sorted(missing)}"
        )

    result = user_df[required_columns].copy()

    if result["User ID"].duplicated().any():
        raise ValueError("Duplicate user IDs found.")

    result = result.rename(
        columns={
            "Single-Seed Content Precision@10":
                "Baseline Precision@10",

            "Single-Seed Content Recall@10":
                "Baseline Recall@10",

            "Single-Seed Content NDCG@10":
                "Baseline NDCG@10",

            "Multi-Seed Profile Content Precision@10":
                "Profile Precision@10",

            "Multi-Seed Profile Content Recall@10":
                "Profile Recall@10",

            "Multi-Seed Profile Content NDCG@10":
                "Profile NDCG@10",
        }
    )

    result.insert(
        0,
        "Seed Count",
        int(seed_count),
    )

    return result.sort_values(
        "User ID"
    ).reset_index(drop=True)


# ==================================================
# STEP 7: BUILD BOOTSTRAP COMPARISONS
# ==================================================

def build_bootstrap_summary(user_metrics):
    """
    Compare every profile size against:
    1. Single-seed content baseline.
    2. Existing 20-seed profile baseline.

    All comparisons use matched user IDs.
    """

    required_columns = {
        "Seed Count",
        "User ID",
        "Baseline Precision@10",
        "Baseline Recall@10",
        "Baseline NDCG@10",
        "Profile Precision@10",
        "Profile Recall@10",
        "Profile NDCG@10",
    }

    missing = required_columns - set(user_metrics.columns)

    if missing:
        raise ValueError(
            f"Missing bootstrap columns: {sorted(missing)}"
        )

    rows = []
    random_state = BOOTSTRAP_RANDOM_STATE

    def add_comparison(
        comparison,
        metric,
        baseline_values,
        candidate_values,
    ):
        nonlocal random_state

        stats = paired_user_bootstrap(
            baseline_values,
            candidate_values,
            iterations=BOOTSTRAP_ITERATIONS,
            random_state=random_state,
        )

        rows.append({
            "Comparison": comparison,
            "Metric": metric,
            **stats,
        })

        random_state += 1

    # ----------------------------------------------
    # A. Each profile size vs single-seed content
    # ----------------------------------------------

    for seed_count in SEED_COUNTS:

        current = user_metrics[
            user_metrics["Seed Count"] == seed_count
        ].sort_values("User ID")

        if current.empty:
            raise ValueError(
                f"No user metrics for seed count {seed_count}."
            )

        for metric in METRICS:

            add_comparison(
                comparison=(
                    f"Profile ({seed_count} seeds) - "
                    "Single-Seed Content"
                ),
                metric=metric,
                baseline_values=current[
                    f"Baseline {metric}"
                ].to_numpy(),
                candidate_values=current[
                    f"Profile {metric}"
                ].to_numpy(),
            )

    # ----------------------------------------------
    # B. 5, 10 and 40 seeds vs existing 20 seeds
    # ----------------------------------------------

    baseline_20 = user_metrics[
        user_metrics["Seed Count"] == 20
    ].sort_values("User ID")

    if baseline_20.empty:
        raise ValueError("20-seed baseline is missing.")

    for seed_count in [5, 10, 40]:

        candidate_df = user_metrics[
            user_metrics["Seed Count"] == seed_count
        ].sort_values("User ID")

        paired = baseline_20[
            ["User ID"] + [
                f"Profile {metric}" for metric in METRICS
            ]
        ].merge(
            candidate_df[
                ["User ID"] + [
                    f"Profile {metric}" for metric in METRICS
                ]
            ],
            on="User ID",
            how="inner",
            suffixes=("_20_seed", "_candidate"),
            validate="one_to_one",
        )

        if len(paired) != len(baseline_20):
            raise ValueError(
                "User mismatch between seed configurations."
            )

        for metric in METRICS:

            add_comparison(
                comparison=(
                    f"Profile ({seed_count} seeds) - "
                    "Profile (20 seeds)"
                ),
                metric=metric,
                baseline_values=paired[
                    f"Profile {metric}_20_seed"
                ].to_numpy(),
                candidate_values=paired[
                    f"Profile {metric}_candidate"
                ].to_numpy(),
            )

    return pd.DataFrame(rows)


# ==================================================
# STEP 8: MAIN DAY 20 EXPERIMENT
# ==================================================

def evaluate_day20():

    print("\n" + "=" * 85)
    print("CINEMATCH AI - DAY 20")
    print("USER PROFILE SEED-COUNT SENSITIVITY ANALYSIS")
    print("=" * 85)

    print("\nSeed configurations:", SEED_COUNTS)
    print("Fixed random state:", FIXED_RANDOM_STATE)
    print("Bootstrap iterations:", BOOTSTRAP_ITERATIONS)

    summary_rows = []
    user_frames = []
    seed_frames = []

    baseline_reference = None
    reference_user_ids = None

    # ----------------------------------------------
    # RUN ALL FOUR CONFIGURATIONS
    # ----------------------------------------------

    for index, seed_count in enumerate(
        SEED_COUNTS,
        start=1,
    ):

        print(
            f"\nRunning configuration {index}/{len(SEED_COUNTS)}:"
            f" maximum seeds = {seed_count}"
        )

        summary_df, user_df, seed_df = run_seed_configuration(
            seed_count
        )

        # Capture the single-seed baseline once.
        single_seed_row = get_model_summary_row(
            summary_df,
            "Single-Seed Content",
            1,
        )

        if baseline_reference is None:
            baseline_reference = single_seed_row

        else:
            # All configurations must use the same split.
            for metric in [
                "Precision@10",
                "Recall@10",
                "NDCG@10",
                "Catalog Coverage (%)",
            ]:
                if not np.isclose(
                    baseline_reference[metric],
                    single_seed_row[metric],
                    atol=1e-12,
                ):
                    raise RuntimeError(
                        "Single-seed baseline changed between "
                        "configurations. Check split consistency."
                    )

        profile_row = get_model_summary_row(
            summary_df,
            "Multi-Seed Profile Content",
            seed_count,
        )

        summary_rows.append(profile_row)

        current_users = build_user_metric_rows(
            user_df,
            seed_count,
        )

        current_user_ids = set(
            current_users["User ID"].tolist()
        )

        if reference_user_ids is None:
            reference_user_ids = current_user_ids

        elif current_user_ids != reference_user_ids:
            raise RuntimeError(
                "Evaluated user sets differ between configurations."
            )

        user_frames.append(current_users)

        current_seeds = seed_df.copy()

        # The Day 18 seed diagnostics already contain this column.
        # Assigning overwrites its value for this experiment and avoids
        # pandas' duplicate-column insertion error.
        current_seeds["Max Profile Seeds Setting"] = int(seed_count)

        seed_frames.append(current_seeds)

        print(
            f"Completed configuration with {seed_count} seeds. "
            f"Evaluated users: {len(current_users)}"
        )

    # ----------------------------------------------
    # COMBINE RESULTS
    # ----------------------------------------------

    summary_rows.insert(
        0,
        baseline_reference,
    )

    summary_df = build_sensitivity_summary(
        pd.DataFrame(summary_rows)
    )

    user_metrics_df = pd.concat(
        user_frames,
        ignore_index=True,
    )

    seed_diagnostics_df = pd.concat(
        seed_frames,
        ignore_index=True,
    )

    # ----------------------------------------------
    # BOOTSTRAP ANALYSIS
    # ----------------------------------------------

    print("\nRunning paired user-level bootstrap...")

    bootstrap_df = build_bootstrap_summary(
        user_metrics_df
    )

    # ----------------------------------------------
    # SAVE CSV OUTPUTS
    # ----------------------------------------------

    summary_df.to_csv(
        SUMMARY_OUTPUT,
        index=False,
    )

    user_metrics_df.to_csv(
        USER_OUTPUT,
        index=False,
    )

    bootstrap_df.to_csv(
        BOOTSTRAP_OUTPUT,
        index=False,
    )

    seed_diagnostics_df.to_csv(
        SEED_OUTPUT,
        index=False,
    )

    # ----------------------------------------------
    # DISPLAY RESULTS
    # ----------------------------------------------

    print("\n" + "=" * 100)
    print("DAY 20 - SEED SENSITIVITY SUMMARY")
    print("=" * 100)

    display_columns = [
        "Seed Count",
        "Model",
        "Evaluated Users",
        "Precision@10",
        "Recall@10",
        "NDCG@10",
        "Catalog Coverage (%)",
    ]

    print(
        summary_df[display_columns]
        .round(5)
        .to_string(index=False)
    )

    print("\n" + "=" * 100)
    print("DAY 20 - PAIRED BOOTSTRAP RESULTS")
    print("=" * 100)

    bootstrap_display = [
        "Comparison",
        "Metric",
        "Users",
        "Mean Difference (Candidate - Baseline)",
        "95% CI Lower",
        "95% CI Upper",
    ]

    print(
        bootstrap_df[bootstrap_display]
        .round(5)
        .to_string(index=False)
    )

    print("\n" + "=" * 100)
    print("DAY 20 - INTERPRETATION")
    print("=" * 100)

    print(
        "\nCompare NDCG@10 and catalogue coverage together."
    )

    print(
        "A higher relevance score does not necessarily mean "
        "better catalogue coverage."
    )

    print(
        "Bootstrap confidence intervals describe paired "
        "differences between users in this fixed split."
    )

    print(
        "This is one MovieLens holdout split, not independent "
        "validation across multiple datasets."
    )

    print(
        "Do not integrate an experimental seed configuration "
        "into production based on this experiment alone."
    )

    print("\nSaved Day 20 files:")

    for filename in [
        SUMMARY_OUTPUT,
        USER_OUTPUT,
        BOOTSTRAP_OUTPUT,
        SEED_OUTPUT,
    ]:
        print(" -", filename)

    return (
        summary_df,
        user_metrics_df,
        bootstrap_df,
        seed_diagnostics_df,
    )


if __name__ == "__main__":
    evaluate_day20()
