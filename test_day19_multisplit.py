
import unittest

import numpy as np
import pandas as pd

import evaluate_day19_multisplit as day19


class TestDay19MultiSplit(unittest.TestCase):

    def setUp(self):
        self.original_iterations = day19.BOOTSTRAP_ITERATIONS
        day19.BOOTSTRAP_ITERATIONS = 500

    def tearDown(self):
        day19.BOOTSTRAP_ITERATIONS = self.original_iterations

    def test_paired_bootstrap_aggregates_repeated_user_splits(self):
        user_df = pd.DataFrame({
            "User ID": [1, 1, 2, 2],
            "Random State": [42, 2026, 42, 2026],
            "Baseline NDCG@10": [0.1, 0.3, 0.5, 0.3],
            "Profile NDCG@10": [0.2, 0.4, 0.4, 0.2],
        })

        result = day19.paired_user_bootstrap(
            user_df=user_df,
            baseline_name="Baseline",
            profile_name="Profile",
            metric="NDCG@10",
            random_state=42,
        )

        self.assertEqual(result["Users"], 2)
        self.assertEqual(result["Split Observations"], 4)

        self.assertAlmostEqual(
            result["Baseline Mean"],
            0.3,
        )

        self.assertAlmostEqual(
            result["Profile Mean"],
            0.3,
        )

        self.assertAlmostEqual(
            result["Mean Difference (Profile - Baseline)"],
            0.0,
        )

    def test_paired_bootstrap_confidence_interval_for_zero_difference(self):
        user_df = pd.DataFrame({
            "User ID": [1, 2, 3, 4],
            "Baseline NDCG@10": [0.1, 0.2, 0.3, 0.4],
            "Profile NDCG@10": [0.1, 0.2, 0.3, 0.4],
        })

        result = day19.paired_user_bootstrap(
            user_df=user_df,
            baseline_name="Baseline",
            profile_name="Profile",
            metric="NDCG@10",
            random_state=123,
        )

        self.assertAlmostEqual(
            result["Mean Difference (Profile - Baseline)"],
            0.0,
        )

        self.assertAlmostEqual(
            result["95% CI Lower"],
            0.0,
        )

        self.assertAlmostEqual(
            result["95% CI Upper"],
            0.0,
        )

    def test_paired_bootstrap_rejects_missing_columns(self):
        user_df = pd.DataFrame({
            "User ID": [1],
            "Baseline NDCG@10": [0.2],
        })

        with self.assertRaises(ValueError):
            day19.paired_user_bootstrap(
                user_df=user_df,
                baseline_name="Baseline",
                profile_name="Profile",
                metric="NDCG@10",
                random_state=42,
            )

    def test_model_summary_calculates_mean_and_std(self):
        split_results = pd.DataFrame({
            "Random State": [42, 2026],
            "Model": ["Baseline", "Baseline"],
            "Evaluated Users": [600, 602],
            "Precision@10": [0.1, 0.3],
            "Recall@10": [0.2, 0.4],
            "NDCG@10": [0.2, 0.4],
            "User Coverage (%)": [90.0, 100.0],
            "Catalog Coverage (%)": [2.0, 4.0],
        })

        result = day19.build_model_summary(
            split_results
        )

        self.assertEqual(len(result), 1)

        row = result.iloc[0]

        self.assertEqual(
            row["Number of Splits"],
            2,
        )

        self.assertAlmostEqual(
            row["NDCG@10 Mean"],
            0.3,
        )

        self.assertAlmostEqual(
            row["NDCG@10 Std"],
            np.std([0.2, 0.4], ddof=1),
        )

        self.assertAlmostEqual(
            row["Precision@10 Mean"],
            0.2,
        )


if __name__ == "__main__":
    unittest.main()
