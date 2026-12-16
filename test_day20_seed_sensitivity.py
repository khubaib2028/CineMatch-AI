
import unittest

import numpy as np
import pandas as pd

from evaluate_day20_seed_sensitivity import (
    build_sensitivity_summary,
    paired_user_bootstrap,
)


class TestDay20SeedSensitivity(unittest.TestCase):

    def test_bootstrap_identical_arrays_have_zero_difference(self):

        values = np.array([0.1, 0.2, 0.3, 0.4])

        result = paired_user_bootstrap(
            baseline=values,
            candidate=values,
            iterations=1000,
            random_state=42,
        )

        self.assertAlmostEqual(
            result["Mean Difference (Candidate - Baseline)"],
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

    def test_bootstrap_detects_positive_candidate_difference(self):

        baseline = np.array([
            0.10, 0.15, 0.20, 0.25, 0.30
        ])

        candidate = baseline + 0.10

        result = paired_user_bootstrap(
            baseline=baseline,
            candidate=candidate,
            iterations=1000,
            random_state=42,
        )

        self.assertAlmostEqual(
            result["Mean Difference (Candidate - Baseline)"],
            0.10,
        )

        self.assertGreater(
            result["95% CI Lower"],
            0.0,
        )

    def test_bootstrap_rejects_mismatched_array_lengths(self):

        with self.assertRaises(ValueError):
            paired_user_bootstrap(
                baseline=[0.1, 0.2],
                candidate=[0.1, 0.2, 0.3],
                iterations=100,
            )

    def test_bootstrap_rejects_empty_arrays(self):

        with self.assertRaises(ValueError):
            paired_user_bootstrap(
                baseline=[],
                candidate=[],
            )

    def test_bootstrap_rejects_non_finite_values(self):

        with self.assertRaises(ValueError):
            paired_user_bootstrap(
                baseline=[0.1, np.nan, 0.3],
                candidate=[0.2, 0.3, 0.4],
            )

    def test_bootstrap_rejects_invalid_iterations(self):

        for iterations in [0, -1, 1.5, True]:

            with self.subTest(iterations=iterations):

                with self.assertRaises(ValueError):
                    paired_user_bootstrap(
                        baseline=[0.1, 0.2],
                        candidate=[0.2, 0.3],
                        iterations=iterations,
                    )

    def test_summary_sorts_seed_counts(self):

        data = pd.DataFrame({
            "Seed Count": [20, 5, 40, 10],
            "Model": [
                "Multi-Seed Profile Content",
                "Multi-Seed Profile Content",
                "Multi-Seed Profile Content",
                "Multi-Seed Profile Content",
            ],
            "Evaluated Users": [600, 600, 600, 600],
            "Precision@10": [0.03, 0.02, 0.04, 0.025],
            "Recall@10": [0.04, 0.03, 0.05, 0.035],
            "NDCG@10": [0.03, 0.02, 0.04, 0.025],
            "User Coverage (%)": [100, 100, 100, 100],
            "Catalog Coverage (%)": [8, 10, 6, 9],
        })

        result = build_sensitivity_summary(data)

        self.assertEqual(
            result["Seed Count"].tolist(),
            [5, 10, 20, 40],
        )

    def test_summary_rejects_missing_columns(self):

        data = pd.DataFrame({
            "Seed Count": [5, 10],
            "Model": ["A", "B"],
        })

        with self.assertRaises(ValueError):
            build_sensitivity_summary(data)

    def test_summary_rejects_empty_data(self):

        columns = [
            "Seed Count",
            "Model",
            "Evaluated Users",
            "Precision@10",
            "Recall@10",
            "NDCG@10",
            "User Coverage (%)",
            "Catalog Coverage (%)",
        ]

        with self.assertRaises(ValueError):
            build_sensitivity_summary(
                pd.DataFrame(columns=columns)
            )


if __name__ == "__main__":
    unittest.main()
