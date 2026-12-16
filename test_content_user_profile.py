
import unittest
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from content_user_profile import (
    PROFILE_RESULT_COLUMNS,
    recommend_from_user_profile,
    select_profile_movies,
)


class TestContentUserProfile(unittest.TestCase):

    def setUp(self):
        self.movies = pd.DataFrame({
            "movieId": [10, 20, 30, 40, 50],
            "title": [
                "Alpha",
                "Alpha 2",
                "Comedy",
                "Drama",
                "Adventure",
            ],
        })

        # Five rows, four features.
        # Similar movies share simple token features.
        self.matrix = csr_matrix(np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.9, 0.1, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]))

    def test_selects_multiple_liked_training_movies(self):
        ratings = pd.DataFrame({
            "movieId": [10, 20, 30, 40],
            "rating": [5.0, 4.5, 3.0, 2.0],
        })

        selected = select_profile_movies(
            ratings,
            self.movies,
            max_seed_movies=2,
        )

        self.assertEqual(
            selected["movieId"].tolist(),
            [10, 20],
        )

    def test_caps_profile_seed_count(self):
        ratings = pd.DataFrame({
            "movieId": [10, 20, 30, 40, 50],
            "rating": [5.0, 4.8, 4.6, 4.4, 4.2],
        })

        selected = select_profile_movies(
            ratings,
            self.movies,
            max_seed_movies=3,
        )

        self.assertEqual(len(selected), 3)

    def test_fallback_uses_highest_rated_training_movies(self):
        ratings = pd.DataFrame({
            "movieId": [10, 20, 30],
            "rating": [3.0, 3.5, 3.5],
        })

        selected = select_profile_movies(
            ratings,
            self.movies,
        )

        self.assertEqual(
            selected["movieId"].tolist(),
            [20, 30],
        )

    def test_recommendations_exclude_all_training_rated_movies(self):
        ratings = pd.DataFrame({
            "userId": [1, 1],
            "movieId": [10, 30],
            "rating": [5.0, 4.5],
        })

        result = recommend_from_user_profile(
            ratings,
            self.movies,
            self.matrix,
            top_n=5,
        )

        self.assertFalse(
            set(result["movieId"]) & {10, 30}
        )

    def test_returns_expected_columns_and_seed_count(self):
        ratings = pd.DataFrame({
            "movieId": [10, 30],
            "rating": [5.0, 4.5],
        })

        result = recommend_from_user_profile(
            ratings,
            self.movies,
            self.matrix,
            top_n=2,
        )

        self.assertEqual(
            list(result.columns),
            PROFILE_RESULT_COLUMNS,
        )

        self.assertTrue(
            (result["profile_seed_count"] == 2).all()
        )

    def test_respects_top_n(self):
        ratings = pd.DataFrame({
            "movieId": [10, 30],
            "rating": [5.0, 4.5],
        })

        result = recommend_from_user_profile(
            ratings,
            self.movies,
            self.matrix,
            top_n=1,
        )

        self.assertEqual(len(result), 1)

    def test_scores_are_finite_and_sorted_descending(self):
        ratings = pd.DataFrame({
            "movieId": [10, 30],
            "rating": [5.0, 4.5],
        })

        result = recommend_from_user_profile(
            ratings,
            self.movies,
            self.matrix,
            top_n=3,
        )

        self.assertTrue(
            np.isfinite(result["similarity_score"]).all()
        )

        self.assertTrue(
            result["similarity_score"].is_monotonic_decreasing
        )

    def test_rejects_matrix_row_mismatch(self):
        ratings = pd.DataFrame({
            "movieId": [10],
            "rating": [5.0],
        })

        with self.assertRaises(ValueError):
            recommend_from_user_profile(
                ratings,
                self.movies,
                self.matrix[:4],
                top_n=2,
            )

    def test_rejects_invalid_top_n(self):
        ratings = pd.DataFrame({
            "movieId": [10],
            "rating": [5.0],
        })

        for value in [0, -1, 1.5, True]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    recommend_from_user_profile(
                        ratings,
                        self.movies,
                        self.matrix,
                        top_n=value,
                    )

    def test_rejects_empty_or_invalid_training_profile(self):
        ratings = pd.DataFrame({
            "movieId": [],
            "rating": [],
        })

        with self.assertRaises(ValueError):
            recommend_from_user_profile(
                ratings,
                self.movies,
                self.matrix,
            )


if __name__ == "__main__":
    unittest.main()
