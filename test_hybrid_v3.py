
import unittest

import pandas as pd

from hybrid_recommender_v3 import (
    RESULT_COLUMNS,
    empty_hybrid_v3_results,
    rank_hybrid_v3_candidates,
)


class TestHybridRecommenderV3(unittest.TestCase):

    def setUp(self):
        self.movies = pd.DataFrame(
            {
                "movieId": [1, 2, 3, 4, 5],
                "title": [
                    "Seed Movie (2000)",
                    "Content Movie (2001)",
                    "Collaborative Movie (2002)",
                    "Both Signals Movie (2003)",
                    "Rated Movie (2004)",
                ],
            }
        )

    def test_empty_result_has_expected_columns(self):
        result = empty_hybrid_v3_results()
        self.assertTrue(result.empty)
        self.assertEqual(list(result.columns), RESULT_COLUMNS)

    def test_union_contains_content_only_and_collaborative_only(self):
        content = pd.DataFrame(
            {
                "movieId": [2],
                "content_similarity": [0.8],
            }
        )
        collaborative = pd.DataFrame(
            {
                "movieId": [3],
                "predicted_rating": [4.1],
                "similar_users_rated": [6],
            }
        )

        result = rank_hybrid_v3_candidates(
            content,
            collaborative,
            self.movies,
            selected_movie_ids={1},
            rated_movie_ids=set(),
            top_n=10,
            content_weight=0.25,
        )

        self.assertEqual(set(result["movieId"]), {2, 3})
        self.assertAlmostEqual(
            result.loc[result["movieId"] == 2, "hybrid_score"].iloc[0],
            0.8,
        )
        self.assertAlmostEqual(
            result.loc[result["movieId"] == 3, "hybrid_score"].iloc[0],
            (4.1 - 0.5) / 4.5,
        )

    def test_both_signals_use_weighted_average(self):
        content = pd.DataFrame(
            {
                "movieId": [4],
                "title_similarity": [0.2],
                "genre_similarity": [0.6],
                "content_similarity": [0.2],
            }
        )
        collaborative = pd.DataFrame(
            {
                "movieId": [4],
                "predicted_rating": [4.1],
                "similar_users_rated": [8],
            }
        )

        result = rank_hybrid_v3_candidates(
            content,
            collaborative,
            self.movies,
            selected_movie_ids={1},
            rated_movie_ids=set(),
            content_weight=0.25,
        )

        expected = 0.25 * 0.2 + 0.75 * 0.8
        self.assertEqual(len(result), 1)
        self.assertAlmostEqual(result.iloc[0]["hybrid_score"], expected)
        self.assertAlmostEqual(result.iloc[0]["title_similarity"], 0.2)
        self.assertAlmostEqual(result.iloc[0]["genre_similarity"], 0.6)

    def test_selected_and_already_rated_movies_are_excluded(self):
        content = pd.DataFrame(
            {
                "movieId": [1, 2, 5],
                "content_similarity": [1.0, 0.8, 0.9],
            }
        )
        collaborative = pd.DataFrame(
            columns=[
                "movieId",
                "predicted_rating",
                "similar_users_rated",
            ]
        )

        result = rank_hybrid_v3_candidates(
            content,
            collaborative,
            self.movies,
            selected_movie_ids={1},
            rated_movie_ids={5},
            content_weight=1.0,
        )

        self.assertEqual(result["movieId"].tolist(), [2])

    def test_zero_content_weight_uses_only_collaborative_candidates(self):
        content = pd.DataFrame(
            {
                "movieId": [2],
                "content_similarity": [0.99],
            }
        )
        collaborative = pd.DataFrame(
            {
                "movieId": [3],
                "predicted_rating": [4.5],
                "similar_users_rated": [5],
            }
        )

        result = rank_hybrid_v3_candidates(
            content,
            collaborative,
            self.movies,
            selected_movie_ids={1},
            rated_movie_ids=set(),
            content_weight=0.0,
        )

        self.assertEqual(result["movieId"].tolist(), [3])

    def test_full_content_weight_uses_only_content_candidates(self):
        content = pd.DataFrame(
            {
                "movieId": [2],
                "content_similarity": [0.7],
            }
        )
        collaborative = pd.DataFrame(
            {
                "movieId": [3],
                "predicted_rating": [5.0],
                "similar_users_rated": [10],
            }
        )

        result = rank_hybrid_v3_candidates(
            content,
            collaborative,
            self.movies,
            selected_movie_ids={1},
            rated_movie_ids=set(),
            content_weight=1.0,
        )

        self.assertEqual(result["movieId"].tolist(), [2])

    def test_recommendations_are_sorted_by_hybrid_score(self):
        content = pd.DataFrame(
            {
                "movieId": [2, 3],
                "content_similarity": [0.2, 0.9],
            }
        )
        collaborative = pd.DataFrame(
            columns=[
                "movieId",
                "predicted_rating",
                "similar_users_rated",
            ]
        )

        result = rank_hybrid_v3_candidates(
            content,
            collaborative,
            self.movies,
            selected_movie_ids={1},
            rated_movie_ids=set(),
            content_weight=1.0,
        )

        self.assertEqual(result["movieId"].tolist(), [3, 2])

    def test_top_n_is_respected(self):
        content = pd.DataFrame(
            {
                "movieId": [2, 3],
                "content_similarity": [0.7, 0.9],
            }
        )
        collaborative = pd.DataFrame(
            columns=[
                "movieId",
                "predicted_rating",
                "similar_users_rated",
            ]
        )

        result = rank_hybrid_v3_candidates(
            content,
            collaborative,
            self.movies,
            selected_movie_ids={1},
            rated_movie_ids=set(),
            top_n=1,
            content_weight=1.0,
        )

        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["movieId"], 3)

    def test_invalid_content_weight_is_rejected(self):
        content = pd.DataFrame(
            columns=["movieId", "content_similarity"]
        )
        collaborative = pd.DataFrame(
            columns=[
                "movieId",
                "predicted_rating",
                "similar_users_rated",
            ]
        )

        for invalid_weight in [-0.1, 1.1, True, float("nan")]:
            with self.subTest(weight=invalid_weight):
                with self.assertRaises(ValueError):
                    rank_hybrid_v3_candidates(
                        content,
                        collaborative,
                        self.movies,
                        selected_movie_ids=set(),
                        rated_movie_ids=set(),
                        content_weight=invalid_weight,
                    )

    def test_invalid_top_n_is_rejected(self):
        content = pd.DataFrame(
            columns=["movieId", "content_similarity"]
        )
        collaborative = pd.DataFrame(
            columns=[
                "movieId",
                "predicted_rating",
                "similar_users_rated",
            ]
        )

        for invalid_top_n in [0, -1, 1.5, True]:
            with self.subTest(top_n=invalid_top_n):
                with self.assertRaises(ValueError):
                    rank_hybrid_v3_candidates(
                        content,
                        collaborative,
                        self.movies,
                        selected_movie_ids=set(),
                        rated_movie_ids=set(),
                        top_n=invalid_top_n,
                    )

    def test_duplicate_candidate_ids_are_deduplicated(self):
        content = pd.DataFrame(
            {
                "movieId": [2, 2],
                "content_similarity": [0.4, 0.8],
            }
        )
        collaborative = pd.DataFrame(
            columns=[
                "movieId",
                "predicted_rating",
                "similar_users_rated",
            ]
        )

        result = rank_hybrid_v3_candidates(
            content,
            collaborative,
            self.movies,
            selected_movie_ids={1},
            rated_movie_ids=set(),
            content_weight=1.0,
        )

        self.assertEqual(result["movieId"].tolist(), [2])


if __name__ == "__main__":
    unittest.main()
