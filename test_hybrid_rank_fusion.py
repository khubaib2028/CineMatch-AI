
import unittest
import pandas as pd

from hybrid_rank_fusion import (
    RESULT_COLUMNS,
    empty_rank_fusion_results,
    rank_percentile_fusion,
)


class TestHybridRankFusion(unittest.TestCase):

    def setUp(self):
        self.movies = pd.DataFrame({
            "movieId": [1, 2, 3, 4, 5],
            "title": [
                "Seed",
                "Content A",
                "CF A",
                "Both",
                "Rated",
            ],
        })

    def test_empty_result_columns(self):
        result = empty_rank_fusion_results()

        self.assertTrue(result.empty)

        self.assertEqual(
            list(result.columns),
            RESULT_COLUMNS,
        )

    def test_percentile_scores_are_between_zero_and_one(self):
        content = pd.DataFrame({
            "movieId": [2, 4],
            "content_similarity": [0.2, 0.8],
        })

        cf = pd.DataFrame({
            "movieId": [3, 4],
            "predicted_rating": [3.0, 5.0],
            "similar_users_rated": [4, 7],
        })

        result = rank_percentile_fusion(
            content,
            cf,
            self.movies,
            selected_movie_ids={1},
            top_n=10,
        )

        self.assertTrue(
            result["hybrid_rank_score"]
            .between(0, 1)
            .all()
        )

        self.assertTrue(
            result["content_percentile"]
            .dropna()
            .between(0, 1)
            .all()
        )

        self.assertTrue(
            result["collaborative_percentile"]
            .dropna()
            .between(0, 1)
            .all()
        )

    def test_union_keeps_content_only_and_cf_only(self):
        content = pd.DataFrame({
            "movieId": [2],
            "content_similarity": [0.8],
        })

        cf = pd.DataFrame({
            "movieId": [3],
            "predicted_rating": [4.0],
            "similar_users_rated": [5],
        })

        result = rank_percentile_fusion(
            content,
            cf,
            self.movies,
            selected_movie_ids={1},
            top_n=10,
        )

        self.assertEqual(
            set(result["movieId"]),
            {2, 3},
        )

    def test_selected_and_rated_movies_excluded(self):
        content = pd.DataFrame({
            "movieId": [1, 2, 5],
            "content_similarity": [1.0, 0.8, 0.9],
        })

        cf = pd.DataFrame(columns=[
            "movieId",
            "predicted_rating",
            "similar_users_rated",
        ])

        result = rank_percentile_fusion(
            content,
            cf,
            self.movies,
            selected_movie_ids={1},
            rated_movie_ids={5},
            content_weight=1.0,
        )

        self.assertEqual(
            result["movieId"].tolist(),
            [2],
        )

    def test_zero_weight_uses_only_collaborative(self):
        content = pd.DataFrame({
            "movieId": [2],
            "content_similarity": [0.9],
        })

        cf = pd.DataFrame({
            "movieId": [3],
            "predicted_rating": [4.5],
            "similar_users_rated": [6],
        })

        result = rank_percentile_fusion(
            content,
            cf,
            self.movies,
            selected_movie_ids={1},
            content_weight=0,
        )

        self.assertEqual(
            result["movieId"].tolist(),
            [3],
        )

    def test_one_weight_uses_only_content(self):
        content = pd.DataFrame({
            "movieId": [2],
            "content_similarity": [0.9],
        })

        cf = pd.DataFrame({
            "movieId": [3],
            "predicted_rating": [4.5],
            "similar_users_rated": [6],
        })

        result = rank_percentile_fusion(
            content,
            cf,
            self.movies,
            selected_movie_ids={1},
            content_weight=1,
        )

        self.assertEqual(
            result["movieId"].tolist(),
            [2],
        )

    def test_duplicate_candidates_deduplicated(self):
        content = pd.DataFrame({
            "movieId": [2, 2],
            "content_similarity": [0.2, 0.9],
        })

        cf = pd.DataFrame(columns=[
            "movieId",
            "predicted_rating",
            "similar_users_rated",
        ])

        result = rank_percentile_fusion(
            content,
            cf,
            self.movies,
            selected_movie_ids={1},
            content_weight=1,
        )

        self.assertEqual(
            result["movieId"].tolist(),
            [2],
        )

    def test_invalid_weight_rejected(self):
        empty_content = pd.DataFrame(
            columns=["movieId", "content_similarity"]
        )

        empty_cf = pd.DataFrame(columns=[
            "movieId",
            "predicted_rating",
            "similar_users_rated",
        ])

        for weight in [-0.1, 1.1, True, float("nan")]:

            with self.subTest(weight=weight):

                with self.assertRaises(ValueError):

                    rank_percentile_fusion(
                        empty_content,
                        empty_cf,
                        self.movies,
                        content_weight=weight,
                    )

    def test_invalid_top_n_rejected(self):
        empty_content = pd.DataFrame(
            columns=["movieId", "content_similarity"]
        )

        empty_cf = pd.DataFrame(columns=[
            "movieId",
            "predicted_rating",
            "similar_users_rated",
        ])

        for top_n in [0, -1, 1.5, True]:

            with self.subTest(top_n=top_n):

                with self.assertRaises(ValueError):

                    rank_percentile_fusion(
                        empty_content,
                        empty_cf,
                        self.movies,
                        top_n=top_n,
                    )

    def test_tied_scores_receive_equal_percentiles(self):
        content = pd.DataFrame({
            "movieId": [2, 3],
            "content_similarity": [0.5, 0.5],
        })

        cf = pd.DataFrame(columns=[
            "movieId",
            "predicted_rating",
            "similar_users_rated",
        ])

        result = rank_percentile_fusion(
            content,
            cf,
            self.movies,
            selected_movie_ids={1},
            content_weight=1,
        )

        self.assertEqual(
            result["content_percentile"].nunique(),
            1,
        )


if __name__ == "__main__":
    unittest.main()
