
import unittest

import numpy as np
import pandas as pd

import recommender
import collaborative_recommender as cr
import hybrid_recommender as hr


class TestHybridRecommender(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        # Load MovieLens datasets.

        cls.movies = recommender.load_movies()

        cls.ratings = pd.read_csv("data/ratings.csv")

        # Build content-based model.

        cls.tfidf, cls.tfidf_matrix = (
            recommender.build_model(cls.movies)
        )

        # Build collaborative filtering model.

        (
            cls.rating_matrix,
            cls.user_means,
            cls.user_similarity
        ) = cr.build_collaborative_model(cls.ratings)

    def get_recommendations(self, **kwargs):

        # Default hybrid recommendation settings.

        settings = {
            "selected_movie": "Toy Story (1995)",
            "user_id": 1,
            "movies": self.movies,
            "tfidf_matrix": self.tfidf_matrix,
            "rating_matrix": self.rating_matrix,
            "user_means": self.user_means,
            "user_similarity": self.user_similarity,
            "top_n": 10,
            "min_support": 5,
            "neighbor_count": 20,
            "regularization": 1.0,
            "content_weight": 0.5
        }

        settings.update(kwargs)

        return hr.recommend_hybrid(**settings)

    def test_recommendation_count(self):

        result = self.get_recommendations()

        self.assertEqual(len(result), 10)

    def test_recommendation_columns(self):

        result = self.get_recommendations()

        expected_columns = {
            "movieId",
            "title",
            "content_similarity",
            "predicted_rating",
            "collaborative_score",
            "similar_users_rated",
            "hybrid_score"
        }

        self.assertEqual(
            set(result.columns),
            expected_columns
        )

    def test_unique_column_names(self):

        result = self.get_recommendations()

        self.assertTrue(
            result.columns.is_unique
        )

    def test_no_duplicate_movies(self):

        result = self.get_recommendations()

        self.assertEqual(
            result["movieId"].nunique(),
            len(result)
        )

    def test_selected_movie_excluded(self):

        result = self.get_recommendations()

        self.assertNotIn(
            "Toy Story (1995)",
            result["title"].tolist()
        )

    def test_already_rated_movies_excluded(self):

        result = self.get_recommendations()

        previously_rated = set(
            self.rating_matrix.loc[1].dropna().index
        )

        recommended_ids = set(
            result["movieId"]
        )

        self.assertTrue(
            previously_rated.isdisjoint(
                recommended_ids
            )
        )

    def test_content_similarity_range(self):

        result = self.get_recommendations()

        self.assertTrue(
            result["content_similarity"].between(
                0.0, 1.0
            ).all()
        )

    def test_collaborative_score_range(self):

        result = self.get_recommendations()

        # Collaborative scores can be NaN for content-only candidates.
        # Validate only the available collaborative scores.

        available_scores = (
            result["collaborative_score"].dropna()
        )

        self.assertFalse(
            available_scores.empty
        )

        self.assertTrue(
            available_scores.between(
                0.0, 1.0
            ).all()
        )

    def test_hybrid_score_range(self):

        result = self.get_recommendations()

        self.assertTrue(
            result["hybrid_score"].between(
                0.0, 1.0
            ).all()
        )

    def test_hybrid_score_calculation(self):

        result = self.get_recommendations()

        # Determine which recommendation signals are available.
        # Missing content scores are represented by zero.
        # Missing collaborative scores are represented by NaN.

        content_available = (
            result["content_similarity"] > 0
        )

        collaborative_available = (
            result["collaborative_score"].notna()
        )

        both_available = (
            content_available & collaborative_available
        )

        content_only = (
            content_available & ~collaborative_available
        )

        collaborative_only = (
            ~content_available & collaborative_available
        )

        # Every candidate must have at least one available signal.

        self.assertTrue(
            (
                both_available
                | content_only
                | collaborative_only
            ).all()
        )

        expected = pd.Series(
            index=result.index,
            dtype=float
        )

        # Both signals available: 50% content + 50% collaborative.

        expected.loc[both_available] = (
            0.5 * result.loc[
                both_available,
                "content_similarity"
            ]
            + 0.5 * result.loc[
                both_available,
                "collaborative_score"
            ]
        )

        # Only content signal available: use content score.

        expected.loc[content_only] = (
            result.loc[
                content_only,
                "content_similarity"
            ]
        )

        # Only collaborative signal available: use collaborative score.

        expected.loc[collaborative_only] = (
            result.loc[
                collaborative_only,
                "collaborative_score"
            ]
        )

        np.testing.assert_allclose(
            result["hybrid_score"].to_numpy(),
            expected.to_numpy()
        )

    def test_predictions_sorted_descending(self):

        result = self.get_recommendations()

        scores = result["hybrid_score"].tolist()

        self.assertEqual(
            scores,
            sorted(scores, reverse=True)
        )

    def test_minimum_user_support(self):

        result = self.get_recommendations(
            min_support=5
        )

        # Content-only candidates can have zero collaborative support.
        # Collaborative candidates must satisfy minimum support.

        support = result["similar_users_rated"]

        self.assertTrue(
            (
                (support == 0) | (support >= 5)
            ).all()
        )

        # Verify collaborative candidates exist and satisfy
        # the minimum support threshold.

        collaborative_support = support[support > 0]

        self.assertFalse(
            collaborative_support.empty
        )

        self.assertTrue(
            (collaborative_support >= 5).all()
        )

    def test_invalid_content_weight(self):

        with self.assertRaises(ValueError):

            self.get_recommendations(
                content_weight=1.5
            )

    def test_negative_content_weight(self):

        with self.assertRaises(ValueError):

            self.get_recommendations(
                content_weight=-0.5
            )

    def test_boolean_content_weight(self):

        with self.assertRaises(ValueError):

            self.get_recommendations(
                content_weight=True
            )

    def test_invalid_recommendation_count(self):

        with self.assertRaises(ValueError):

            self.get_recommendations(
                top_n=0
            )

    def test_invalid_user_id(self):

        with self.assertRaises(ValueError):

            self.get_recommendations(
                user_id=9999
            )

    def test_content_weight_boundary_zero(self):

        result = self.get_recommendations(
            content_weight=0.0,
            top_n=5
        )

        self.assertEqual(len(result), 5)

        np.testing.assert_allclose(
            result["hybrid_score"].to_numpy(),
            result["collaborative_score"].to_numpy()
        )

    def test_content_weight_boundary_one(self):

        result = self.get_recommendations(
            content_weight=1.0,
            top_n=5
        )

        self.assertEqual(len(result), 5)

        np.testing.assert_allclose(
            result["hybrid_score"].to_numpy(),
            result["content_similarity"].to_numpy()
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
