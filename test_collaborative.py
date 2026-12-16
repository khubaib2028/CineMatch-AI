
import unittest
import pandas as pd
import numpy as np

import collaborative_recommender as cr


class TestCollaborativeRecommender(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        # Load MovieLens data once for the test suite.

        cls.ratings = pd.read_csv("data/ratings.csv")
        cls.movies = pd.read_csv("data/movies.csv")

        (
            cls.rating_matrix,
            cls.user_means,
            cls.user_similarity
        ) = cr.build_collaborative_model(cls.ratings)

    def test_rating_matrix_shape(self):

        self.assertEqual(
            self.rating_matrix.shape,
            (610, 9724)
        )

    def test_user_average_exists(self):

        self.assertGreater(
            self.user_means.loc[1],
            0
        )

    # UPDATED TEST: HANDLE ZERO-VECTOR USERS

    def test_similarity_matrix_diagonal(self):

        # Calculate mean-centered rating vectors.

        centered = self.rating_matrix.sub(
            self.user_means,
            axis=0
        ).fillna(0)

        # Calculate the magnitude of each user vector.

        norms = np.linalg.norm(
            centered.to_numpy(),
            axis=1
        )

        # Extract diagonal similarity values.

        diagonal = np.diag(
            self.user_similarity.to_numpy()
        )

        # Identify users with non-zero vectors.

        nonzero_users = norms > 0

        # Identify users with zero vectors.

        zero_users = norms == 0

        # Non-zero vectors should have self-similarity 1.0.

        self.assertTrue(
            np.allclose(
                diagonal[nonzero_users],
                1.0
            )
        )

        # Zero vectors have undefined cosine similarity.
        # Scikit-learn returns 0.0 for these users.

        self.assertTrue(
            np.allclose(
                diagonal[zero_users],
                0.0
            )
        )

    def test_similarity_matrix_symmetry(self):

        self.assertTrue(
            np.allclose(
                self.user_similarity.to_numpy(),
                self.user_similarity.to_numpy().T
            )
        )

    def test_recommendation_count(self):

        result = cr.recommend_for_user(
            1,
            self.rating_matrix,
            self.user_means,
            self.user_similarity,
            self.movies,
            top_n=10
        )

        self.assertEqual(len(result), 10)

    def test_recommendation_columns(self):

        result = cr.recommend_for_user(
            1,
            self.rating_matrix,
            self.user_means,
            self.user_similarity,
            self.movies
        )

        expected_columns = {
            "movieId",
            "title",
            "predicted_rating",
            "similar_users_rated"
        }

        self.assertTrue(
            expected_columns.issubset(result.columns)
        )

    def test_already_rated_movies_excluded(self):

        result = cr.recommend_for_user(
            1,
            self.rating_matrix,
            self.user_means,
            self.user_similarity,
            self.movies
        )

        previously_rated = set(
            self.rating_matrix.loc[1].dropna().index
        )

        recommended_ids = set(result["movieId"])

        self.assertTrue(
            previously_rated.isdisjoint(recommended_ids)
        )

    def test_minimum_user_support(self):

        result = cr.recommend_for_user(
            1,
            self.rating_matrix,
            self.user_means,
            self.user_similarity,
            self.movies,
            min_support=5
        )

        self.assertTrue(
            (result["similar_users_rated"] >= 5).all()
        )

    def test_prediction_rating_range(self):

        result = cr.recommend_for_user(
            1,
            self.rating_matrix,
            self.user_means,
            self.user_similarity,
            self.movies
        )

        self.assertTrue(
            result["predicted_rating"].between(0.5, 5.0).all()
        )

    def test_predictions_sorted_descending(self):

        result = cr.recommend_for_user(
            1,
            self.rating_matrix,
            self.user_means,
            self.user_similarity,
            self.movies
        )

        ratings = result["predicted_rating"].tolist()

        self.assertEqual(
            ratings,
            sorted(ratings, reverse=True)
        )

    def test_invalid_user_id(self):

        with self.assertRaises(ValueError):

            cr.recommend_for_user(
                "invalid",
                self.rating_matrix,
                self.user_means,
                self.user_similarity,
                self.movies
            )

    def test_unknown_user_id(self):

        with self.assertRaises(ValueError):

            cr.recommend_for_user(
                9999,
                self.rating_matrix,
                self.user_means,
                self.user_similarity,
                self.movies
            )

    def test_invalid_recommendation_count(self):

        with self.assertRaises(ValueError):

            cr.recommend_for_user(
                1,
                self.rating_matrix,
                self.user_means,
                self.user_similarity,
                self.movies,
                top_n=0
            )

    def test_invalid_minimum_support(self):

        with self.assertRaises(ValueError):

            cr.recommend_for_user(
                1,
                self.rating_matrix,
                self.user_means,
                self.user_similarity,
                self.movies,
                min_support=0
            )

    def test_invalid_neighbor_count(self):

        with self.assertRaises(ValueError):

            cr.recommend_for_user(
                1,
                self.rating_matrix,
                self.user_means,
                self.user_similarity,
                self.movies,
                neighbor_count=0
            )

    def test_negative_regularization(self):

        with self.assertRaises(ValueError):

            cr.recommend_for_user(
                1,
                self.rating_matrix,
                self.user_means,
                self.user_similarity,
                self.movies,
                regularization=-1
            )

    def test_duplicate_ratings_rejected(self):

        duplicated = pd.concat(
            [self.ratings.head(5), self.ratings.head(1)],
            ignore_index=True
        )

        with self.assertRaises(ValueError):
            cr.build_collaborative_model(duplicated)

    def test_missing_rating_values_rejected(self):

        invalid_data = self.ratings.head(10).copy()

        invalid_data.loc[0, "rating"] = np.nan

        with self.assertRaises(ValueError):
            cr.build_collaborative_model(invalid_data)


if __name__ == "__main__":
    unittest.main(verbosity=2)
