
# Import required libraries
import unittest
import recommender


class TestMovieRecommendationSystem(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        # Load movie dataset
        cls.movies = recommender.load_movies()

        # Build TF-IDF model
        cls.tfidf, cls.tfidf_matrix = recommender.build_model(
            cls.movies
        )

    # Test 1: Check total movie records
    def test_movie_dataset_count(self):

        self.assertEqual(len(self.movies), 9742)

    # Test 2: Check missing movie features
    def test_no_missing_movie_features(self):

        self.assertEqual(
            self.movies["movie_features"].isnull().sum(), 0
        )

    # Test 3: Check recommendation count
    def test_recommendation_count(self):

        result = recommender.recommend_movies(
            "Toy Story (1995)",
            self.movies,
            self.tfidf_matrix,
            top_n=5
        )

        self.assertIsNotNone(result)
        self.assertEqual(len(result), 5)

    # Test 4: Check selected movie is not recommended itself
    def test_selected_movie_not_in_recommendations(self):

        result = recommender.recommend_movies(
            "Toy Story (1995)",
            self.movies,
            self.tfidf_matrix
        )

        self.assertNotIn(
            "Toy Story (1995)",
            result["title"].tolist()
        )

    # Test 5: Check similarity scores are descending
    def test_similarity_scores_order(self):

        result = recommender.recommend_movies(
            "Toy Story (1995)",
            self.movies,
            self.tfidf_matrix
        )

        scores = result["similarity_score"].tolist()

        self.assertEqual(
            scores,
            sorted(scores, reverse=True)
        )

    # Test 6: Check invalid movie input
    def test_invalid_movie_input(self):

        result = recommender.recommend_movies(
            "Unknown Movie (2099)",
            self.movies,
            self.tfidf_matrix
        )

        self.assertIsNone(result)

    # Test 7: Check empty movie title
    def test_empty_movie_title(self):

        result = recommender.recommend_movies(
            "",
            self.movies,
            self.tfidf_matrix
        )

        self.assertIsNone(result)

    # Test 8: Check whitespace-only movie title
    def test_whitespace_movie_title(self):

        result = recommender.recommend_movies(
            "   ",
            self.movies,
            self.tfidf_matrix
        )

        self.assertIsNone(result)

    # Test 9: Check zero recommendation count
    def test_zero_recommendation_count(self):

        result = recommender.recommend_movies(
            "Toy Story (1995)",
            self.movies,
            self.tfidf_matrix,
            top_n=0
        )

        self.assertIsNone(result)

    # Test 10: Check negative recommendation count
    def test_negative_recommendation_count(self):

        result = recommender.recommend_movies(
            "Toy Story (1995)",
            self.movies,
            self.tfidf_matrix,
            top_n=-5
        )

        self.assertIsNone(result)

    # Test 11: Check non-integer recommendation count
    def test_invalid_recommendation_count_type(self):

        result = recommender.recommend_movies(
            "Toy Story (1995)",
            self.movies,
            self.tfidf_matrix,
            top_n=2.5
        )

        self.assertIsNone(result)

    # Test 12: Check None movie title
    def test_none_movie_title(self):

        result = recommender.recommend_movies(
            None,
            self.movies,
            self.tfidf_matrix
        )

        self.assertIsNone(result)

    # Test 13: Check Boolean recommendation count
    def test_boolean_recommendation_count(self):

        result = recommender.recommend_movies(
            "Toy Story (1995)",
            self.movies,
            self.tfidf_matrix,
            top_n=True
        )

        self.assertIsNone(result)


# Run all tests
if __name__ == "__main__":
    unittest.main(verbosity=2)
