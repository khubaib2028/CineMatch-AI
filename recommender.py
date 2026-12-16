
# Import required libraries

import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


print("All libraries imported successfully!")


# --------------------------------------------------
# LOAD AND PREPROCESS MOVIE DATASET
# --------------------------------------------------

def load_movies():

    # Get the project directory
    BASE_DIR = Path(__file__).resolve().parent

    # Define dataset path
    data_path = BASE_DIR / "data" / "movies.csv"

    # Load movie dataset
    movies = pd.read_csv(data_path)

    # Extract release year
    movies["year"] = movies["title"].str.extract(r"\((\d{4})\)")

    # Handle missing release years
    movies["year"] = movies["year"].fillna("Unknown")

    # Handle missing genres
    movies["genres"] = movies["genres"].replace(
        "(no genres listed)", "Unknown"
    )

    # Replace genre separators with spaces
    movies["movie_features"] = movies["genres"].str.replace(
        "|", " ", regex=False
    )

    # Remove standard release years from movie titles
    clean_titles = movies["title"].str.replace(
        r"\(\d{4}\)", "", regex=True
    ).str.strip()

    # Combine movie titles and genres
    movies["movie_features"] = (
        clean_titles + " " + movies["movie_features"]
    )

    return movies


# --------------------------------------------------
# BUILD TF-IDF RECOMMENDATION MODEL
# --------------------------------------------------

def build_model(movies):

    # Create TF-IDF Vectorizer.
    # Preserve single-digit numbers such as 2 and 3.
    # Ignore standalone single-character letters.
    tfidf = TfidfVectorizer(
        token_pattern=r"(?u)\b(?:\w{2,}|[0-9])\b"
    )

    # Convert movie features into numerical vectors
    tfidf_matrix = tfidf.fit_transform(
        movies["movie_features"]
    )

    return tfidf, tfidf_matrix


# --------------------------------------------------
# GENERATE MOVIE RECOMMENDATIONS
# --------------------------------------------------

def recommend_movies(movie_title, movies, tfidf_matrix, top_n=5):

    # Validate movie title
    if not isinstance(movie_title, str) or not movie_title.strip():
        print("Please provide a valid movie title.")
        return None

    # Validate recommendation count
    if (
        not isinstance(top_n, int)
        or isinstance(top_n, bool)
        or top_n <= 0
    ):
        print("top_n must be a positive integer.")
        return None

    # Find the selected movie
    matching_indices = np.flatnonzero(
        movies["title"].eq(movie_title).to_numpy()
    )

    # Handle movie not found
    if len(matching_indices) == 0:
        print(f"Movie '{movie_title}' not found in the dataset.")
        return None

    # Get the movie index
    movie_index = matching_indices[0]

    # Calculate similarity with all movies
    similarity_scores = cosine_similarity(
        tfidf_matrix[movie_index],
        tfidf_matrix
    ).flatten()

    # Sort similarity scores in descending order
    similarity_indices = np.argsort(similarity_scores)[::-1]

    # Remove the selected movie itself
    similarity_indices = similarity_indices[
        similarity_indices != movie_index
    ]

    # Select top N similar movies
    top_indices = similarity_indices[:top_n]

    # Create recommendation results
    recommendations = movies.iloc[top_indices][["title"]].copy()

    recommendations["similarity_score"] = similarity_scores[top_indices]

    return recommendations.reset_index(drop=True)
