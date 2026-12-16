
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import recommender


print("Content Recommender V2 imported successfully!")


# ==================================================
# STEP 1: BUILD TAG-ENHANCED MODEL
# ==================================================

def build_tag_enhanced_model(movies):

    BASE_DIR = Path(__file__).resolve().parent
    tags_path = BASE_DIR / "data" / "tags.csv"

    if not tags_path.exists():
        raise FileNotFoundError(
            f"Tags dataset not found: {tags_path}"
        )

    tags = pd.read_csv(tags_path)

    required_columns = {"movieId", "tag"}

    if not required_columns.issubset(tags.columns):
        raise ValueError(
            "tags.csv must contain movieId and tag columns."
        )

    # Clean tag text.
    tags = tags.dropna(subset=["movieId", "tag"]).copy()

    tags["tag"] = (
        tags["tag"]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    # Remove empty tags.
    tags = tags[tags["tag"] != ""]

    # Remove non-descriptive queue-related tag.
    tags = tags[
        tags["tag"] != "in netflix queue"
    ]

    # Remove duplicate movie-tag pairs.
    tags = tags.drop_duplicates(
        subset=["movieId", "tag"]
    )

    # Combine unique tags for each movie.
    movie_tags = (
        tags.groupby("movieId")["tag"]
        .apply(lambda values: " ".join(sorted(set(values))))
    )

    movies_with_tags = movies.copy()

    movies_with_tags["tag_features"] = (
        movies_with_tags["movieId"]
        .map(movie_tags)
        .fillna("")
    )

    # Identify which movies have usable tag features.
    has_tags = (
        movies_with_tags["tag_features"]
        .str.strip()
        .ne("")
        .to_numpy()
    )

    # Build metadata TF-IDF model using the existing baseline.
    metadata_vectorizer, metadata_matrix = (
        recommender.build_model(movies_with_tags)
    )

    # Build separate tag TF-IDF model.
    tag_vectorizer = TfidfVectorizer(
        token_pattern=r"(?u)\b(?:\w{2,}|[0-9])\b"
    )

    tag_matrix = tag_vectorizer.fit_transform(
        movies_with_tags["tag_features"]
    )

    return (
        metadata_vectorizer,
        metadata_matrix,
        tag_vectorizer,
        tag_matrix,
        has_tags
    )


# ==================================================
# STEP 2: GENERATE TAG-ENHANCED RECOMMENDATIONS
# ==================================================

def recommend_movies_v2(
    movie_title,
    movies,
    metadata_matrix,
    tag_matrix,
    has_tags,
    top_n=5,
    tag_weight=0.30
):

    # Validate movie title.
    if (
        not isinstance(movie_title, str)
        or not movie_title.strip()
    ):
        raise ValueError(
            "Please provide a valid movie title."
        )

    # Validate recommendation count.
    if (
        not isinstance(top_n, int)
        or isinstance(top_n, bool)
        or top_n <= 0
    ):
        raise ValueError(
            "top_n must be a positive integer."
        )

    # Validate tag weight.
    if (
        isinstance(tag_weight, bool)
        or not isinstance(
            tag_weight,
            (int, float, np.integer, np.floating)
        )
        or not np.isfinite(tag_weight)
        or not 0.0 <= tag_weight <= 1.0
    ):
        raise ValueError(
            "tag_weight must be between 0 and 1."
        )

    # Find selected movie.
    matching_indices = np.flatnonzero(
        movies["title"].eq(movie_title).to_numpy()
    )

    if len(matching_indices) == 0:
        raise ValueError(
            f"Movie '{movie_title}' not found."
        )

    movie_index = matching_indices[0]

    has_tags = np.asarray(
        has_tags,
        dtype=bool
    )

    if len(has_tags) != len(movies):
        raise ValueError(
            "Tag availability must match the movie dataset."
        )

    if metadata_matrix.shape[0] != len(movies):
        raise ValueError(
            "Metadata matrix does not match movie dataset."
        )

    if tag_matrix.shape[0] != len(movies):
        raise ValueError(
            "Tag matrix does not match movie dataset."
        )

    # Calculate metadata similarity.
    metadata_scores = cosine_similarity(
        metadata_matrix[movie_index],
        metadata_matrix
    ).flatten()

    # Calculate tag similarity.
    if has_tags[movie_index]:

        tag_scores = cosine_similarity(
            tag_matrix[movie_index],
            tag_matrix
        ).flatten()

    else:

        tag_scores = np.zeros(
            len(movies),
            dtype=float
        )

    # Identify candidates where both movies have tags.
    tag_available = (
        has_tags & has_tags[movie_index]
    )

    # Start with metadata scores.
    final_scores = metadata_scores.copy()

    # Combine available signals only.
    valid_tag_indices = np.flatnonzero(tag_available)

    for index in valid_tag_indices:

        final_scores[index] = (
            (1.0 - tag_weight) * metadata_scores[index]
            + tag_weight * tag_scores[index]
        )

    # Exclude selected movie.
    candidate_indices = np.arange(len(movies))

    candidate_indices = candidate_indices[
        candidate_indices != movie_index
    ]

    # Prepare results.
    recommendations = movies.iloc[
        candidate_indices
    ][["movieId", "title"]].copy()

    recommendations["metadata_similarity"] = (
        metadata_scores[candidate_indices]
    )

    recommendations["tag_similarity"] = (
        np.where(
            tag_available[candidate_indices],
            tag_scores[candidate_indices],
            np.nan
        )
    )

    recommendations["used_tags"] = (
        tag_available[candidate_indices]
    )

    recommendations["similarity_score"] = (
        final_scores[candidate_indices]
    )

    # Stable ranking with title-based tie-breaking.
    recommendations = recommendations.sort_values(
        ["similarity_score", "title"],
        ascending=[False, True],
        kind="mergesort"
    )

    return recommendations.head(
        top_n
    ).reset_index(drop=True)
