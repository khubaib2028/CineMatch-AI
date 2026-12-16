
import numpy as np


# --------------------------------------------------
# GET MOVIE DETAILS
# --------------------------------------------------

def get_movie_details(movie_title, movies):

    """Retrieve basic details for a movie."""

    if not isinstance(movie_title, str) or not movie_title.strip():
        return None

    matching_indices = np.flatnonzero(
        movies["title"].eq(movie_title).to_numpy()
    )

    if len(matching_indices) == 0:
        return None

    movie = movies.iloc[matching_indices[0]]

    genres = str(movie["genres"])

    genre_list = [
        genre.strip()
        for genre in genres.split("|")
        if genre.strip() not in ["Unknown", "(no genres listed)"]
    ]

    return {
        "movie_id": int(movie["movieId"]),
        "title": str(movie["title"]),
        "year": str(movie["year"]),
        "genres": genre_list
    }


# --------------------------------------------------
# EXPLAIN MOVIE RECOMMENDATION
# --------------------------------------------------

def explain_recommendation(
    selected_movie,
    recommended_movie,
    movies,
    tfidf,
    tfidf_matrix,
    top_n=5
):

    """Explain a recommendation using shared genres and TF-IDF terms."""

    if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n <= 0:
        raise ValueError("top_n must be a positive integer.")

    selected_details = get_movie_details(selected_movie, movies)

    recommended_details = get_movie_details(
        recommended_movie,
        movies
    )

    if selected_details is None or recommended_details is None:
        return None

    # Find the movie indices.

    selected_index = int(
        np.flatnonzero(
            movies["title"].eq(selected_movie).to_numpy()
        )[0]
    )

    recommended_index = int(
        np.flatnonzero(
            movies["title"].eq(recommended_movie).to_numpy()
        )[0]
    )

    # Find shared genres.

    shared_genres = sorted(
        set(selected_details["genres"])
        .intersection(recommended_details["genres"])
    )

    # Get TF-IDF vectors.

    selected_vector = tfidf_matrix[selected_index]
    recommended_vector = tfidf_matrix[recommended_index]

    selected_weights = dict(
        zip(selected_vector.indices, selected_vector.data)
    )

    recommended_weights = dict(
        zip(recommended_vector.indices, recommended_vector.data)
    )

    # Find common vocabulary terms.

    shared_indices = (
        set(selected_weights.keys())
        .intersection(recommended_weights.keys())
    )

    # Rank common terms by combined TF-IDF importance.

    ranked_terms = sorted(
        shared_indices,
        key=lambda index: (
            selected_weights[index] * recommended_weights[index]
        ),
        reverse=True
    )

    feature_names = tfidf.get_feature_names_out()

    shared_terms = [
        str(feature_names[index])
        for index in ranked_terms[:top_n]
    ]

    return {
        "selected_movie": selected_details["title"],
        "recommended_movie": recommended_details["title"],
        "shared_genres": shared_genres,
        "matching_terms": shared_terms
    }
