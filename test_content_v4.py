
import numpy as np

import recommender
import content_recommender_v4 as v4


# ==================================================
# LOAD MOVIES
# ==================================================

movies = recommender.load_movies()


# ==================================================
# BUILD JACCARD MODEL
# ==================================================

(
    title_vectorizer,
    title_matrix,
    genre_encoder,
    genre_matrix
) = v4.build_jaccard_model(movies)


print("\nJaccard model built successfully!")

print("Total movies:", len(movies))

print(
    "Title vocabulary:",
    len(title_vectorizer.vocabulary_)
)

print(
    "Genre vocabulary:",
    len(genre_encoder.classes_)
)

print(
    "Genre matrix shape:",
    genre_matrix.shape
)


# ==================================================
# TEST JACCARD SIMILARITY
# ==================================================

toy_story_index = movies.index[
    movies["title"] == "Toy Story (1995)"
][0]

jaccard_scores = v4.calculate_genre_jaccard(
    genre_matrix,
    toy_story_index
)

print("\nToy Story genre similarities:")

print(
    "Toy Story 2 Jaccard:",
    round(
        jaccard_scores[
            movies.index[
                movies["title"] == "Toy Story 2 (1999)"
            ][0]
        ],
        4
    )
)


# ==================================================
# GENERATE RECOMMENDATIONS
# ==================================================

results = v4.recommend_movies_v4(
    movie_title="Toy Story (1995)",
    movies=movies,
    title_matrix=title_matrix,
    genre_matrix=genre_matrix,
    top_n=10,
    genre_weight=0.50
)


print("\nTITLE + GENRE JACCARD RECOMMENDATIONS")
print("=" * 95)

print(
    results.round(4).to_string(index=False)
)


# ==================================================
# BASIC VALIDATIONS
# ==================================================

assert len(results) == 10

assert results["title"].is_unique

assert "Toy Story (1995)" not in results["title"].tolist()

assert results["similarity_score"].between(
    0.0, 1.0
).all()

print("\nAll basic V4 checks passed!")
