
import content_recommender_v6 as v6
import recommender


# ==================================================
# LOAD MOVIES
# ==================================================

movies = recommender.load_movies()


# ==================================================
# BUILD V6 MODEL
# ==================================================

(
    char_vectorizer,
    char_matrix,
    genre_vectorizer,
    genre_matrix
) = v6.build_char_ngram_model(movies)


print("\nV6 model built successfully!")

print("Total movies:", len(movies))

print(
    "Character vocabulary:",
    len(char_vectorizer.vocabulary_)
)

print(
    "Genre vocabulary:",
    len(genre_vectorizer.vocabulary_)
)

print(
    "Character matrix shape:",
    char_matrix.shape
)


# ==================================================
# CHECK CHARACTER N-GRAMS
# ==================================================

print("\nCharacter n-gram examples:")

for term in ["toy", "toy ", " story"]:

    print(
        repr(term),
        "->",
        term in char_vectorizer.vocabulary_
    )


# ==================================================
# GENERATE RECOMMENDATIONS
# ==================================================

results = v6.recommend_movies_v6(
    movie_title="Toy Story (1995)",
    movies=movies,
    char_matrix=char_matrix,
    genre_matrix=genre_matrix,
    top_n=10,
    genre_weight=0.50
)


print("\nV6 CHARACTER TF-IDF RECOMMENDATIONS")
print("=" * 95)

print(
    results.round(4).to_string(index=False)
)


# ==================================================
# BASIC VALIDATIONS
# ==================================================

assert len(results) == 10

assert results["movieId"].nunique() == 10

assert "Toy Story (1995)" not in results["title"].tolist()

assert results["similarity_score"].between(
    0.0, 1.0
).all()

assert results["character_similarity"].between(
    0.0, 1.0
).all()

assert results["genre_similarity"].between(
    0.0, 1.0
).all()

print("\nAll basic V6 checks passed!")
