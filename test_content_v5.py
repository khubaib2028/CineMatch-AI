
import recommender
import content_recommender_v5 as v5


# Load MovieLens movies.
movies = recommender.load_movies()

# Build V5 model.
(
    title_vectorizer,
    title_matrix,
    genre_vectorizer,
    genre_matrix
) = v5.build_ngram_model(movies)

print("\nV5 model built successfully!")

print("Total movies:", len(movies))
print("Title vocabulary:", len(title_vectorizer.vocabulary_))
print("Genre vocabulary:", len(genre_vectorizer.vocabulary_))

print("\nLearned title bigrams:")

for term in ["toy story", "story 2", "story 3"]:

    print(
        term,
        "->",
        term in title_vectorizer.vocabulary_
    )

# Generate recommendations.
results = v5.recommend_movies_v5(
    movie_title="Toy Story (1995)",
    movies=movies,
    title_matrix=title_matrix,
    genre_matrix=genre_matrix,
    top_n=10,
    genre_weight=0.50
)

print("\nV5 TITLE BIGRAM RECOMMENDATIONS")
print("=" * 90)

print(
    results.round(4).to_string(index=False)
)

# Basic checks.
assert len(results) == 10
assert results["movieId"].nunique() == 10

assert "Toy Story (1995)" not in results["title"].tolist()

assert results["similarity_score"].between(
    0.0, 1.0
).all()

print("\nAll basic V5 checks passed!")
