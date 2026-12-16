
import recommender
import content_recommender_v3 as v3


# Load movies.
movies = recommender.load_movies()

# Build separate feature models.
(
    title_vectorizer,
    title_matrix,
    genre_vectorizer,
    genre_matrix
) = v3.build_separated_feature_model(movies)

print("\nSeparate feature models built successfully!")

print("Total movies:", len(movies))
print("Title vocabulary:", len(title_vectorizer.vocabulary_))
print("Genre vocabulary:", len(genre_vectorizer.vocabulary_))

# Generate recommendations.
results = v3.recommend_movies_v3(
    movie_title="Toy Story (1995)",
    movies=movies,
    title_matrix=title_matrix,
    genre_matrix=genre_matrix,
    top_n=10,
    genre_weight=0.70
)

print("\nTITLE + GENRE RECOMMENDATIONS")
print("=" * 85)

print(
    results.round(4).to_string(index=False)
)
