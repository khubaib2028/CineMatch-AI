
import recommender
import content_recommender_v2 as v2


# Load movies.
movies = recommender.load_movies()

# Build tag-enhanced model.
(
    metadata_vectorizer,
    metadata_matrix,
    tag_vectorizer,
    tag_matrix,
    has_tags
) = v2.build_tag_enhanced_model(movies)

print("\nTag-enhanced model built successfully!")

print("Total movies:", len(movies))
print("Movies with usable tags:", has_tags.sum())
print("Metadata features:", metadata_matrix.shape[1])
print("Tag vocabulary:", len(tag_vectorizer.vocabulary_))

# Generate recommendations.
results = v2.recommend_movies_v2(
    movie_title="Toy Story (1995)",
    movies=movies,
    metadata_matrix=metadata_matrix,
    tag_matrix=tag_matrix,
    has_tags=has_tags,
    top_n=10,
    tag_weight=0.30
)

print("\nTAG-ENHANCED RECOMMENDATIONS")
print("=" * 70)

print(
    results.round(4).to_string(index=False)
)
