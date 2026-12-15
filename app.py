
# Import required libraries
import streamlit as st
import recommender

# Configure the page
st.set_page_config(
    page_title="CineMatch AI",
    page_icon="🎬",
    layout="wide"
)


# Load and cache the recommendation system
@st.cache_resource
def load_recommendation_system():

    # Load preprocessed movie data
    movies = recommender.load_movies()

    # Build TF-IDF model
    tfidf, tfidf_matrix = recommender.build_model(movies)

    return movies, tfidf, tfidf_matrix


# Load recommendation resources with error handling
try:

    with st.spinner("Loading movie recommendation system..."):
        movies, tfidf, tfidf_matrix = load_recommendation_system()

except FileNotFoundError:

    st.error(
        "Movie dataset not found! "
        "Please download movies.csv into the data folder."
    )
    st.stop()

except Exception:

    st.error(
        "Unable to load the recommendation system. "
        "Please check the dataset and application setup."
    )
    st.stop()


# Display application heading
st.title("🎬 CineMatch AI")

st.subheader("Discover. Match. Watch.")

st.write(
    "Find movies similar to your favorite movies "
    "using Machine Learning."
)


# Display successful model loading
st.success("Movie recommendation system loaded successfully!")

st.info(f"Total movies available: {len(movies):,}")


# Movie selection section
st.header("🍿 Find Similar Movies")


# Sort movie titles alphabetically
movie_titles = sorted(movies["title"].tolist())

# Find the default movie index
default_index = movie_titles.index("Toy Story (1995)")


# Create movie selection dropdown
selected_movie = st.selectbox(
    "Select your favorite movie:",
    movie_titles,
    index=default_index
)


# Display selected movie
st.write("Selected Movie:", selected_movie)


# Recommendation button
if st.button("✨ Get Recommendations"):

    try:

        # Generate movie recommendations
        recommendations = recommender.recommend_movies(
            selected_movie,
            movies,
            tfidf_matrix,
            top_n=5
        )

        # Handle empty recommendation results
        if recommendations is None or recommendations.empty:

            st.warning(
                "No recommendations found. "
                "Please select another movie."
            )

        else:

            st.subheader("🎬 Your Recommended Movies")

            # Rename columns for better presentation
            display_recommendations = recommendations.rename(
                columns={
                    "title": "Movie Title",
                    "similarity_score": "Similarity Score"
                }
            )

            # Display formatted recommendation table
            st.dataframe(
                display_recommendations,
                width="stretch",
                hide_index=True,
                column_config={
                    "Movie Title": st.column_config.TextColumn(
                        "Movie Title"
                    ),
                    "Similarity Score": st.column_config.NumberColumn(
                        "Similarity Score",
                        format="%.4f"
                    )
                }
            )

            # Display information about similarity scores
            st.caption(
                "Similarity scores represent content similarity, "
                "not movie ratings."
            )

    except Exception:

        st.error(
            "Unable to generate recommendations. "
            "Please try again."
        )
