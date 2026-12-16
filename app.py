
import html
import random
from pathlib import Path

import pandas as pd
import streamlit as st
import recommender
import collection_manager
import movie_insights
import collaborative_recommender
import hybrid_recommender


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="CineMatch AI",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

[data-testid="stAppViewContainer"] {
    background-color: #07111F;
}

[data-testid="stHeader"] {
    background-color: rgba(7, 17, 31, 0.9);
}

[data-testid="stSidebar"] {
    background-color: #0B1726;
    border-right: 1px solid #1B3045;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

h1, h2, h3 {
    color: #E5F3FF;
}

p, label {
    color: #AFC4D8;
}


/* --------------------------------------------------
   PREMIUM BUTTONS
-------------------------------------------------- */

.stButton > button {
    background: linear-gradient(90deg, #0891B2, #22D3EE) !important;
    color: #041521 !important;
    border: 1px solid #22D3EE !important;
    border-radius: 10px;
    font-weight: 800 !important;
    min-height: 46px;
    transition: all 0.2s ease;
    opacity: 1 !important;
    box-shadow: 0 4px 15px rgba(34, 211, 238, 0.15);
}

.stButton > button p {
    color: #041521 !important;
    font-weight: 800 !important;
    opacity: 1 !important;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #22D3EE, #67E8F9) !important;
    border: 1px solid #67E8F9 !important;
    color: #041521 !important;
    box-shadow: 0 5px 20px rgba(34, 211, 238, 0.3);
    transform: translateY(-1px);
}

.stButton > button:disabled {
    opacity: 1 !important;
    color: #041521 !important;
}


/* --------------------------------------------------
   SELECT BOX
-------------------------------------------------- */

div[data-baseweb="select"] > div {
    background-color: #0D1B2A;
    border-color: #29445D;
    border-radius: 9px;
}


/* --------------------------------------------------
   HERO BANNER
-------------------------------------------------- */

.hero-card {
    padding: 35px;
    min-height: 230px;
    border-radius: 18px;
    background:
        radial-gradient(circle at 85% 20%, #155E75 0%, transparent 35%),
        linear-gradient(120deg, #10243A, #0D1B2A 65%, #12344A);
    border: 1px solid #24516A;
    margin-top: 15px;
    margin-bottom: 25px;
}

.hero-label {
    color: #67E8F9;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 3px;
}

.hero-title {
    color: #F0F9FF;
    font-size: 34px;
    font-weight: 800;
    margin-top: 15px;
    margin-bottom: 10px;
}

.hero-description {
    color: #B8CDDE;
    font-size: 15px;
    max-width: 600px;
}

.hero-tag {
    display: inline-block;
    color: #67E8F9;
    background-color: #16445A;
    padding: 7px 13px;
    border-radius: 20px;
    margin-top: 12px;
    margin-right: 7px;
    font-size: 12px;
}


/* --------------------------------------------------
   SECTION HEADINGS
-------------------------------------------------- */

.section-heading {
    color: #E5F3FF;
    font-size: 21px;
    font-weight: 750;
    margin-top: 20px;
    margin-bottom: 12px;
}


/* --------------------------------------------------
   MOVIE RECOMMENDATION CARDS
-------------------------------------------------- */

.movie-card {
    background: #0D1B2A;
    border: 1px solid #1D344A;
    border-radius: 13px;
    padding: 12px;
    min-height: 205px;
    transition: 0.2s ease;
}

.poster-art {
    height: 105px;
    border-radius: 9px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 38px;
    margin-bottom: 12px;
}

.art-0 {
    background: linear-gradient(135deg, #164E63, #0E7490);
}

.art-1 {
    background: linear-gradient(135deg, #312E81, #6D28D9);
}

.art-2 {
    background: linear-gradient(135deg, #713F12, #B45309);
}

.art-3 {
    background: linear-gradient(135deg, #14532D, #15803D);
}

.art-4 {
    background: linear-gradient(135deg, #831843, #BE185D);
}

.movie-title {
    color: #E5F3FF;
    font-size: 13px;
    font-weight: 700;
    line-height: 1.4;
    min-height: 38px;
}

.movie-score {
    color: #67E8F9;
    font-size: 12px;
    margin-top: 5px;
}


/* --------------------------------------------------
   CATEGORY PANELS
-------------------------------------------------- */

.side-panel {
    background: #0D1B2A;
    border: 1px solid #1D344A;
    border-radius: 15px;
    padding: 18px;
}

.category-item {
    padding: 10px 12px;
    background: #13263A;
    border-radius: 8px;
    color: #D8EAF7;
    margin-top: 9px;
    font-size: 13px;
}

.small-note {
    color: #7F9DB5;
    font-size: 12px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD RECOMMENDATION SYSTEM
# --------------------------------------------------

@st.cache_resource
def load_recommendation_system():

    movies = recommender.load_movies()

    tfidf, tfidf_matrix = recommender.build_model(movies)

    return movies, tfidf, tfidf_matrix


@st.cache_resource
def load_collaborative_system():
    """Load ratings and build the user-based collaborative filtering model."""

    base_dir = Path(__file__).resolve().parent
    ratings_path = base_dir / "data" / "ratings.csv"

    ratings = pd.read_csv(ratings_path)

    rating_matrix, user_means, user_similarity = (
        collaborative_recommender.build_collaborative_model(ratings)
    )

    return rating_matrix, user_means, user_similarity


try:

    with st.spinner("Loading CineMatch AI..."):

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


# --------------------------------------------------
# PREPARE MOVIE AND GENRE DATA
# --------------------------------------------------

movie_titles = sorted(movies["title"].tolist())

default_index = (
    movie_titles.index("Toy Story (1995)")
    if "Toy Story (1995)" in movie_titles
    else 0
)

genre_counts = (
    movies["genres"]
    .dropna()
    .str.split("|")
    .explode()
    .value_counts()
)

genre_counts = genre_counts.drop(
    labels=["(no genres listed)", "Unknown"],
    errors="ignore"
)

genre_options = sorted(genre_counts.index.tolist())


# --------------------------------------------------
# COLLECTION HELPER FUNCTIONS
# --------------------------------------------------

def get_movie_record(movie_title):
    """Return a MovieLens record for the collection database."""

    matching_movies = movies.loc[movies["title"] == movie_title]

    if matching_movies.empty:
        return None

    movie = matching_movies.iloc[0]

    return {
        "movie_id": int(movie["movieId"]),
        "title": str(movie["title"]),
        "genres": str(movie["genres"]),
        "year": str(movie["year"])
    }


def save_movie_to_collection(movie_title, make_favorite=False):
    """Save a movie and optionally mark it as a favourite."""

    movie_record = get_movie_record(movie_title)

    if movie_record is None:
        return "not_found"

    movie_id = movie_record["movie_id"]
    existing_movie = collection_manager.get_movie(movie_id)

    # Movie already exists in the database.
    if existing_movie is not None:

        if make_favorite:

            if existing_movie["is_favorite"] == 1:
                return "already_favorite"

            collection_manager.set_favorite(movie_id, True)

            return "favorite_added"

        return "already_in_collection"

    # Add a new movie.
    added = collection_manager.add_movie(
        movie_id,
        movie_record["title"],
        movie_record["genres"],
        movie_record["year"]
    )

    if not added:
        return "already_in_collection"

    # Mark as favourite when requested.
    if make_favorite:

        collection_manager.set_favorite(movie_id, True)

        return "favorite_added"

    return "collection_added"


# --------------------------------------------------
# SURPRISE ME - RANDOM MOVIE SELECTION
# --------------------------------------------------

if "home_movie_select" not in st.session_state:

    st.session_state["home_movie_select"] = movie_titles[default_index]


def select_random_movie():
    """Select a random movie and clear old recommendations."""

    st.session_state["home_movie_select"] = random.choice(movie_titles)

    st.session_state.pop("last_recommendations", None)
    st.session_state.pop("last_recommended_movie", None)


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

with st.sidebar:

    st.markdown(
        """
        <div style="padding: 12px 0 25px 0;">
            <div style="font-size: 27px; font-weight: 800; color: #67E8F9;">
                🎬 CineMatch
            </div>
            <div style="font-size: 12px; color: #829DB5;">
                YOUR PERSONAL MOVIE DISCOVERY HUB
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("##### MAIN MENU")

    selected_page = st.radio(
        "Navigation",
        [
            "🏠 Home",
            "✨ For You",
            "🧠 Hybrid",
            "🔎 Explore",
            "❤️ Favourites",
            "🎭 Genres",
            "📚 My Collection"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown(
        """
        <div style="background-color: #13263A; padding: 15px;
                    border-radius: 12px;">
            <div style="color: #67E8F9; font-weight: 700;">
                ✨ CineMatch AI
            </div>
            <div style="font-size: 12px; color: #AFC4D8; margin-top: 7px;">
                Discover movies that match your taste.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        "<p class='small-note'>Built with Python & Machine Learning</p>",
        unsafe_allow_html=True
    )


# --------------------------------------------------
# DAY 13 - PERSONALIZED RECOMMENDATIONS PAGE
# --------------------------------------------------

if selected_page == "✨ For You":

    st.title("✨ For You – Personalized Recommendations")

    st.write(
        "Discover movies based on the rating patterns of users "
        "with similar preferences."
    )

    try:
        with st.spinner("Loading personalized recommendation model..."):
            rating_matrix, user_means, user_similarity = (
                load_collaborative_system()
            )

    except FileNotFoundError:
        st.error(
            "Ratings dataset not found. Please place ratings.csv "
            "inside the data folder."
        )
        st.stop()

    except Exception as error:
        st.error(
            f"Unable to load the collaborative filtering model: {error}"
        )
        st.stop()

    user_options = [int(user_id) for user_id in rating_matrix.index]

    control_col1, control_col2 = st.columns(2)

    with control_col1:
        selected_user_id = st.selectbox(
            "Select MovieLens User ID",
            user_options,
            index=0,
            format_func=lambda user_id: f"User {user_id}",
            key="personalized_user_id"
        )

        minimum_support = st.slider(
            "Minimum similar users who rated a movie",
            min_value=2,
            max_value=10,
            value=5,
            step=1,
            key="personalized_min_support"
        )

    with control_col2:
        neighbor_count = st.slider(
            "Number of similar users to consider",
            min_value=5,
            max_value=50,
            value=20,
            step=5,
            key="personalized_neighbor_count"
        )

        recommendation_count = st.selectbox(
            "Number of recommendations",
            [5, 10, 15, 20],
            index=1,
            key="personalized_top_n"
        )

    user_rating_count = int(
        rating_matrix.loc[selected_user_id].count()
    )
    user_average_rating = float(
        user_means.loc[selected_user_id]
    )

    positive_neighbors = user_similarity.loc[selected_user_id].drop(
        selected_user_id
    )
    positive_neighbors = positive_neighbors[
        positive_neighbors > 0
    ].nlargest(neighbor_count)

    metric_col1, metric_col2, metric_col3 = st.columns(3)

    metric_col1.metric(
        "Movies Rated",
        user_rating_count
    )
    metric_col2.metric(
        "Average Rating",
        f"{user_average_rating:.2f} / 5"
    )
    metric_col3.metric(
        "Positive Similar Users",
        len(positive_neighbors)
    )

    st.caption(
        "Recommendations use ratings from similar MovieLens users. "
        "Predicted ratings are estimates, not actual user ratings."
    )

    if st.button(
        "✨ Generate Personalized Recommendations",
        use_container_width=True,
        key="generate_personalized_recommendations"
    ):

        try:
            with st.spinner("Finding movies that match this user's preferences..."):
                personalized_results = (
                    collaborative_recommender.recommend_for_user(
                        user_id=int(selected_user_id),
                        rating_matrix=rating_matrix,
                        user_means=user_means,
                        user_similarity=user_similarity,
                        movies=movies,
                        top_n=int(recommendation_count),
                        min_support=int(minimum_support),
                        neighbor_count=int(neighbor_count),
                        regularization=1.0
                    )
                )

            st.session_state["personalized_recommendations"] = personalized_results
            st.session_state["personalized_results_user_id"] = int(selected_user_id)
            st.session_state["personalized_results_support"] = int(minimum_support)
            st.session_state["personalized_results_neighbors"] = int(neighbor_count)

        except Exception as error:
            st.error(f"Unable to generate recommendations: {error}")

    if (
        "personalized_recommendations" in st.session_state
        and st.session_state.get("personalized_results_user_id") == int(selected_user_id)
    ):

        personalized_results = st.session_state["personalized_recommendations"]

        st.markdown("---")
        st.subheader(f"🍿 Recommendations for User {selected_user_id}")

        if personalized_results.empty:
            st.warning(
                "No recommendations were found with these settings. "
                "Try lowering the minimum support or increasing the number of similar users."
            )
        else:
            display_results = personalized_results[
                ["title", "predicted_rating", "similar_users_rated"]
            ].copy()

            display_results = display_results.rename(
                columns={
                    "title": "Movie",
                    "predicted_rating": "Predicted Rating",
                    "similar_users_rated": "Similar Users Who Rated It"
                }
            )

            display_results["Predicted Rating"] = (
                display_results["Predicted Rating"].round(3)
            )

            st.dataframe(
                display_results,
                width="stretch",
                hide_index=True
            )

            st.caption(
                f"Using up to {st.session_state['personalized_results_neighbors']} "
                f"similar users and a minimum support of "
                f"{st.session_state['personalized_results_support']}. "
                "Predicted ratings are model estimates and should not be interpreted as guarantees."
            )

    else:
        st.info(
            "Choose a MovieLens user and click Generate Personalized Recommendations."
        )

    st.stop()


# --------------------------------------------------
# DAY 14 - HYBRID RECOMMENDATIONS PAGE
# --------------------------------------------------

if selected_page == "🧠 Hybrid":

    st.title("🧠 Hybrid Movie Recommendations")

    st.write(
        "Combine movie-content similarity with personalized ratings "
        "from similar MovieLens users."
    )

    try:
        with st.spinner("Loading collaborative recommendation data..."):
            rating_matrix, user_means, user_similarity = (
                load_collaborative_system()
            )

    except FileNotFoundError:
        st.error(
            "Ratings dataset not found. Please place ratings.csv "
            "inside the data folder."
        )
        st.stop()

    except Exception as error:
        st.error(
            f"Unable to load collaborative recommendation data: {error}"
        )
        st.stop()

    hybrid_user_options = [
        int(user_id) for user_id in rating_matrix.index
    ]

    st.markdown("### Configure your recommendations")

    hybrid_col1, hybrid_col2 = st.columns(2)

    with hybrid_col1:

        hybrid_selected_movie = st.selectbox(
            "Choose a movie you like",
            movie_titles,
            index=default_index,
            key="hybrid_selected_movie"
        )

        hybrid_selected_user = st.selectbox(
            "Select MovieLens User ID",
            hybrid_user_options,
            index=0,
            format_func=lambda user_id: f"User {user_id}",
            key="hybrid_selected_user"
        )

        hybrid_top_n = st.selectbox(
            "Number of recommendations",
            [5, 10, 15, 20],
            index=1,
            key="hybrid_top_n"
        )

    with hybrid_col2:

        hybrid_content_weight = st.slider(
            "Content-Based Weight",
            min_value=0.0,
            max_value=1.0,
            value=0.25,
            step=0.05,
            help=(
                "The remaining weight is assigned to Collaborative Filtering. "
                "For example, 0.25 means 25% content and 75% collaborative."
            ),
            key="hybrid_content_weight"
        )

        hybrid_min_support = st.slider(
            "Minimum similar users who rated a movie",
            min_value=2,
            max_value=10,
            value=5,
            step=1,
            key="hybrid_min_support"
        )

        hybrid_neighbor_count = st.slider(
            "Number of similar users to consider",
            min_value=5,
            max_value=50,
            value=20,
            step=5,
            key="hybrid_neighbor_count"
        )

    hybrid_collaborative_weight = 1.0 - hybrid_content_weight

    weight_col1, weight_col2 = st.columns(2)

    weight_col1.metric(
        "Content-Based Weight",
        f"{hybrid_content_weight:.0%}"
    )

    weight_col2.metric(
        "Collaborative Weight",
        f"{hybrid_collaborative_weight:.0%}"
    )

    st.caption(
        "The initial 25% content / 75% collaborative setting is based on "
        "the current MovieLens evaluation experiment. You can adjust it "
        "to compare different recommendation mixes."
    )

    hybrid_user_rating_count = int(
        rating_matrix.loc[hybrid_selected_user].count()
    )

    hybrid_user_average = float(
        user_means.loc[hybrid_selected_user]
    )

    info_col1, info_col2 = st.columns(2)

    info_col1.metric(
        "Movies Rated by User",
        hybrid_user_rating_count
    )

    info_col2.metric(
        "User Average Rating",
        f"{hybrid_user_average:.2f} / 5"
    )

    st.caption(
        "Hybrid scores combine content similarity and normalized "
        "collaborative predicted ratings. Predicted ratings are estimates."
    )

    if st.button(
        "🧠 Generate Hybrid Recommendations",
        use_container_width=True,
        key="generate_hybrid_recommendations"
    ):

        try:
            with st.spinner(
                "Combining content and collaborative recommendations..."
            ):
                hybrid_results = hybrid_recommender.recommend_hybrid(
                    selected_movie=hybrid_selected_movie,
                    user_id=int(hybrid_selected_user),
                    movies=movies,
                    tfidf_matrix=tfidf_matrix,
                    rating_matrix=rating_matrix,
                    user_means=user_means,
                    user_similarity=user_similarity,
                    top_n=int(hybrid_top_n),
                    min_support=int(hybrid_min_support),
                    neighbor_count=int(hybrid_neighbor_count),
                    regularization=1.0,
                    content_weight=float(hybrid_content_weight)
                )

            st.session_state["hybrid_recommendations"] = hybrid_results
            st.session_state["hybrid_recommendation_settings"] = {
                "movie": hybrid_selected_movie,
                "user_id": int(hybrid_selected_user),
                "content_weight": float(hybrid_content_weight),
                "top_n": int(hybrid_top_n),
                "min_support": int(hybrid_min_support),
                "neighbor_count": int(hybrid_neighbor_count)
            }

        except Exception as error:
            st.error(
                f"Unable to generate hybrid recommendations: {error}"
            )

    current_hybrid_settings = {
        "movie": hybrid_selected_movie,
        "user_id": int(hybrid_selected_user),
        "content_weight": float(hybrid_content_weight),
        "top_n": int(hybrid_top_n),
        "min_support": int(hybrid_min_support),
        "neighbor_count": int(hybrid_neighbor_count)
    }

    saved_hybrid_settings = st.session_state.get(
        "hybrid_recommendation_settings"
    )

    if (
        "hybrid_recommendations" in st.session_state
        and saved_hybrid_settings == current_hybrid_settings
    ):

        hybrid_results = st.session_state["hybrid_recommendations"]

        st.markdown("---")
        st.subheader(
            f"🎬 Hybrid Recommendations for {hybrid_selected_movie}"
        )

        if hybrid_results is None or hybrid_results.empty:

            st.warning(
                "No hybrid recommendations were found with these settings. "
                "Try lowering minimum support or increasing the number "
                "of similar users."
            )

        else:

            required_columns = [
                "title",
                "content_similarity",
                "predicted_rating",
                "collaborative_score",
                "similar_users_rated",
                "hybrid_score"
            ]

            missing_columns = [
                column for column in required_columns
                if column not in hybrid_results.columns
            ]

            if missing_columns:

                st.error(
                    "The hybrid recommender returned an unexpected "
                    f"result format. Missing columns: {missing_columns}"
                )

            else:

                display_hybrid_results = hybrid_results[
                    required_columns
                ].copy()

                display_hybrid_results = display_hybrid_results.rename(
                    columns={
                        "title": "Movie",
                        "content_similarity": "Content Similarity",
                        "predicted_rating": "Predicted Rating",
                        "collaborative_score": "Collaborative Score",
                        "similar_users_rated": "Similar Users Who Rated It",
                        "hybrid_score": "Hybrid Score"
                    }
                )

                for column in [
                    "Content Similarity",
                    "Collaborative Score",
                    "Hybrid Score"
                ]:
                    display_hybrid_results[column] = (
                        display_hybrid_results[column].round(4)
                    )

                display_hybrid_results["Predicted Rating"] = (
                    display_hybrid_results["Predicted Rating"].round(3)
                )

                st.dataframe(
                    display_hybrid_results,
                    width="stretch",
                    hide_index=True
                )

                best_hybrid_score = float(
                    hybrid_results["hybrid_score"].max()
                )

                metric_col1, metric_col2, metric_col3 = st.columns(3)

                metric_col1.metric(
                    "Recommendations",
                    len(hybrid_results)
                )

                metric_col2.metric(
                    "Top Hybrid Score",
                    f"{best_hybrid_score:.4f}"
                )

                metric_col3.metric(
                    "Content / Collaborative",
                    f"{hybrid_content_weight:.0%} / "
                    f"{hybrid_collaborative_weight:.0%}"
                )

                st.caption(
                    "Hybrid Score is a weighted ranking score, not a movie "
                    "rating or a probability that you will like the movie. "
                    "Predicted Rating is an estimate from Collaborative Filtering."
                )

    elif "hybrid_recommendations" not in st.session_state:

        st.info(
            "Choose a movie and a MovieLens user, adjust the weights if "
            "needed, then click Generate Hybrid Recommendations."
        )

    else:

        st.info(
            "Your settings have changed. Click Generate Hybrid "
            "Recommendations to refresh the results."
        )

    st.stop()


# --------------------------------------------------
# EXPLORE PAGE - SEARCH AND FILTERS
# --------------------------------------------------

if selected_page == "🔎 Explore":

    st.title("🔎 Explore Movies")

    st.write(
        "Search and discover movies from the CineMatch library."
    )

    search_query = st.text_input(
        "Search movie by title",
        placeholder="Enter a movie name...",
        key="explore_search"
    )

    filter_col1, filter_col2 = st.columns(2)

    with filter_col1:

        selected_explore_genre = st.selectbox(
            "Filter by Genre",
            ["All Genres"] + genre_options,
            key="explore_genre"
        )

    year_options = sorted(
        movies["year"].astype(str).dropna().unique().tolist()
    )

    year_options = [
        year for year in year_options
        if year not in ["Unknown", "", "nan"]
    ]

    with filter_col2:

        selected_year = st.selectbox(
            "Filter by Release Year",
            ["All Years"] + year_options,
            key="explore_year"
        )

    # Apply filters

    filtered_movies = movies.copy()

    if search_query.strip():

        filtered_movies = filtered_movies[
            filtered_movies["title"].str.contains(
                search_query.strip(),
                case=False,
                regex=False,
                na=False
            )
        ]

    if selected_explore_genre != "All Genres":

        filtered_movies = filtered_movies[
            filtered_movies["genres"].str.contains(
                selected_explore_genre,
                regex=False,
                na=False
            )
        ]

    if selected_year != "All Years":

        filtered_movies = filtered_movies[
            filtered_movies["year"].astype(str) == selected_year
        ]

    st.markdown("---")

    st.subheader("🎬 Search Results")

    st.metric(
        "Movies Found",
        f"{len(filtered_movies):,}"
    )

    if filtered_movies.empty:

        st.warning(
            "No movies found. Try changing your search or filters."
        )

    else:

        st.dataframe(
            filtered_movies[["title", "year", "genres"]].head(100),
            width="stretch",
            hide_index=True
        )

        if len(filtered_movies) > 100:

            st.caption(
                "Showing the first 100 results. "
                "Use search and filters to narrow down your results."
            )

    st.stop()


# --------------------------------------------------
# GENRES PAGE
# --------------------------------------------------

if selected_page == "🎭 Genres":

    st.title("🎭 Explore Movie Genres")

    st.write("Discover movies from different genres.")

    selected_genre = st.selectbox(
        "Choose a genre",
        genre_options
    )

    genre_movies = movies[
        movies["genres"].str.contains(
            selected_genre,
            regex=False,
            na=False
        )
    ]

    st.metric("Movies in this genre", len(genre_movies))

    st.dataframe(
        genre_movies[["title", "genres"]].head(100),
        width="stretch",
        hide_index=True
    )

    st.stop()


# --------------------------------------------------
# FAVOURITES PAGE
# --------------------------------------------------

if selected_page == "❤️ Favourites":

    st.title("❤️ My Favourite Movies")

    st.write("All the movies you have marked as favourites.")

    try:

        favorite_movies = collection_manager.get_favorites()

    except Exception:

        st.error("Unable to load your favourite movies.")

        st.stop()

    st.metric(
        "Favourite Movies",
        len(favorite_movies)
    )

    if not favorite_movies:

        st.info(
            "Your favourites list is empty. "
            "Go to Home and use the Add to Favourites button to save a movie."
        )

    else:

        for movie in favorite_movies:

            movie_id = movie["movie_id"]

            safe_title = html.escape(movie["title"])
            safe_genres = html.escape(movie["genres"] or "Unknown")
            safe_year = html.escape(movie["year"] or "Unknown")

            movie_col, unfavourite_col, remove_col = st.columns(
                [0.54, 0.24, 0.22],
                vertical_alignment="center"
            )

            with movie_col:

                st.markdown(
                    f"**🎬 {safe_title}**  \n"
                    f"<span style='color:#8FAFC7;font-size:12px;'>"
                    f"{safe_year} · {safe_genres}</span>",
                    unsafe_allow_html=True
                )

            with unfavourite_col:

                if st.button(
                    "💔 Remove Favourite",
                    key=f"unfavourite_{movie_id}",
                    use_container_width=True
                ):

                    collection_manager.set_favorite(
                        movie_id,
                        False
                    )

                    st.rerun()

            with remove_col:

                if st.button(
                    "🗑️ Remove",
                    key=f"remove_favourite_movie_{movie_id}",
                    use_container_width=True
                ):

                    collection_manager.remove_movie(movie_id)

                    st.rerun()

            st.divider()

    st.stop()


# --------------------------------------------------
# MY COLLECTION PAGE
# --------------------------------------------------

if selected_page == "📚 My Collection":

    st.title("📚 My Movie Collection")

    st.write(
        "Manage the movies you have saved to your collection."
    )

    try:

        saved_movies = collection_manager.get_collection()

    except Exception:

        st.error("Unable to load your movie collection.")

        st.stop()

    favorite_count = sum(
        movie["is_favorite"] == 1
        for movie in saved_movies
    )

    metric_col1, metric_col2 = st.columns(2)

    metric_col1.metric(
        "Movies in Collection",
        len(saved_movies)
    )

    metric_col2.metric(
        "Favourite Movies",
        favorite_count
    )

    if not saved_movies:

        st.info(
            "Your collection is empty. "
            "Go to Home and add a movie to My Collection or Favourites."
        )

    else:

        for movie in saved_movies:

            movie_id = movie["movie_id"]

            is_favorite = movie["is_favorite"] == 1

            safe_title = html.escape(movie["title"])
            safe_genres = html.escape(movie["genres"] or "Unknown")
            safe_year = html.escape(movie["year"] or "Unknown")

            movie_col, favorite_col, remove_col = st.columns(
                [0.54, 0.24, 0.22],
                vertical_alignment="center"
            )

            with movie_col:

                favorite_label = (
                    "❤️ Favourite"
                    if is_favorite
                    else "☆ In Collection"
                )

                st.markdown(
                    f"**🎬 {safe_title}**  \n"
                    f"<span style='color:#8FAFC7;font-size:12px;'>"
                    f"{safe_year} · {safe_genres} · {favorite_label}</span>",
                    unsafe_allow_html=True
                )

            with favorite_col:

                button_label = (
                    "💔 Unfavourite"
                    if is_favorite
                    else "❤️ Add Favourite"
                )

                if st.button(
                    button_label,
                    key=f"toggle_favourite_{movie_id}",
                    use_container_width=True
                ):

                    collection_manager.set_favorite(
                        movie_id,
                        not is_favorite
                    )

                    st.rerun()

            with remove_col:

                if st.button(
                    "🗑️ Remove",
                    key=f"remove_collection_movie_{movie_id}",
                    use_container_width=True
                ):

                    collection_manager.remove_movie(movie_id)

                    st.rerun()

            st.divider()

    st.stop()


# --------------------------------------------------
# MAIN DASHBOARD HEADER
# --------------------------------------------------

header_col1, header_col2 = st.columns([0.75, 0.25])

with header_col1:

    st.markdown(
        """
        <div style="
            color: #67E8F9;
            font-size: 13px;
            font-weight: 700;
            letter-spacing: 2px;
            line-height: 1.8;
            min-height: 28px;
            padding: 5px 0 8px 0;
            margin: 0;
            display: block;
            overflow: visible;
        ">
            WELCOME TO CINEMATCH AI
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <h1 style="
            color: #E5F3FF;
            font-size: 42px;
            line-height: 1.3;
            margin: 0 0 12px 0;
            padding: 0;
        ">
            Discover your next favourite.
        </h1>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <p style="
            color: #9DB5CA;
            font-size: 16px;
            line-height: 1.6;
            margin: 0;
        ">
            Find movies that match your taste using Machine Learning.
        </p>
        """,
        unsafe_allow_html=True
    )


with header_col2:

    st.markdown(
        """
        <div style="text-align: right; padding-top: 20px;
                    color: #67E8F9; font-weight: 700;">
            ✨ AI MOVIE DISCOVERY
        </div>
        """,
        unsafe_allow_html=True
    )


# --------------------------------------------------
# MAIN CONTENT AND CATEGORY PANEL
# --------------------------------------------------

main_col, category_col = st.columns(
    [0.73, 0.27],
    gap="large"
)


# ==================================================
# MAIN COLUMN
# ==================================================

with main_col:

    st.markdown(
        "<div class='section-heading'>🔎 Find Your Movie</div>",
        unsafe_allow_html=True
    )

    # Movie selector and Surprise Me button

    movie_select_col, surprise_col = st.columns([0.78, 0.22])

    with movie_select_col:

        selected_movie = st.selectbox(
            "Search or select a movie",
            movie_titles,
            key="home_movie_select"
        )

    with surprise_col:

        st.markdown(
            "<div style='height: 29px;'></div>",
            unsafe_allow_html=True
        )

        st.button(
            "🎲 Surprise Me",
            use_container_width=True,
            on_click=select_random_movie
        )

    # --------------------------------------------------
    # ADD TO FAVOURITES AND COLLECTION
    # --------------------------------------------------

    action_col1, action_col2 = st.columns(2)

    with action_col1:

        if st.button(
            "❤️ Add to Favourites",
            key="add_selected_to_favourites",
            use_container_width=True
        ):

            result = save_movie_to_collection(
                selected_movie,
                make_favorite=True
            )

            if result == "favorite_added":

                st.success(
                    "Movie added to your Favourites and My Collection!"
                )

            elif result == "already_favorite":

                st.info(
                    "This movie is already in your Favourites."
                )

            else:

                st.error(
                    "Unable to add this movie to Favourites."
                )

    with action_col2:

        if st.button(
            "➕ Add to My Collection",
            key="add_selected_to_collection",
            use_container_width=True
        ):

            result = save_movie_to_collection(
                selected_movie,
                make_favorite=False
            )

            if result == "collection_added":

                st.success(
                    "Movie added to My Collection!"
                )

            elif result == "already_in_collection":

                st.info(
                    "This movie is already in My Collection."
                )

            else:

                st.error(
                    "Unable to add this movie to My Collection."
                )

    safe_selected_movie = html.escape(selected_movie)

    # Featured movie banner

    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-label">YOUR MOVIE DISCOVERY STARTS HERE</div>
            <div class="hero-title">Discover. Match. Watch.</div>
            <div class="hero-description">
                Start with a movie you love and let CineMatch AI
                discover films with similar content.
            </div>
            <div class="hero-tag">✦ Machine Learning</div>
            <div class="hero-tag">✦ Smart Recommendations</div>
            <div class="hero-tag">✦ Content-Based Filtering</div>
            <p style="color: #AFC4D8; margin-top: 18px; font-size: 13px;">
                Selected movie: <strong>{safe_selected_movie}</strong>
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # --------------------------------------------------
    # DAY 11 - SELECTED MOVIE DETAILS
    # --------------------------------------------------

    selected_details = movie_insights.get_movie_details(
        selected_movie,
        movies
    )

    if selected_details is not None:

        st.markdown("### 🎞️ Movie Details")

        details_col1, details_col2 = st.columns([0.22, 0.78])

        with details_col1:
            st.metric("Release Year", selected_details["year"])

        with details_col2:
            st.markdown("**Genres**")

            if selected_details["genres"]:
                st.write(" · ".join(selected_details["genres"]))
            else:
                st.write("Genre information is unavailable.")

        st.caption(
            f"MovieLens movie ID: {selected_details['movie_id']}"
        )

    # Recommendation section

    st.markdown(
        "<div class='section-heading'>🍿 Find Similar Movies</div>",
        unsafe_allow_html=True
    )

    st.write(
        "Get five movie recommendations based on your selected movie."
    )

    if st.button(
        "✨ Get Recommendations",
        use_container_width=True
    ):

        try:

            with st.spinner("Finding movies you may love..."):

                recommendations = recommender.recommend_movies(
                    selected_movie,
                    movies,
                    tfidf_matrix,
                    top_n=5
                )

            if recommendations is None or recommendations.empty:

                st.warning(
                    "No recommendations found. Please select another movie."
                )

            else:

                st.session_state["last_recommendations"] = recommendations

                st.session_state["last_recommended_movie"] = selected_movie

        except Exception:

            st.error(
                "Unable to generate recommendations. Please try again."
            )

    # Display recommendation cards and Day 11 explanations.

    if (
        "last_recommendations" in st.session_state
        and st.session_state.get("last_recommended_movie") == selected_movie
    ):

        recommendations = st.session_state["last_recommendations"]

        recommended_movie = st.session_state["last_recommended_movie"]

        st.markdown(
            f"### 🎬 Recommended for {html.escape(recommended_movie)}"
        )

        card_columns = st.columns(5)

        for index, (_, row) in enumerate(recommendations.iterrows()):

            safe_title = html.escape(str(row["title"]))

            score = float(row["similarity_score"])

            art_class = f"art-{index % 5}"

            with card_columns[index % 5]:

                st.markdown(
                    f"""
                    <div class="movie-card">
                        <div class="poster-art {art_class}">
                            🎬
                        </div>
                        <div class="movie-title">
                            {safe_title}
                        </div>
                        <div class="movie-score">
                            Match: {score:.2%}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        st.caption(
            "Match percentages represent content similarity, "
            "not movie ratings or guaranteed personal preferences."
        )

        st.markdown("### 💡 Why These Movies?")
        st.write(
            "Open a movie below to see its shared genres and the text "
            "features that contributed to its content similarity."
        )

        for _, row in recommendations.iterrows():

            recommendation_title = str(row["title"])

            with st.expander(f"💡 Why is {recommendation_title} recommended?"):

                try:
                    explanation = movie_insights.explain_recommendation(
                        selected_movie,
                        recommendation_title,
                        movies,
                        tfidf,
                        tfidf_matrix,
                        top_n=5
                    )

                    if explanation is None:
                        st.info("No explanation details are available for this movie.")
                        continue

                    shared_genres = explanation["shared_genres"]
                    matching_terms = explanation["matching_terms"]

                    st.markdown("**Shared genres**")

                    if shared_genres:
                        st.write(" · ".join(shared_genres))
                    else:
                        st.write("No shared genres were found in the dataset metadata.")

                    st.markdown("**Matching text features**")

                    if matching_terms:
                        st.write(" · ".join(matching_terms))
                    else:
                        st.write("No shared text features were found.")

                    st.caption(
                        "These terms are shared TF-IDF features from movie titles "
                        "and genres. They indicate text similarity, not plot or "
                        "story equivalence."
                    )

                except Exception:
                    st.warning(
                        "Could not generate the explanation for this movie. "
                        "Please check movie_insights.py."
                    )

    else:

        st.info(
            "Select a movie and click Get Recommendations "
            "to discover similar movies."
        )


# ==================================================
# RIGHT CATEGORY PANEL
# ==================================================

with category_col:

    st.markdown(
        """
        <div class="side-panel">
            <h3 style="margin-top: 0;">🎭 Categories</h3>
            <p style="font-size: 12px; color: #8FAFC7;">
                Explore movies by genre.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    selected_category = st.selectbox(
        "Browse genres",
        genre_options,
        label_visibility="collapsed"
    )

    category_movies = movies[
        movies["genres"].str.contains(
            selected_category,
            regex=False,
            na=False
        )
    ]

    st.markdown(
        f"""
        <div class="side-panel" style="margin-top: 10px;">
            <div style="font-size: 13px; color: #67E8F9;">
                SELECTED GENRE
            </div>
            <h3>{html.escape(selected_category)}</h3>
            <div style="font-size: 13px; color: #AFC4D8;">
                {len(category_movies):,} movies available
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("#### Explore this Genre")

    for _, movie in category_movies.head(5).iterrows():

        safe_title = html.escape(str(movie["title"]))

        st.markdown(
            f"""
            <div class="category-item">
                🎞️ {safe_title}
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("---")

    st.markdown(
        f"""
        <div class="side-panel">
            <div style="color: #67E8F9; font-weight: 700;">
                📊 CineMatch Library
            </div>
            <h2 style="margin-bottom: 0;">
                {len(movies):,}
            </h2>
            <div style="font-size: 12px; color: #AFC4D8;">
                Movies available
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.markdown(
    """
    <div style="text-align: center; color: #7894AA;
                font-size: 12px; padding: 10px;">
        🎬 CineMatch AI | Discover. Match. Watch.
        <br>
        Built with Python, Streamlit and Machine Learning.
    </div>
    """,
    unsafe_allow_html=True
)
