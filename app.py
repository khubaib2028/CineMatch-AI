
import html
import random
from pathlib import Path
from cinematic_artwork import build_original_artwork_card
from dataset_setup import ensure_movielens_data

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



/* ==================================================
   CINEMATCH AI - PREMIUM HOME REDESIGN
================================================== */

.cm-topline {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    margin-bottom: 18px;
}

.cm-brand-mark {
    color: #67E8F9;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 2.5px;
}

.cm-status-pill {
    display: inline-block;
    color: #A7F3D0;
    background: rgba(16, 185, 129, 0.12);
    border: 1px solid rgba(52, 211, 153, 0.25);
    padding: 7px 12px;
    border-radius: 30px;
    font-size: 11px;
    font-weight: 700;
}

.cm-hero {
    position: relative;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 25px;
    min-height: 280px;
    padding: 34px;
    margin: 8px 0 25px 0;
    border-radius: 22px;
    border: 1px solid #24445D;
    background:
        radial-gradient(circle at 75% 15%, rgba(34, 211, 238, 0.20), transparent 30%),
        radial-gradient(circle at 95% 90%, rgba(99, 102, 241, 0.20), transparent 35%),
        linear-gradient(115deg, #10263B 0%, #0B192A 58%, #10283B 100%);
    box-shadow: 0 18px 50px rgba(0, 0, 0, 0.22);
}

.cm-hero-copy {
    position: relative;
    z-index: 2;
    max-width: 650px;
}

.cm-eyebrow {
    color: #67E8F9;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 3px;
    margin-bottom: 15px;
}

.cm-hero-title {
    color: #F0F9FF;
    font-size: clamp(30px, 4vw, 47px);
    font-weight: 850;
    line-height: 1.12;
    letter-spacing: -1.5px;
    margin: 0 0 15px 0;
}

.cm-hero-title span {
    color: #67E8F9;
}

.cm-hero-description {
    color: #AFC4D8;
    font-size: 14px;
    line-height: 1.8;
    max-width: 530px;
    margin-bottom: 20px;
}

.cm-hero-tags {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}

.cm-hero-tag {
    color: #C9E7F5;
    background: rgba(103, 232, 249, 0.09);
    border: 1px solid rgba(103, 232, 249, 0.18);
    padding: 7px 11px;
    border-radius: 30px;
    font-size: 11px;
    font-weight: 650;
}

.cm-hero-visual {
    position: relative;
    flex: 0 0 270px;
    height: 220px;
    z-index: 1;
}

.cm-orbit {
    position: absolute;
    width: 210px;
    height: 210px;
    border: 1px solid rgba(103, 232, 249, 0.25);
    border-radius: 50%;
    top: 5px;
    left: 30px;
    box-shadow: 0 0 45px rgba(34, 211, 238, 0.12);
}

.cm-art-poster {
    position: absolute;
    width: 112px;
    height: 165px;
    padding: 12px;
    border: 1px solid rgba(255,255,255,0.20);
    border-radius: 13px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    box-shadow: 0 15px 35px rgba(0,0,0,0.35);
}

.cm-art-poster small {
    color: rgba(255,255,255,0.75);
    font-size: 8px;
    font-weight: 800;
    letter-spacing: 1.5px;
}

.cm-art-poster strong {
    color: white;
    font-size: 17px;
    line-height: 1.1;
    text-shadow: 0 2px 8px rgba(0,0,0,0.3);
}

.cm-art-poster span {
    color: rgba(255,255,255,0.78);
    font-size: 9px;
}

.cm-art-back {
    top: 30px;
    left: 15px;
    transform: rotate(-12deg);
    background: linear-gradient(145deg, #6D3156, #251B42 75%);
}

.cm-art-middle {
    top: 15px;
    left: 90px;
    transform: rotate(8deg);
    background: linear-gradient(145deg, #0E7490, #172554 80%);
}

.cm-art-front {
    top: 38px;
    left: 160px;
    transform: rotate(15deg);
    background: linear-gradient(145deg, #B45309, #451A2C 80%);
}

.cm-section-heading {
    color: #E5F3FF;
    font-size: 21px;
    font-weight: 800;
    margin: 22px 0 5px 0;
    letter-spacing: -0.3px;
}

.cm-section-caption {
    color: #809BB2;
    font-size: 12px;
    margin-bottom: 15px;
}

.cm-stat-card {
    background: linear-gradient(145deg, #102238, #0B1929);
    border: 1px solid #203B53;
    border-radius: 14px;
    padding: 15px;
    min-height: 88px;
}

.cm-stat-label {
    color: #8FAFC7;
    font-size: 10px;
    font-weight: 750;
    letter-spacing: 1px;
    text-transform: uppercase;
}

.cm-stat-value {
    color: #E5F3FF;
    font-size: 24px;
    font-weight: 850;
    margin-top: 6px;
}

.cm-stat-foot {
    color: #67E8F9;
    font-size: 10px;
    margin-top: 2px;
}

.cm-selected-panel {
    background: linear-gradient(120deg, #10243A, #0D1B2A);
    border: 1px solid #29465F;
    border-radius: 15px;
    padding: 18px;
    margin: 12px 0 18px 0;
}

.cm-selected-label {
    color: #67E8F9;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.8px;
    margin-bottom: 8px;
}

.cm-selected-title {
    color: #F0F9FF;
    font-size: 21px;
    font-weight: 800;
    margin-bottom: 8px;
}

.cm-genre-tag {
    display: inline-block;
    background: #173249;
    border: 1px solid #294D67;
    color: #C7E6F3;
    border-radius: 20px;
    padding: 5px 9px;
    font-size: 10px;
    margin: 3px 4px 0 0;
}

.cm-recommendation-card {
    background: #0D1B2A;
    border: 1px solid #203B53;
    border-radius: 15px;
    padding: 9px;
    min-height: 285px;
    transition: transform 0.2s ease, border-color 0.2s ease;
}

.cm-recommendation-card:hover {
    transform: translateY(-4px);
    border-color: #3E91AA;
}

.cm-poster-cover {
    height: 188px;
    border-radius: 10px;
    padding: 12px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    overflow: hidden;
    background:
        radial-gradient(circle at 75% 25%, rgba(255,255,255,0.18), transparent 32%),
        linear-gradient(145deg, var(--poster-a), var(--poster-b));
}

.cm-poster-top {
    display: flex;
    justify-content: space-between;
    color: rgba(255,255,255,0.78);
    font-size: 8px;
    font-weight: 800;
    letter-spacing: 1px;
}

.cm-poster-symbol {
    color: rgba(255,255,255,0.9);
    font-size: 37px;
    text-align: center;
    text-shadow: 0 5px 15px rgba(0,0,0,0.25);
}

.cm-poster-bottom {
    color: white;
    text-shadow: 0 2px 8px rgba(0,0,0,0.5);
}

.cm-poster-title {
    font-size: 13px;
    line-height: 1.25;
    font-weight: 850;
}

.cm-poster-year {
    font-size: 9px;
    margin-top: 5px;
    color: rgba(255,255,255,0.78);
}

.cm-card-details {
    padding: 10px 3px 3px 3px;
}

.cm-match-line {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 4px;
}

.cm-match-label {
    color: #8FAFC7;
    font-size: 9px;
    font-weight: 800;
    letter-spacing: 0.8px;
}

.cm-match-value {
    color: #67E8F9;
    font-size: 12px;
    font-weight: 850;
}

.cm-card-genre {
    color: #819BB1;
    font-size: 9px;
    line-height: 1.4;
    margin-top: 6px;
    min-height: 25px;
}

.cm-side-card {
    background: linear-gradient(145deg, #102238, #0D1B2A);
    border: 1px solid #203B53;
    border-radius: 15px;
    padding: 17px;
    margin-bottom: 12px;
}

.cm-side-title {
    color: #E5F3FF;
    font-size: 16px;
    font-weight: 800;
    margin-bottom: 5px;
}

.cm-side-subtitle {
    color: #839DB3;
    font-size: 11px;
    line-height: 1.6;
}

.cm-genre-row {
    background: #13283C;
    border: 1px solid #203E56;
    color: #CBE3F0;
    border-radius: 9px;
    padding: 10px 11px;
    margin-top: 8px;
    font-size: 11px;
}

.cm-genre-row span {
    color: #67E8F9;
    font-weight: 800;
}

@media (max-width: 900px) {
    .cm-hero {
        padding: 24px;
    }

    .cm-hero-visual {
        display: none;
    }

    .cm-hero-title {
        font-size: 32px;
    }
}



/* --------------------------------------------------
   ORIGINAL CINEMATIC ARTWORK (LOCAL / NO API)
-------------------------------------------------- */
.cm-original-art {
    position: relative;
    isolation: isolate;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-height: 235px;
    height: 235px;
    overflow: hidden;
    padding: 13px;
    border-radius: 12px;
    border: 1px solid rgba(222, 245, 255, 0.20);
    background:
        radial-gradient(ellipse at var(--art-light-x) var(--art-light-y), var(--art-glow), transparent 39%),
        linear-gradient(var(--art-angle), var(--art-a), var(--art-b) 72%);
    box-shadow: inset 0 1px 0 rgba(255,255,255,.12), 0 12px 28px rgba(0,0,0,.24);
}
.cm-original-art::before {
    content: "";
    position: absolute;
    z-index: -1;
    width: var(--art-ring-size);
    height: var(--art-ring-size);
    top: 45px;
    right: calc(-36px + var(--art-shift-x));
    border-radius: 50%;
    transform: rotate(var(--art-rotate));
    border: 1px solid rgba(255,255,255,.43);
    box-shadow: 0 0 0 12px rgba(255,255,255,.045), 0 0 0 27px rgba(255,255,255,.035), 0 0 46px var(--art-glow);
}
.cm-original-art::after {
    content: "";
    position: absolute;
    z-index: -1;
    inset: 0;
    opacity: .38;
    background: repeating-linear-gradient(132deg, transparent 0 19px, rgba(255,255,255,.12) 20px, transparent 21px 39px);
    mask-image: linear-gradient(115deg, transparent 12%, #000 100%);
}
.cm-art-meta {
    display: flex;
    justify-content: space-between;
    align-items: center;
    color: rgba(255,255,255,.82);
    font-size: 8px;
    font-weight: 850;
    letter-spacing: 1.25px;
    text-transform: uppercase;
}
.cm-art-scene {
    position: absolute;
    z-index: -1;
    left: 0;
    right: 0;
    top: 50px;
    height: 115px;
    overflow: hidden;
}
.cm-art-shape {
    position: absolute;
    display: block;
    border: 1px solid rgba(255,255,255,.62);
    box-shadow: 0 0 26px var(--art-glow);
}
.cm-art-scene .cm-art-shape-one {
    right: calc(20px + var(--art-shift-x));
    transform: rotate(var(--art-rotate));
}
.cm-art-shape-one {
    width: 86px;
    height: 86px;
    right: 20px;
    top: 5px;
    border-radius: 50%;
    background: radial-gradient(circle at 35% 30%, rgba(255,255,255,.62), var(--art-glow) 24%, rgba(255,255,255,.04) 68%);
}
.cm-art-shape-two {
    width: 125px;
    height: 1px;
    left: 10px;
    bottom: 20px;
    border: 0;
    background: rgba(255,255,255,.55);
    transform: rotate(-18deg);
}
.cm-art-shape-three {
    width: 54px;
    height: 72px;
    left: 28px;
    top: 4px;
    border-radius: 48% 48% 8% 8%;
    transform: rotate(24deg);
    background: linear-gradient(150deg, rgba(255,255,255,.28), rgba(255,255,255,.015));
}
.cm-art-scene-0 .cm-art-shape-one { width: 90px; height: 90px; right: 20px; top: 4px; }
.cm-art-scene-0 .cm-art-shape-three { transform: rotate(24deg); }
.cm-art-scene-1 .cm-art-shape-one { width: 118px; height: 66px; border-radius: 50% 12% 50% 12%; transform: rotate(-25deg); right: 9px; top: 18px; }
.cm-art-scene-1 .cm-art-shape-three { width: 62px; height: 92px; left: 66px; top: 0; transform: rotate(43deg); clip-path: polygon(50% 0, 100% 100%, 0 78%); }
.cm-art-scene-2 .cm-art-shape-one { width: 150px; height: 48px; right: -8px; top: 50px; border-radius: 50%; transform: rotate(-12deg); }
.cm-art-scene-2 .cm-art-shape-three { width: 72px; height: 72px; border-radius: 50%; left: 24px; top: 4px; }
.cm-art-scene-3 .cm-art-shape-one { width: 84px; height: 84px; right: 28px; top: 5px; border-radius: 12px; transform: rotate(45deg); }
.cm-art-scene-3 .cm-art-shape-three { width: 105px; height: 105px; left: 36px; top: -3px; border-radius: 50%; }
.cm-art-scene-4 .cm-art-shape-one { width: 70px; height: 105px; right: 28px; top: -2px; border-radius: 50% 50% 8% 8%; transform: rotate(32deg); }
.cm-art-scene-4 .cm-art-shape-three { width: 70px; height: 70px; left: 25px; top: 22px; transform: rotate(45deg); clip-path: polygon(50% 0,100% 50%,50% 100%,0 50%); }
.cm-art-scene-4 .cm-art-shape-two { transform: rotate(22deg); bottom: 34px; }
.cm-art-title-wrap {
    position: relative;
    z-index: 1;
    margin-top: auto;
    padding-top: 94px;
    color: #fff;
    text-shadow: 0 2px 12px rgba(0,0,0,.55);
}
.cm-art-kicker {
    color: rgba(255,255,255,.76);
    font-size: 8px;
    font-weight: 800;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin-bottom: 6px;
}
.cm-art-movie-title {
    color: #fff;
    font-size: 15px;
    font-weight: 900;
    line-height: 1.16;
    display: -webkit-box;
    -webkit-line-clamp: 3;
    -webkit-box-orient: vertical;
    overflow: hidden;
    overflow-wrap: anywhere;
}
.cm-art-footer {
    position: relative;
    z-index: 1;
    display: flex;
    justify-content: space-between;
    gap: 6px;
    color: rgba(255,255,255,.84);
    font-size: 8px;
    font-weight: 750;
    letter-spacing: .7px;
    text-transform: uppercase;
    margin-top: 9px;
}
.cm-art-disclaimer {
    color: #8FAFC7;
    font-size: 9px;
    line-height: 1.4;
    margin-top: 5px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD RECOMMENDATION SYSTEM
# --------------------------------------------------

@st.cache_resource
def load_recommendation_system():

    ensure_movielens_data()

    movies = recommender.load_movies()

    tfidf, tfidf_matrix = recommender.build_model(movies)

    return movies, tfidf, tfidf_matrix


@st.cache_resource
def load_collaborative_system():
    """Load ratings and build the user-based collaborative filtering model."""

    ensure_movielens_data()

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


def render_original_cinematic_gallery(
    movie_titles_to_show,
    heading="Original cinematic artwork",
    score_by_title=None,
    max_items=5,
):
    """Render locally generated, title-aware cinematic artwork cards.

    Artwork is original CSS composition, not an official movie poster.
    It is generated deterministically from each title and genre, requires no
    API key or network request, and keeps the ML recommendation results intact.
    """
    titles = []
    for item in movie_titles_to_show:
        title = str(item).strip()
        if title and title not in titles:
            titles.append(title)
        if len(titles) >= max_items:
            break

    if not titles:
        return

    st.markdown(
        f"<div class='cm-section-heading'>🎞️ {html.escape(heading)}</div>"
        "<div class='cm-section-caption'>"
        "Each movie gets an original, locally generated cinematic visual "
        "based on its title and genre. These are custom illustrations, "
        "not official movie posters or film artwork."
        "</div>",
        unsafe_allow_html=True,
    )

    card_columns = st.columns(len(titles), gap="small")

    for index, (column, movie_title) in enumerate(zip(card_columns, titles)):
        record = get_movie_record(movie_title) or {}
        year = str(record.get("year", ""))
        genres = str(record.get("genres", "Unknown"))
        genre_list = [genre for genre in genres.split("|") if genre]
        artwork_html = build_original_artwork_card(
            movie_title=movie_title,
            genres=genre_list,
            year=year,
            index=index + 1,
            match_score=(score_by_title or {}).get(movie_title),
        )

        with column:
            st.markdown(artwork_html, unsafe_allow_html=True)
            st.markdown(
                "<div class='cm-art-disclaimer'>Original CineMatch artwork · "
                "not an official poster</div>",
                unsafe_allow_html=True,
            )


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

            render_original_cinematic_gallery(
                personalized_results["title"].astype(str).tolist(),
                heading="Original cinematic artwork",
                max_items=5,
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

                render_original_cinematic_gallery(
                    hybrid_results["title"].astype(str).tolist(),
                    heading="Original cinematic artwork for your hybrid picks",
                    max_items=5,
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
# ==================================================
# CINEMATCH AI - PREMIUM HOME DASHBOARD
# ==================================================

# --------------------------------------------------
# TOP HEADER
# --------------------------------------------------

st.markdown(
    """
    <div class="cm-topline">
        <div class="cm-brand-mark">
            CINEMATCH AI / MOVIE DISCOVERY
        </div>
        <div class="cm-status-pill">
            ✦ MACHINE LEARNING POWERED
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# --------------------------------------------------
# CINEMATIC HERO
# --------------------------------------------------

st.markdown(
    """
    <div class="cm-hero">
        <div class="cm-hero-copy">
            <div class="cm-eyebrow">YOUR PERSONAL MOVIE DISCOVERY EXPERIENCE</div>
            <div class="cm-hero-title">Find your next<br><span>favourite story.</span></div>
            <div class="cm-hero-description">Discover movies you'll love with intelligent recommendations powered by content similarity and collaborative filtering.</div>
            <div class="cm-hero-tags"><span class="cm-hero-tag">✦ AI Recommendations</span><span class="cm-hero-tag">✦ Smart Discovery</span><span class="cm-hero-tag">✦ Personalized Picks</span></div>
        </div>
        <div class="cm-hero-visual">
            <div class="cm-orbit"></div>
            <div class="cm-art-poster cm-art-back"><small>CINEMATCH COLLECTION</small><strong>Explore<br>Stories</strong><span>DISCOVER SOMETHING NEW</span></div>
            <div class="cm-art-poster cm-art-middle"><small>AI POWERED</small><strong>Find Your<br>Next Match</strong><span>SMART RECOMMENDATIONS</span></div>
            <div class="cm-art-poster cm-art-front"><small>TONIGHT'S PICK</small><strong>Movie<br>Magic</strong><span>DISCOVER · MATCH · WATCH</span></div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# --------------------------------------------------
# LIBRARY STATISTICS
# --------------------------------------------------

try:
    favorite_total = len(collection_manager.get_favorites())
    collection_total = len(collection_manager.get_collection())
except Exception:
    favorite_total = 0
    collection_total = 0

stat_columns = st.columns(4, gap="small")

stat_data = [
    ("MOVIE LIBRARY", f"{len(movies):,}", "Movies to discover"),
    ("GENRES", f"{len(genre_options)}", "Explore your interests"),
    ("MY FAVOURITES", f"{favorite_total}", "Your saved favourites"),
    ("MY COLLECTION", f"{collection_total}", "Your personal movie list"),
]

for column, stat in zip(stat_columns, stat_data):
    with column:
        st.markdown(
            f"""
            <div class="cm-stat-card">
                <div class="cm-stat-label">{stat[0]}</div>
                <div class="cm-stat-value">{stat[1]}</div>
                <div class="cm-stat-foot">{stat[2]}</div>
            </div>
            """,
            unsafe_allow_html=True
        )


# --------------------------------------------------
# HOME PAGE LAYOUT
# --------------------------------------------------

st.markdown(
    """
    <div class="cm-section-heading">
        Start Your Movie Discovery
    </div>
    <div class="cm-section-caption">
        Choose a movie you already love and discover what to watch next.
    </div>
    """,
    unsafe_allow_html=True
)

main_col, category_col = st.columns(
    [0.72, 0.28],
    gap="large"
)


# ==================================================
# LEFT COLUMN - MOVIE DISCOVERY
# ==================================================

with main_col:

    # Movie selector and Surprise Me
    movie_select_col, surprise_col = st.columns(
        [0.76, 0.24],
        vertical_alignment="bottom"
    )

    with movie_select_col:
        selected_movie = st.selectbox(
            "Search or select a movie",
            movie_titles,
            key="home_movie_select"
        )

    with surprise_col:
        st.button(
            "🎲 Surprise Me",
            use_container_width=True,
            on_click=select_random_movie,
            key="premium_surprise_me"
        )

    # Add to Favourites and My Collection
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
                    "Movie added to Favourites and My Collection!"
                )
            elif result == "already_favorite":
                st.info("This movie is already in your Favourites.")
            elif result == "not_found":
                st.error("Movie not found in the library.")
            else:
                st.error("Unable to add this movie to Favourites.")

    with action_col2:
        if st.button(
            "＋ Add to My Collection",
            key="add_selected_to_collection",
            use_container_width=True
        ):
            result = save_movie_to_collection(
                selected_movie,
                make_favorite=False
            )

            if result == "collection_added":
                st.success("Movie added to My Collection!")
            elif result == "already_in_collection":
                st.info("This movie is already in My Collection.")
            elif result == "not_found":
                st.error("Movie not found in the library.")
            else:
                st.error("Unable to add this movie to My Collection.")

    # Selected movie details
    selected_details = movie_insights.get_movie_details(
        selected_movie,
        movies
    )

    if selected_details is not None:
        safe_selected_title = html.escape(selected_details["title"])
        safe_year = html.escape(selected_details["year"])
        safe_selected_genres = html.escape(
            " · ".join(selected_details["genres"])
            if selected_details["genres"]
            else "Genre information unavailable"
        )

        st.markdown(
            f"""
            <div class="cm-selected-panel">
                <div class="cm-selected-label">
                    YOUR SELECTED MOVIE
                </div>
                <div class="cm-selected-title">
                    {safe_selected_title}
                </div>
                <div style="color:#91AFC5;font-size:11px;margin-bottom:8px;">
                    Release year: {safe_year}
                    &nbsp; · &nbsp;
                    MovieLens ID: {selected_details['movie_id']}
                </div>
                <div>{safe_selected_genres}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # AI recommendation action
    st.markdown(
        """
        <div class="cm-section-heading">
            ✦ AI Recommended For You
        </div>
        <div class="cm-section-caption">
            Discover similar movies using TF-IDF and cosine similarity.
        </div>
        """,
        unsafe_allow_html=True
    )

    if st.button(
        "✨ Generate AI Recommendations",
        use_container_width=True,
        key="home_get_recommendations"
    ):
        try:
            with st.spinner(
                "CineMatch AI is finding movies that match your selection..."
            ):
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
                st.session_state.pop("last_recommendations", None)
                st.session_state.pop("last_recommended_movie", None)
            else:
                st.session_state["last_recommendations"] = recommendations
                st.session_state["last_recommended_movie"] = selected_movie

        except Exception:
            st.error(
                "Unable to generate recommendations. Please try again."
            )

    # Display recommendation cards
    if (
        "last_recommendations" in st.session_state
        and st.session_state.get("last_recommended_movie") == selected_movie
    ):
        recommendations = st.session_state["last_recommendations"]

        st.markdown(
            f"**Top matches for {html.escape(selected_movie)}**"
        )

        score_by_title = {
            str(row["title"]): float(row["similarity_score"])
            for _, row in recommendations.iterrows()
        }

        render_original_cinematic_gallery(
            recommendations["title"].astype(str).tolist(),
            heading="Original cinematic artwork",
            score_by_title=score_by_title,
            max_items=5,
        )

        st.caption(
            "Match percentages indicate content similarity, "
            "not movie ratings or guaranteed personal preferences."
        )

        # Explainable recommendations
        st.markdown(
            """
            <div class="cm-section-heading">💡 Why These Movies?</div>
            <div class="cm-section-caption">
                Understand which genres and text features connect these movies.
            </div>
            """,
            unsafe_allow_html=True
        )

        for _, row in recommendations.iterrows():
            recommendation_title = str(row["title"])

            with st.expander(
                f"Why is {recommendation_title} recommended?"
            ):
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
                        st.info("No explanation details are available.")
                        continue

                    shared_genres = explanation["shared_genres"]
                    matching_terms = explanation["matching_terms"]

                    st.markdown("**Shared genres**")
                    if shared_genres:
                        st.write(" · ".join(shared_genres))
                    else:
                        st.write(
                            "No shared genres found in the dataset metadata."
                        )

                    st.markdown("**Matching text features**")
                    if matching_terms:
                        st.write(" · ".join(matching_terms))
                    else:
                        st.write("No shared text features were found.")

                    st.caption(
                        "Matching terms are shared TF-IDF features from titles "
                        "and genres. They indicate text similarity, not plot "
                        "or story equivalence."
                    )

                except Exception:
                    st.warning(
                        "Could not generate the explanation for this movie."
                    )

    else:
        st.info(
            "Select a movie and click Generate AI Recommendations "
            "to discover your next favourite."
        )


# ==================================================
# RIGHT COLUMN - GENRE DISCOVERY
# ==================================================

with category_col:
    st.markdown(
        """
        <div class="cm-side-card">
            <div class="cm-side-title">Explore by Genre</div>
            <div class="cm-side-subtitle">
                Find a movie that fits your mood.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    selected_category = st.selectbox(
        "Choose a movie genre",
        genre_options,
        label_visibility="collapsed",
        key="home_category_select"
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
        <div class="cm-side-card">
            <div class="cm-selected-label">SELECTED GENRE</div>
            <div class="cm-side-title">
                {html.escape(selected_category)}
            </div>
            <div class="cm-side-subtitle">
                {len(category_movies):,} movies available
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("**Popular in this genre**")

    for _, movie in category_movies.head(6).iterrows():
        safe_title = html.escape(str(movie["title"]))
        safe_year = html.escape(str(movie["year"]))

        st.markdown(
            f"""
            <div class="cm-genre-row">
                <div>{safe_title}</div>
                <span>{safe_year}</span>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("---")

    st.markdown(
        f"""
        <div class="cm-side-card">
            <div class="cm-selected-label">
                YOUR DISCOVERY LIBRARY
            </div>
            <div style="color:#F0F9FF;font-size:30px;font-weight:850;">
                {len(movies):,}
            </div>
            <div class="cm-side-subtitle">
                Movies ready to explore with CineMatch AI.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown(
    """
    <div style="
        border-top:1px solid #1E3549;
        text-align:center;
        color:#7894AA;
        font-size:11px;
        padding:20px 10px 8px 10px;
        margin-top:30px;
    ">
        <strong style="color:#67E8F9;">CINEMATCH AI</strong>
        &nbsp; · &nbsp;
        Discover. Match. Watch.
        <br>
        Intelligent movie discovery powered by Python and Machine Learning.
        <br>
        Some movie-related images may be sourced from Wikimedia Commons; individual creators and licenses are credited beside each image.
        CineMatch AI is not affiliated with Wikimedia Commons or the depicted works.
    </div>
    """,
    unsafe_allow_html=True
)
