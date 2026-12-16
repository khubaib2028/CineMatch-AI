
# 🎬 CineMatch AI

**AI-Powered Movie Recommendation System**

*Discover. Match. Watch.*

CineMatch AI is a Python-based movie recommendation system designed to help users discover similar movies through content-based filtering and machine learning techniques.

The project is being developed step by step, from data exploration and preprocessing to building an intelligent recommendation engine and an interactive web application.

## 🚀 Project Overview

The goal of CineMatch AI is to help users discover movies through content-based and personalized recommendations.

Its content-based recommendation engine uses **TF-IDF Vectorization** and **Cosine Similarity** to identify movies with similar titles and genres. It also includes **User-Based Collaborative Filtering**, which uses rating patterns from similar MovieLens users to estimate a user's preferences, and a **Hybrid Recommendation System** that combines content similarity with collaborative predictions using adjustable weights.

The project focuses on the complete machine learning workflow, from raw data processing and feature engineering to recommendation modelling, evaluation, application development, testing, and deployment.

## 🛠️ Tech Stack

- **Programming Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Data Visualization:** Matplotlib, Seaborn
- **Web Application:** Streamlit
- **Database:** SQLite
- **Development Environment:** Jupyter Notebook, VS Code
- **Testing:** Python unittest
- **Version Control:** Git and GitHub

## 📂 Project Structure

```text
CineMatch-AI/
│
├── .streamlit/
│   └── config.toml
│
├── assets/
│
├── data/
│   └── README.txt
│
├── database/
│   └── cinematch.db          (Created locally)
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   └── 02_data_preprocessing.ipynb
│
├── app.py
├── recommender.py
├── collaborative_recommender.py
├── hybrid_recommender.py
├── movie_insights.py
├── collection_manager.py
├── evaluate_collaborative.py
├── evaluate_hybrid.py
├── hybrid_evaluation_results.csv
├── day15_model_comparison.csv
├── test_recommender.py
├── test_collaborative.py
├── test_hybrid.py
├── requirements.txt
├── README.md
└── .gitignore
```

**Note:** The MovieLens CSV dataset files and local SQLite database are excluded from this Git repository through `.gitignore`. The SQLite database is automatically created when the application initializes.

## 📊 Dataset

This project uses the **MovieLens Latest Small Dataset**, provided by GroupLens Research.

- **Dataset:** MovieLens Latest Small
- **Movies:** 9,742
- **Ratings:** 100,836
- **Users:** 610
- **Tag Applications:** 3,683

**Dataset Source:** [GroupLens – MovieLens Latest Datasets](https://grouplens.org/datasets/movielens/latest/)

### Dataset Setup

1. Download `ml-latest-small.zip` from the official GroupLens website.
2. Extract the ZIP file.
3. Copy the following CSV files into the project's `data/` directory:

   - `movies.csv`
   - `ratings.csv`
   - `tags.csv`
   - `links.csv`

The dataset files are excluded from GitHub to keep the repository lightweight. Users must download the dataset separately before running the notebooks or application.

## ✅ Current Progress

### Day 1 – Data Exploration and Analysis

- Set up a Python virtual environment.
- Installed and verified the required Python libraries.
- Downloaded and integrated the MovieLens dataset locally.
- Loaded and explored the movie dataset using Pandas.
- Checked missing values and duplicate records.
- Identified unique movie genres.
- Analyzed genre distribution.
- Visualized movie genre distribution.
- Loaded and explored the ratings dataset.
- Analyzed rating statistics and rating distribution.
- Identified the top 10 most-rated movies.
- Merged movie and rating information using `movieId`.

### Day 2 – Data Preprocessing and Feature Engineering

- Created the `02_data_preprocessing.ipynb` notebook.
- Loaded and inspected the MovieLens movie dataset.
- Extracted release years from movie titles using Regular Expressions.
- Identified 13 movies with missing or non-standard release year formats.
- Replaced missing release years with `Unknown`.
- Identified 34 movies with no listed genres.
- Replaced missing genre labels with `Unknown`.
- Cleaned genre text by replacing pipe (`|`) separators with spaces.
- Created a combined `movie_features` column using movie titles and genres.
- Removed release years from titles in the combined text features while preserving the original title column.
- Validated all 9,742 movie records.
- Confirmed zero missing and zero empty movie features.
- Prepared the `movie_text` data for TF-IDF Vectorization.

### Day 3 – TF-IDF Vectorization

- Imported `TfidfVectorizer` from Scikit-learn.
- Created the TF-IDF Vectorizer.
- Applied `fit_transform()` to convert movie text features into numerical TF-IDF vectors.
- Generated a TF-IDF matrix with **9,742 movies and 9,185 features**.
- Explored the vocabulary learned by the vectorizer.
- Identified **9,185 unique vocabulary tokens**.
- Analyzed individual TF-IDF scores using `Toy Story (1995)` as an example.
- Explored the importance of movie title and genre words through their TF-IDF scores.

### Day 4 – Cosine Similarity and Recommendation Engine

- Imported `cosine_similarity` from Scikit-learn.
- Calculated cosine similarity between movie TF-IDF vectors.
- Generated similarity scores for all 9,742 movies for a selected movie.
- Identified the top 5 most similar movies.
- Created a reusable `recommend_movies()` function.
- Tested movie recommendations using `Toy Story (1995)` and `Jumanji (1995)`.
- Implemented invalid movie input handling.
- Verified recommendation results using cosine similarity scores.

### Day 5 – Build Reusable Movie Recommendation Module

- Created and organized the `recommender.py` Python module.
- Imported the required Python and Scikit-learn libraries.
- Implemented the `load_movies()` function to load and preprocess movie data.
- Implemented the `build_model()` function to create the TF-IDF vectorizer and feature matrix.
- Implemented the `recommend_movies()` function to generate movie recommendations.
- Tested the recommendation module independently from the Jupyter Notebook.
- Successfully generated recommendations for `Toy Story (1995)` and `Jumanji (1995)`.
- Tested invalid movie input handling.
- Verified that the recommendation module returns the expected movie titles and similarity scores.

### Day 6 – Streamlit Web Application

- Created an interactive web application using Streamlit.
- Integrated the reusable `recommender.py` module with `app.py`.
- Implemented model loading and caching using `st.cache_resource`.
- Loaded the MovieLens dataset and TF-IDF recommendation model.
- Displayed the total number of available movies (9,742).
- Created an alphabetical movie selection dropdown.
- Set `Toy Story (1995)` as the default selected movie.
- Implemented a Get Recommendations button.
- Displayed the top 5 recommended movies with their similarity scores.
- Improved recommendation table formatting and column labels.
- Formatted similarity scores to four decimal places.
- Added an explanation clarifying that similarity scores are not movie ratings.
- Successfully tested recommendations using `Toy Story (1995)` and `Jumanji (1995)`.
- Verified the application locally at `http://localhost:8501`.

### Day 7 – Testing, Validation and Error Handling

- Created `test_recommender.py` for automated testing.
- Used Python's built-in `unittest` framework.
- Implemented **13 automated test cases** for the recommendation system.
- Tested the movie dataset count (9,742 records).
- Verified that movie features contain no missing values.
- Tested the recommendation count and verified that the selected movie is excluded from recommendations.
- Verified that similarity scores are returned in descending order.
- Tested invalid, empty, whitespace-only, and `None` movie title inputs.
- Validated `top_n` inputs, including zero, negative, non-integer, and Boolean values.
- Improved input validation in the `recommend_movies()` function.
- Added error handling for missing datasets and recommendation system loading failures.
- Added error handling for recommendation generation in the Streamlit application.
- Tested the application using `Toy Story (1995)` and `Jumanji (1995)`.
- Successfully passed all **13 automated tests**.

### Day 8 – Premium Dashboard UI Redesign

- Redesigned the Streamlit application with a premium dark-themed movie discovery dashboard.
- Created a custom Streamlit theme using `.streamlit/config.toml`.
- Applied a dark navy background with cyan and turquoise accent colors.
- Implemented a modern left sidebar navigation.
- Added Home, Explore, Favourites, Genres, and My Collection navigation sections.
- Redesigned the main dashboard header with CineMatch AI branding.
- Fixed welcome header text clipping and spacing issues.
- Created a featured movie discovery hero banner.
- Added a movie selection dropdown.
- Implemented a right-side Categories panel with genre selection.
- Displayed genre-based movie collections.
- Redesigned the recommendation section with five individual movie cards.
- Added gradient-based placeholder poster designs.
- Displayed similarity match percentages on recommendation cards.
- Improved the Get Recommendations button with bold text, better contrast, and hover effects.
- Improved the overall layout, spacing, and user experience.
- Preserved the existing TF-IDF and Cosine Similarity recommendation engine.
- Successfully tested recommendations using `Toy Story (1995)`.
- Verified that all **13 automated tests passed**.
- Successfully pushed the redesigned dashboard to GitHub.

### Day 9 – Movie Discovery, Search and Surprise Me

- Implemented a dedicated Explore Movies page.
- Added movie title search functionality.
- Implemented genre-based movie filtering.
- Added release year filtering.
- Enabled combined title search, genre, and release year filters.
- Displayed filtered movie results with titles, release years, and genres.
- Added a Movies Found counter to display matching results.
- Tested movie search using `Toy Story`.
- Successfully tested the Comedy genre filter.
- Successfully tested the 1995 release year filter.
- Verified combined filters using `Toy Story`, Comedy, and 1995.
- Implemented the **Surprise Me** feature using Python's built-in `random` module.
- Added random movie selection from the MovieLens dataset.
- Integrated random movie selection with the Home page movie dropdown.
- Added automatic clearing of previous recommendations when a random movie is selected.
- Successfully generated five movie recommendations for randomly selected movies.
- Tested the feature using `Macbeth (1971)` and `Hitman: Agent 47 (2015)`.
- Verified that the recommendation system successfully generates five similar movies after random selection.
- Ran all **13 automated tests** successfully.
- Successfully pushed the Explore and Surprise Me features to GitHub.

**Additional Update – TMDb API Permission Clarification**

- Created a support discussion in the TMDb API Support forum.
- Requested clarification about using TMDb posters, backdrops, and metadata in a non-commercial machine learning movie recommendation project.
- TMDb API integration is currently pending clarification from the support team.

### Day 10 – Favourites, My Collection and SQLite Database

- Created a reusable `collection_manager.py` Python module.
- Integrated SQLite database storage for managing personal movie collections.
- Automatically initialized the local SQLite database.
- Created the `movie_collection` table with movie ID, title, genres, release year, favourite status, and added date.
- Implemented the `add_movie()` function to save movies.
- Implemented the `get_collection()` function to retrieve saved movies.
- Implemented the `get_favorites()` function to retrieve favourite movies.
- Implemented the `get_movie()` function to check saved movie details.
- Implemented the `set_favorite()` function to update favourite status.
- Implemented the `remove_movie()` function to delete movies from the collection.
- Added duplicate movie protection using the movie ID as the primary key.
- Integrated the Add to Favourites button into the Home dashboard.
- Added the Add to My Collection functionality.
- Developed the Favourites page to display and manage favourite movies.
- Developed the My Collection page to display saved movies.
- Added Remove Favourite and Remove Movie actions.
- Implemented persistent SQLite storage.
- Verified that saved movies remain available after restarting the Streamlit application.
- Tested adding, favouriting, unfavouriting, and removing movies.
- Verified that favourite and collection counts update correctly.
- Verified that movies can exist in My Collection without being marked as favourites.
- Updated `.gitignore` to exclude local SQLite database files and Streamlit secrets.
- Successfully passed all **13 existing automated recommendation tests**.
- Successfully pushed the Day 10 implementation to GitHub.

### Day 11 – Movie Details and Explainable Recommendations

- Created a reusable `movie_insights.py` module for movie metadata and recommendation explanations.
- Implemented `get_movie_details()` to retrieve a movie's MovieLens ID, title, release year, and genres.
- Implemented `explain_recommendation()` to compare a selected movie with each recommended movie.
- Identified shared genres between the selected movie and recommended movies.
- Extracted shared TF-IDF vocabulary terms and ranked them by their combined TF-IDF weights.
- Integrated the Movie Details section into the Home dashboard.
- Displayed the selected movie's release year, genres, and MovieLens movie ID.
- Added a **Why These Movies?** section with an expandable explanation for each recommendation.
- Displayed shared genres and matching text features for each recommended movie.
- Clarified that matching TF-IDF terms indicate text similarity, not plot or story equivalence.
- Successfully tested the feature using `Toy Story (1995)` and `Toy Story 2 (1999)`.
- Verified the five recommendation cards and their content similarity scores in the Streamlit application.
- Preserved the existing Home, Explore, Favourites, Genres, and My Collection features.

### Day 12 – TF-IDF Tokenization and Recommendation Improvements

- Evaluated baseline recommendations using `Toy Story (1995)`, `Jumanji (1995)`, and `Matrix, The (1999)`.
- Investigated the misleading 100% similarity between `Toy Story (1995)` and `Toy Story 2 (1999)`.
- Identified that Scikit-learn's default TF-IDF token pattern ignored single-character sequel numbers such as `2` and `3`.
- Updated `TfidfVectorizer` with the refined token pattern `r"(?u)\b(?:\w{2,}|[0-9])\b"`.
- Preserved single-digit numeric tokens while excluding standalone single-character letters.
- Verified that `Toy Story 2 (1999)` includes the token `2` in its TF-IDF representation.
- Reduced the similarity between `Toy Story (1995)` and `Toy Story 2 (1999)` from **100.00% to 92.93%**.
- Reduced the similarity between `Toy Story (1995)` and `Toy Story 3 (2010)` from approximately **92.58% to 85.09%**.
- Re-evaluated the top five recommendations for Toy Story, Jumanji, and Matrix using the refined tokenizer.
- Confirmed that the Jumanji and Matrix recommendation results remained unchanged in the final comparison.
- Generated a TF-IDF vocabulary of **9,195 features** with the refined tokenizer.
- Successfully passed all **13 existing automated recommendation tests**.

### Day 13 – Personalized Recommendations with Collaborative Filtering

- Explored the MovieLens `ratings.csv` dataset containing **100,836 ratings**, **610 users**, and **9,724 rated movies**.
- Examined rating distribution, ratings per user, and missing values; the inspected ratings data contained no missing values.
- Built a User–Movie Rating Matrix with **610 users and 9,724 movies**.
- Measured the matrix density at **1.70%** and sparsity at **98.30%**.
- Implemented user-based collaborative filtering using mean-centered ratings and cosine similarity between users.
- Identified similar users for a target MovieLens user and used their rating deviations to estimate ratings for movies the target user had not rated.
- Added a minimum-support threshold and a regularization factor to reduce the influence of weakly supported predictions.
- Compared minimum-support thresholds of 2, 3, 5, and 10 users. The threshold of 5 was selected as an initial balance between prediction error and coverage.
- Evaluated the model using an 80:20 train-test split: **80,668 training ratings** and **20,168 test ratings**.
- At minimum support 5, generated **6,437 predictions** with **31.92% coverage**, MAE **0.6306**, and RMSE **0.8143**.
- Compared results against a user-average baseline on the same successfully predicted test cases: baseline MAE **0.7330** and RMSE **0.9201**.
- Created the reusable `collaborative_recommender.py` module with `build_collaborative_model()` and `recommend_for_user()`.
- Created `evaluate_collaborative.py` to evaluate prediction accuracy and compare support thresholds.
- Created `test_collaborative.py` with **18 automated test cases** covering matrix shape, similarity properties, recommendation output, support filtering, rating bounds, and input validation.
- Investigated a zero-vector edge case for User 53. Updated the similarity diagonal test to account for undefined cosine similarity on zero vectors.
- Successfully passed all **18 collaborative filtering tests** and all **31 combined content-based and collaborative filtering tests**.
- Integrated a new **For You** page into the Streamlit dashboard with MovieLens User ID selection, similar-user count, minimum support, recommendation count, predicted ratings, and supporting-user counts.
- Tested personalized recommendations for User 1 and User 2 and verified that the generated recommendation lists differ according to their rating histories.

### Day 14 – Hybrid Recommendation System

- Implemented a hybrid recommendation engine combining content-based filtering and user-based collaborative filtering.
- Created the reusable `hybrid_recommender.py` module.
- Combined TF-IDF cosine similarity with normalized collaborative predicted ratings.
- Implemented configurable content and collaborative weights using a weighted hybrid score.
- Used a 0–1 normalized collaborative score derived from the predicted rating range of 0.5–5.0.
- Added candidate matching, duplicate handling, exclusion of the selected movie, and exclusion of movies already rated by the target user.
- Created `test_hybrid.py` with **19 automated test cases** covering score calculations, score ranges, ranking order, duplicate handling, rated-movie exclusion, weight boundaries, and input validation.
- Created `evaluate_hybrid.py` to compare five content/collaborative weight combinations using a per-user 80:20 train-test split.
- Evaluated **600 eligible users** using Precision@10, Recall@10, NDCG@10, and user coverage, with ratings of 4.0 or higher treated as relevant.
- Saved the evaluation results to `hybrid_evaluation_results.csv`.
- The tested collaborative-only combination (0% content / 100% collaborative) achieved the highest NDCG@10 of **0.1975** and Precision@10 of **0.1548**.
- The 25% content / 75% collaborative combination achieved the highest Recall@10 among the tested combinations at **0.1351**, with NDCG@10 of **0.1971**.
- Selected **25% content / 75% collaborative** as the initial configurable Hybrid page default, while retaining collaborative-only as the best NDCG@10 result in this experiment.
- Integrated a new **Hybrid** page into the Streamlit dashboard with movie selection, MovieLens User ID, adjustable content weight, minimum support, similar-user count, and recommendation count.
- Displayed content similarity, predicted rating, collaborative score, similar-user support, and final hybrid score in the results table.
- Verified the Hybrid page locally using `Toy Story (1995)` and MovieLens User 1; successfully generated 10 recommendations.
- Re-ran the content-based, collaborative, and hybrid test suites after integration: **50/50 automated tests passed**.

**Evaluation note:** The evaluation currently ranks the intersection of content-based and collaborative candidate lists. Therefore, the 100% content-weight setting is not a standalone content-only benchmark. The results should be interpreted within this candidate-generation setup, and the small NDCG@10 difference between collaborative-only and 25%/75% should not be treated as proof that the hybrid model is statistically better.

### Day 15 – Independent Evaluation and Hybrid Scoring Improvements

- Reworked hybrid candidate ranking to use **independent candidate generation** for Content-Based and Collaborative Filtering models, then combine their candidate lists using a union for hybrid recommendations.
- Replaced the previous fallback that assigned a user's average rating to candidates without collaborative predictions. Missing collaborative predictions now remain unavailable instead of being treated as genuine model estimates.
- Implemented **available-signal weighted scoring**. Each candidate is scored using only the recommendation signals available for that movie:
  - When both signals are available, the configured content and collaborative weights are applied and normalized.
  - When only content similarity is available, the content score is used.
  - When only a collaborative prediction is available, the normalized collaborative score is used.
- Updated `test_hybrid.py` to validate missing collaborative scores and available-signal score calculations.
- Successfully passed all **19 hybrid recommender tests** and all **50 project tests** using `python -m unittest discover -v`.
- Updated `evaluate_hybrid.py` to use the same available-signal scoring method as `hybrid_recommender.py`.
- Evaluated the MovieLens Latest Small dataset using a per-user **80:20 train-test split** with **80,419 training ratings** and **20,417 testing ratings**.
- Evaluated **600 eligible users**. Ratings of **4.0 or higher** were treated as relevant, and the ranking cutoff was **10 recommendations**.
- Compared Content-Based, Collaborative Filtering, and three hybrid weight combinations using Precision@10, Recall@10, NDCG@10, User Coverage, and Catalog Coverage.
- Saved the updated results to `day15_model_comparison.csv`, keeping the Day 14 results file `hybrid_evaluation_results.csv` separate.

#### Day 15 – Independent Model Comparison Results

| Model | Precision@10 | Recall@10 | NDCG@10 | User Coverage (%) | Catalog Coverage (%) |
|---|---:|---:|---:|---:|---:|
| Collaborative Filtering | **0.1548** | **0.1339** | **0.1975** | 99.8333 | 3.7569 |
| Hybrid (25% Content / 75% Collaborative) | 0.1480 | 0.1289 | 0.1814 | 100.0000 | 8.3042 |
| Hybrid (50% Content / 50% Collaborative) | 0.1110 | 0.1022 | 0.1243 | 100.0000 | 15.7155 |
| Hybrid (75% Content / 25% Collaborative) | 0.0443 | 0.0447 | 0.0493 | 100.0000 | 23.9068 |
| Content-Based | 0.0068 | 0.0071 | 0.0107 | 100.0000 | 24.7075 |

- **Collaborative Filtering** achieved the highest ranking quality in this experiment, with NDCG@10 of **0.1975**, Precision@10 of **0.1548**, and Recall@10 of **0.1339**.
- **Hybrid (25% Content / 75% Collaborative)** achieved NDCG@10 of **0.1814** while increasing catalog coverage from **3.7569%** for Collaborative Filtering to **8.3042%**.
- Increasing the content weight increased catalog coverage in this experiment, but reduced Precision@10, Recall@10, and NDCG@10.
- The results indicate a ranking-quality versus catalog-coverage trade-off. Collaborative Filtering is the best-ranking baseline in this evaluation, while Hybrid 25/75 provides broader catalog discovery with a relatively small reduction in NDCG@10.

**Evaluation methodology note:** Day 14 used an intersection of Content-Based and Collaborative Filtering candidates, while Day 15 uses independent base candidate lists and a union for hybrid ranking. Therefore, Day 14 and Day 15 metrics are based on different candidate-generation methods and should not be compared as though they came from the same experiment. Day 15 is the updated independent model comparison. The results are from one deterministic train-test split and do not establish statistical significance.

## 🔜 Upcoming Development

### TMDb API Integration

- Proceed with TMDb API integration after receiving usage clarification.
- Retrieve movie posters and backdrops using an approved image source.
- Fetch additional movie information.
- Securely manage API credentials if an external API is approved.
- Replace gradient placeholder designs with approved movie artwork.

### Future Development

- Investigate improvements to content-based ranking and evaluate the effect on hybrid recommendation quality.
- Explore additional offline ranking experiments and validation splits.
- Review and polish the Streamlit Hybrid page using the updated available-signal scoring behavior.
- Improve application performance and user experience.
- Implement final testing and deployment.
- Explore user authentication and individual collection management for deployment.

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/khubaib2028/CineMatch-AI.git
cd CineMatch-AI
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Virtual Environment

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Download the Dataset

Download the MovieLens Latest Small Dataset from the official GroupLens website and extract its CSV files into the `data/` directory.

### 6. Run the Application

```bash
python -m streamlit run app.py
```

Open the local application in your browser:

```text
http://localhost:8501
```

### 7. Run Automated Tests

To run the content-based recommendation tests:

```bash
python -m unittest test_recommender.py -v
```

To run the collaborative filtering tests:

```bash
python -m unittest test_collaborative.py -v
```

To run both test suites together:

```bash
python -m unittest test_recommender.py test_collaborative.py -v
```

To evaluate collaborative filtering performance:

```bash
python evaluate_collaborative.py
```

To evaluate hybrid recommendation weights:

```bash
python evaluate_hybrid.py
```

To run all recommendation test suites:

```bash
python -m unittest discover -v
```

The current project test suite contains 50 tests across the content-based, collaborative, and hybrid recommendation modules.

## 🎯 Project Goals

- Build an end-to-end movie recommendation system.
- Understand content-based filtering.
- Apply NLP and text vectorization techniques.
- Implement similarity-based recommendations.
- Develop an interactive application using Streamlit.
- Build movie search and filtering functionality.
- Implement random movie discovery.
- Create a persistent personal movie collection.
- Develop favourites and watchlist management.
- Explain content-based recommendations using shared genres and TF-IDF text features.
- Generate personalized recommendations using user-based collaborative filtering.
- Combine content-based and collaborative signals using a weighted hybrid recommendation model.
- Evaluate prediction accuracy and ranking quality using MAE, RMSE, Precision@K, Recall@K, NDCG@K, and coverage.
- Integrate movie metadata and artwork from an approved source.
- Build a personalized movie discovery experience.
- Deploy the project and make it accessible online.

## 👨‍💻 Author

**Khubaib Alam**

- **GitHub:** [khubaib2028](https://github.com/khubaib2028)
- **LinkedIn:** [Khubaib Alam](https://www.linkedin.com/in/khubaib454/)

---

*This project is currently under development as a learning and portfolio project.*
