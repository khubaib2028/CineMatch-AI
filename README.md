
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
│
├── content_recommender_v2.py
├── content_recommender_v3.py
├── content_recommender_v4.py
├── content_recommender_v5.py
├── content_recommender_v6.py
│
├── test_content_v2.py
├── test_content_v3.py
├── test_content_v4.py
├── test_content_v5.py
├── test_content_v6.py
│
├── evaluate_content_v2.py
├── evaluate_content_v3.py
├── evaluate_content_v3_validation.py
├── evaluate_content_v3_multisplit.py
├── evaluate_content_v3_paired.py
├── evaluate_content_v4_multisplit.py
├── evaluate_content_v5_multisplit.py
├── evaluate_content_v6_multisplit.py
├── evaluate_v3_vs_v6_paired.py
│
├── day16_content_comparison.csv
├── day16_content_weight_comparison.csv
├── day16_title_genre_comparison.csv
├── day16_content_v3_validation.csv
├── day16_content_v3_multisplit.csv
├── day16_content_v3_multisplit_summary.csv
├── day16_content_v3_paired_split_results.csv
├── day16_content_v3_paired_user_results.csv
├── day16_content_v3_bootstrap_summary.csv
├── day16_content_v4_multisplit.csv
├── day16_content_v4_summary.csv
├── day16_content_v5_multisplit.csv
├── day16_content_v5_summary.csv
├── day16_content_v6_multisplit.csv
├── day16_content_v6_summary.csv
├── day16_v3_v6_paired_split_results.csv
├── day16_v3_v6_paired_user_results.csv
├── day16_v3_v6_bootstrap_summary.csv
│
├── hybrid_recommender_v3.py
├── evaluate_hybrid_v3.py
├── test_hybrid_v3.py
├── diagnose_day17_hybrid.py
├── evaluate_hybrid_v3_shortlist.py
├── hybrid_rank_fusion.py
├── evaluate_day17_rank_fusion.py
├── test_hybrid_rank_fusion.py
├── evaluate_day17_multisplit.py
│
├── day17_hybrid_v3_comparison.csv
├── day17_hybrid_paired_user_metrics.csv
├── day17_hybrid_bootstrap_summary.csv
├── day17_hybrid_overlap_summary.csv
├── day17_content_score_diagnostics.csv
├── day17_candidate_signal_diagnostics.csv
├── day17_hybrid_final_score_diagnostics.csv
├── day17_shortlist_comparison.csv
├── day17_shortlist_user_metrics.csv
├── day17_shortlist_candidate_diagnostics.csv
├── day17_rank_fusion_comparison.csv
├── day17_rank_fusion_paired_users.csv
├── day17_rank_fusion_bootstrap.csv
├── day17_rank_fusion_overlap.csv
├── day17_multisplit_split_results.csv
├── day17_multisplit_model_summary.csv
├── day17_multisplit_paired_user_metrics.csv
├── day17_multisplit_bootstrap_summary.csv
├── day17_multisplit_candidate_diagnostics.csv
│
├── content_user_profile.py
├── evaluate_day18_user_profile.py
├── test_content_user_profile.py
│
├── day18_user_profile_comparison.csv
├── day18_user_profile_user_metrics.csv
├── day18_user_profile_bootstrap.csv
├── day18_user_profile_seed_diagnostics.csv
│
├── evaluate_day19_multisplit.py
├── test_day19_multisplit.py
│
├── day19_multisplit_split_results.csv
├── day19_multisplit_model_summary.csv
├── day19_multisplit_user_metrics.csv
├── day19_multisplit_bootstrap_summary.csv
├── day19_seed_diagnostics.csv
│
├── evaluate_day20_seed_sensitivity.py
├── test_day20_seed_sensitivity.py
│
├── day20_seed_sensitivity_summary.csv
├── day20_seed_sensitivity_user_metrics.csv
├── day20_seed_sensitivity_bootstrap.csv
├── day20_seed_sensitivity_seed_diagnostics.csv
│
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

### Day 16 – Content-Based Recommendation Experiments and Evaluation

- Investigated the existing content-based recommendation pipeline, which uses movie title and genre text, TF-IDF vectorization, and cosine similarity.
- Analysed the MovieLens `tags.csv` file: **3,683 tag records** covered **1,572 movies (16.14% of the 9,742-movie catalogue)** before cleaning.
- Examined tag distribution: an average of **2.34 tag records per tagged movie**, a median of **1**, and a maximum of **181** tags for one movie. Identified **104 duplicate movie-tag records**.
- Built an experimental tag-enhanced model, `content_recommender_v2.py`, using separate metadata and tag TF-IDF features. Removed duplicate movie-tag pairs and the non-descriptive `in netflix queue` tag. After cleaning, **1,463 movies** had usable tags and the tag vocabulary contained **1,743 features**.
- Compared the original content baseline with the tag-enhanced V2 model on a per-user 80:20 split of **600 eligible users**. At 30% tag weight, V2 achieved Precision@10 **0.0072**, Recall@10 **0.0076**, and NDCG@10 **0.0106**, compared with baseline values of **0.0068**, **0.0071**, and **0.0107**, respectively.
- Tested tag weights of 10%, 20%, 30%, 40%, and 50%. The original baseline retained the highest NDCG@10 (**0.0107**); the 30% tag setting achieved the highest Recall@10 (**0.0076**), while 40% and 50% achieved the highest Precision@10 (**0.0073**). The tag-enhanced model was therefore retained as an experiment rather than integrated into the application.
- Developed `content_recommender_v3.py`, which builds separate title and genre TF-IDF matrices and combines their cosine similarities using configurable weights.
- Compared title/genre weights of 100/0, 90/10, 80/20, 70/30, 60/40, 50/50, and 30/70 on the initial split (random state 42). V3 at **50% title / 50% genre** achieved NDCG@10 **0.0112**, compared with **0.0107** for the original baseline on that split.
- Performed a separate validation using random state 2026. On this split, the original baseline achieved NDCG@10 **0.0112**, while V3 50/50 achieved **0.0104**. This showed that the initial single-split improvement did not reproduce on every split.
- Ran a five-split comparison using random states **42, 2026, 7, 21, and 100**, with the same per-user 80:20 split procedure, relevance threshold of 4.0, and ranking cutoff of 10. Across the five split-level results, V3 50/50 achieved mean Precision@10 **0.0074**, Recall@10 **0.0073**, and NDCG@10 **0.0115** (NDCG standard deviation **0.0012**). The original baseline achieved **0.0067**, **0.0069**, and **0.0105** (NDCG standard deviation **0.0013**), respectively.
- Conducted a paired user-level bootstrap comparison between the original baseline and V3 across the five splits. The analysis aggregated each user's paired observations across the splits in which that user was evaluated, resulting in **609 users** and **10,000 bootstrap iterations**. Mean user-level NDCG@10 was **0.010585** for the baseline and **0.011605** for V3. The V3-minus-baseline mean difference was **0.001019**, with a 95% bootstrap confidence interval of **(-0.000111, 0.002189)**. Since the interval includes zero, the result is **inconclusive** and does not establish a statistically significant improvement.
- Developed `content_recommender_v4.py` to compare title cosine similarity with binary genre Jaccard similarity. Across the same five random states, V4 achieved mean NDCG@10 **0.0106**, below V3's **0.0115**. V4 was not selected.
- Developed `content_recommender_v5.py` to test title TF-IDF with unigrams and bigrams, while retaining genre cosine similarity. The title vocabulary increased to **25,441 features**. Across five splits, V5 achieved mean NDCG@10 **0.0106**, below V3's **0.0115**. The bigram experiment was not selected for integration.
- Developed `content_recommender_v6.py` to test character-level title TF-IDF using character n-grams of length 3–5, combined with genre cosine similarity. The character vocabulary contained **64,513 features**. Across five splits, V6 achieved mean NDCG@10 **0.0109**, below V3's **0.0115**, but increased mean catalog coverage to **32.30%**, compared with **26.02%** for V3.
- Conducted a paired user-level bootstrap comparison between V3 and V6 across the same five random states. For **609 users** and **10,000 bootstrap iterations**, mean user-level NDCG@10 was **0.011605** for V3 and **0.011007** for V6. The V3-minus-V6 difference was **0.000598**, with a 95% bootstrap confidence interval of **(-0.000164, 0.001361)**. The interval includes zero, so this comparison is also **inconclusive**.
- In the V3-versus-V6 paired user summary, V3 had higher average NDCG for **81 users**, V6 had higher average NDCG for **47 users**, and **481 users** had equal average NDCG across their evaluated splits.
- Preserved the existing `recommender.py`, `app.py`, and `hybrid_recommender.py` as the production application components. V2–V6 remain separate experimental modules; no Day 16 content model has been integrated into the main application.

#### Day 16 – Five-Split Content Model Comparison

The following table reports the mean of the five split-level metrics. Standard deviation is shown for NDCG@10.

| Model | Precision@10 Mean | Recall@10 Mean | NDCG@10 Mean | NDCG@10 Std | Catalog Coverage (%) Mean |
|---|---:|---:|---:|---:|---:|
| Original Content Baseline | 0.0067 | 0.0069 | 0.0105 | 0.0013 | 24.9723 |
| V3 – Word TF-IDF + Genre Cosine | **0.0074** | **0.0073** | **0.0115** | 0.0012 | 26.0234 |
| V4 – Word TF-IDF + Genre Jaccard | 0.0072 | 0.0070 | 0.0106 | 0.0011 | 25.0565 |
| V5 – Unigrams/Bigrams + Genre Cosine | 0.0068 | 0.0070 | 0.0106 | **0.0009** | 25.0072 |
| V6 – Character TF-IDF + Genre Cosine | 0.0066 | 0.0068 | 0.0109 | 0.0013 | **32.3034** |

**Day 16 evaluation notes:**

- V3 produced the highest mean Precision@10, Recall@10, and NDCG@10 among the tested content models in the five-split comparison. Its mean NDCG@10 was approximately **9.5% higher** than the original baseline's five-split mean.
- V6 produced the highest catalog coverage, illustrating a ranking-quality versus catalogue-diversity trade-off.
- The paired bootstrap confidence intervals for V3 versus the original baseline and V3 versus V6 both included zero. The observed mean differences are therefore not statistically conclusive under these user-cluster bootstrap analyses.
- The five random states are repeated holdout splits of the same MovieLens dataset, not five independent datasets. The bootstrap resamples users while keeping each user's repeated split observations together; its inference is conditional on the selected splits and this dataset.
- These experiments use MovieLens movie metadata to build content features and held-out user ratings to evaluate recommendation relevance. They are offline experiments and do not establish real-world user satisfaction or generalization to other datasets.
- **Model decision:** retain the original content recommender in the production application. Keep V3 as the leading experimental candidate for further testing. Do not change the production hybrid weights based on these content-only experiments.

### Day 17 – Hybrid Recommendation Experiments and Validation

- Created a separate experimental `hybrid_recommender_v3.py` module to combine the Day 16 V3 title/genre content model with user-based collaborative filtering. The production `hybrid_recommender.py`, `recommender.py`, and `app.py` were not modified.
- Implemented candidate-union ranking and available-signal weighted scoring. Missing collaborative predictions remain unavailable rather than being replaced with artificial user-average estimates.
- Used the Day 16 V3 configuration of **50% title TF-IDF / 50% genre TF-IDF** for the initial V3 hybrid experiments.
- Created `test_hybrid_v3.py` with **11 focused automated tests** covering weighted scoring, candidate union, missing signals, selected/already-rated movie exclusions, endpoint weights, sorting, duplicate handling, and input validation. All 11 tests passed.
- Created `evaluate_hybrid_v3.py` to compare the original content model, V3 content model, collaborative filtering, and original/V3 hybrid weight combinations on the same per-user 80:20 split.
- Evaluated **600 eligible users** using random state **42**, with **80,419 training ratings**, **20,417 test ratings**, relevance threshold **4.0**, and ranking cutoff **10 recommendations**.
- The initial full-catalogue experiment produced the following results:

#### Day 17 – Initial Full-Catalogue Hybrid Comparison

| Model | Precision@10 | Recall@10 | NDCG@10 | Catalog Coverage (%) |
|---|---:|---:|---:|---:|
| Collaborative Filtering | **0.1548** | **0.1339** | **0.1975** | 3.7569 |
| Original Hybrid (25% / 75%) | 0.1480 | 0.1289 | 0.1814 | 8.3042 |
| V3 Hybrid (25% / 75%) | 0.1230 | 0.1137 | 0.1517 | 13.2416 |
| Original Hybrid (50% / 50%) | 0.1110 | 0.1022 | 0.1243 | 15.7155 |
| V3 Hybrid (50% / 50%) | 0.0645 | 0.0553 | 0.0822 | 22.4184 |
| Original Hybrid (75% / 25%) | 0.0443 | 0.0447 | 0.0493 | 23.9068 |
| V3 Hybrid (75% / 25%) | 0.0258 | 0.0216 | 0.0355 | 26.8220 |
| V3 Content-Based (50% title / 50% genre) | 0.0070 | 0.0056 | 0.0112 | 26.4627 |
| Original Content-Based | 0.0068 | 0.0071 | 0.0107 | 24.7075 |

- The diagnostic script `diagnose_day17_hybrid.py` investigated content-score distributions, candidate overlap, paired per-user performance, and user-cluster bootstrap intervals using **10,000 iterations**.
- The full-catalogue diagnostic revealed that requesting nearly all movies as content candidates caused every collaborative candidate to overlap with the content list. On average, the original content list contained **9,603.28** candidates and the collaborative list contained **87.69** candidates; there were **0 collaborative-only candidates**. This meant the intended union was not functioning as a meaningful shortlist union.
- The diagnostic also showed different raw score distributions. Across all candidates, mean content similarity was **0.02510** for the original model and **0.09626** for V3. Among each model's top 10 content candidates, the mean scores were **0.35731** and **0.53409**, respectively. This motivated a controlled candidate-shortlist experiment rather than immediate production changes.
- Created `evaluate_hybrid_v3_shortlist.py` to compare actual Top-100, Top-250, Top-500, and Top-1,000 content shortlists, each combined with the same collaborative candidate list for a given user.
- At the **Top-100** shortlist, the original hybrid achieved NDCG@10 **0.1895**, while V3 hybrid achieved **0.1882**. Collaborative Filtering remained highest at **0.1975**. The V3 hybrid had higher catalog coverage (**6.3847%**) than the original hybrid (**5.2967%**).
- The candidate diagnostics confirmed that the shortlist produced a real union. At Top-100, the original configuration averaged **98.08 content-only**, **85.76 collaborative-only**, and **1.92 shared** candidates per user. V3 averaged **98.33 content-only**, **86.02 collaborative-only**, and **1.67 shared** candidates.
- Tested raw-score fusion against percentile-rank fusion using `hybrid_rank_fusion.py`, `evaluate_day17_rank_fusion.py`, and `test_hybrid_rank_fusion.py`. The evaluation used Top-100 content shortlists, the same collaborative candidates, and content weights of 25%, 50%, and 75%.
- Raw-score fusion retained stronger ranking results than percentile-rank fusion. At Top-100, raw Original Hybrid achieved NDCG@10 **0.1895** and raw V3 Hybrid achieved **0.1882**. Percentile-rank fusion achieved NDCG@10 **0.1179** for Original and **0.1378** for V3 at the 25% / 75% setting. Percentile fusion increased catalog coverage but substantially reduced ranking quality in this setup, so it was not selected.
- For raw-score fusion, paired bootstrap comparisons of V3 minus Original Hybrid had NDCG@10 differences of **-0.00122**, **-0.00159**, and **-0.00159** at 25%, 50%, and 75% content weights. Their respective 95% confidence intervals included zero, so these single-split comparisons were inconclusive.
- Created `evaluate_day17_multisplit.py` to validate the Top-100 raw-score 25% content / 75% collaborative configuration over five random states: **42, 2026, 7, 21, and 100**. Both hybrid models used the same user, seed-movie, and collaborative candidate setup within each split.
- The five-split experiment evaluated **600, 600, 600, 604, and 602 users**, respectively. The paired user-cluster bootstrap aggregated repeated observations across the splits for **609 users** and used **10,000 iterations**.

#### Day 17 – Five-Split Raw Hybrid Validation

The following values are the mean of the five split-level metrics. Standard deviations are shown for the split-level results.

| Model | Precision@10 Mean | Precision@10 Std | Recall@10 Mean | Recall@10 Std | NDCG@10 Mean | NDCG@10 Std | Catalog Coverage (%) Mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| Collaborative Filtering | **0.14603** | 0.00940 | **0.13291** | 0.00846 | **0.18966** | 0.01248 | 3.68507 |
| Original Hybrid (Top 100, 25/75) | 0.14138 | 0.00896 | 0.12817 | 0.00903 | 0.18072 | 0.01119 | 5.19195 |
| V3 Hybrid (Top 100, 25/75) | 0.14071 | 0.00898 | 0.12727 | 0.00824 | 0.17990 | 0.01257 | **6.22665** |

- In the five-split paired user-cluster bootstrap, the V3-minus-original hybrid NDCG@10 difference was **-0.00092**, with a 95% confidence interval of **(-0.00250, 0.00065)**. The interval includes zero; a consistent ranking-quality difference between the two hybrids was not established.
- The original-hybrid-minus-collaborative NDCG@10 difference was **-0.00890**, with a 95% confidence interval of **(-0.01085, -0.00697)**. Collaborative Filtering had stronger ranking quality under this evaluation protocol.
- V3 Hybrid had higher mean catalog coverage (**6.22665%**) than Original Hybrid (**5.19195%**), while their mean NDCG@10 values were very close. This is a ranking-quality versus catalogue-coverage trade-off, not evidence that V3 improves user satisfaction.
- The five random states are repeated holdout splits of the same MovieLens dataset, not five independent datasets. The bootstrap resamples users after aggregating their repeated split observations; inference remains conditional on this dataset and the selected splits.
- **Day 17 model decision:** retain Collaborative Filtering as the best-ranking model in this evaluation and Original Hybrid 25/75 as the preferred hybrid baseline. Keep V3 Hybrid as an experimental alternative for catalogue discovery, but do not integrate it into production. Percentile-rank fusion was not selected. Production application files remained unchanged.

### Day 18 – User Profile-Based Content Recommendation Experiments

- Created a separate experimental `content_user_profile.py` module to generate content recommendations from multiple positively rated movies in a user's training profile instead of relying on a single seed movie.
- Implemented profile-seed selection with a configurable seed limit and a fallback to the user's highest-rated training movies when the preferred seed selection is unavailable.
- Ensured recommendations exclude movies already rated in the training profile, respect the requested recommendation count, return finite scores, and are sorted in descending score order.
- Created `test_content_user_profile.py` with **10 automated tests** covering profile validation, seed limits, fallback behavior, rated-movie exclusion, output columns, score validity, sorting, and recommendation limits. All **10 tests passed**.
- Created `evaluate_day18_user_profile.py` to compare Collaborative Filtering, Single-Seed Hybrid, Profile-Based Hybrid, Multi-Seed Profile Content, and Single-Seed Content.
- Evaluated **600 eligible users** using random state **42**. This was a single-split experiment, so the results are exploratory and require multi-split validation before broader conclusions can be drawn.

#### Day 18 – Initial NDCG@10 Comparison

| Model | NDCG@10 |
|---|---:|
| Collaborative Filtering | **0.19752** |
| Single-Seed Hybrid | 0.18947 |
| Profile-Based Hybrid | 0.18144 |
| Multi-Seed Profile Content | 0.02809 |
| Single-Seed Content | 0.01066 |

- The Multi-Seed Profile Content model achieved a higher NDCG@10 than Single-Seed Content in this split (**0.02809** versus **0.01066**).
- Profile-Based Hybrid did not outperform Single-Seed Hybrid (**0.18144** versus **0.18947**) and remained below Collaborative Filtering (**0.19752**).
- **Day 18 model decision:** retain the user-profile approach as an experimental content-model direction. Do not integrate it into the production recommender or replace the current hybrid. Validate it across multiple random splits and paired user-level uncertainty estimates before considering further adoption.
- The Day 18 scripts and CSV outputs are offline experiments. The production `recommender.py`, `hybrid_recommender.py`, and `app.py` remain unchanged.

### Day 19 – User Profile Recommendation: Five-Split Validation

- Developed `evaluate_day19_multisplit.py` to validate the Day 18 multi-seed user-profile recommendation model across five different random train-test splits.
- Reused the existing Day 18 user-profile recommendation module and evaluation pipeline without modifying the production recommendation system.
- Evaluated five random states: **42, 2026, 7, 21, and 100**.
- Used per-user **80:20 train-test splits**, a relevance threshold of **4.0**, and a recommendation cutoff of **Top 10**.
- Compared five models: Single-Seed Content, Multi-Seed Profile Content, Collaborative Filtering, Single-Seed Hybrid, and Profile-Based Hybrid.
- Evaluated an average of **601.2 users per split**, with a paired user-cluster analysis covering **609 unique users**.
- Performed paired user-level bootstrap analysis with **10,000 iterations**, aggregating each user's repeated split observations before resampling.
- Created `test_day19_multisplit.py` with **4 automated tests** covering model-summary calculations, repeated-user aggregation, bootstrap confidence intervals, and input validation. All **4 tests passed**.
- Successfully ran the combined regression suite covering production and experimental recommendation modules: **85/85 tests passed**.
- Successfully compiled both Day 19 Python files using `python -m py_compile`.

#### Day 19 – Five-Split Model Comparison

The following results show the mean of five split-level evaluations. Standard deviations are reported for the corresponding metrics.

| Model | Precision@10 Mean | Precision@10 Std | Recall@10 Mean | Recall@10 Std | NDCG@10 Mean | NDCG@10 Std | Catalog Coverage (%) Mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| Collaborative Filtering | **0.14603** | 0.00940 | **0.13291** | 0.00846 | **0.18966** | 0.01248 | 3.68507 |
| Single-Seed Hybrid (25/75) | 0.14138 | 0.00896 | 0.12817 | 0.00903 | 0.18072 | 0.01119 | 5.19195 |
| Profile-Based Hybrid (25/75) | 0.13695 | 0.00832 | 0.12205 | 0.00646 | 0.17661 | 0.01016 | 4.07719 |
| Multi-Seed Profile Content | 0.01843 | 0.00243 | 0.01962 | 0.00137 | 0.02512 | 0.00279 | 8.45206 |
| Single-Seed Content | 0.00666 | 0.00120 | 0.00685 | 0.00058 | 0.01049 | 0.00132 | **24.97228** |

#### Day 19 – Paired User-Cluster Bootstrap Results

The comparison measures the profile-based model minus its corresponding single-seed baseline. Confidence intervals use 10,000 bootstrap iterations across 609 user clusters.

| Comparison | Metric | Mean Difference | 95% CI Lower | 95% CI Upper |
|---|---|---:|---:|---:|
| Profile Content vs Single-Seed Content | Precision@10 | +0.01168 | +0.00918 | +0.01423 |
| Profile Content vs Single-Seed Content | Recall@10 | +0.01286 | +0.00961 | +0.01650 |
| Profile Content vs Single-Seed Content | NDCG@10 | **+0.01471** | **+0.01091** | **+0.01879** |
| Profile Hybrid vs Single-Seed Hybrid | Precision@10 | -0.00432 | -0.00617 | -0.00248 |
| Profile Hybrid vs Single-Seed Hybrid | Recall@10 | -0.00586 | -0.00890 | -0.00279 |
| Profile Hybrid vs Single-Seed Hybrid | NDCG@10 | **-0.00386** | **-0.00700** | **-0.00077** |

**Key Findings:**

- Multi-Seed Profile Content achieved a higher mean NDCG@10 (**0.02512**) than Single-Seed Content (**0.01049**) across all five splits.
- Its paired user-level NDCG@10 improvement was **+0.01471**, with a 95% bootstrap confidence interval of **(+0.01091, +0.01879)**.
- Profile-Based Hybrid achieved lower mean NDCG@10 (**0.17661**) than Single-Seed Hybrid (**0.18072**).
- Its paired user-level NDCG@10 difference was **-0.00386**, with a 95% bootstrap confidence interval of **(-0.00700, -0.00077)**.
- Multi-Seed Profile Content had lower catalog coverage (**8.45206%**) than Single-Seed Content (**24.97228%**), indicating a relevance-versus-catalogue-coverage trade-off.
- Profile-based experiments used an average of approximately **17.6 profile seeds per user**, with a maximum of 20.

**Day 19 Model Decision:** Retain Multi-Seed Profile Content as a promising experimental content model. Do not integrate Profile-Based Hybrid into production because it underperformed the Single-Seed Hybrid baseline in this evaluation. Further validation on additional datasets and evaluation protocols is needed before production adoption.

**Evaluation methodology note:** The five random states are repeated holdout splits of the same MovieLens dataset, not five independent datasets. The paired bootstrap aggregates repeated observations by user before resampling. The confidence intervals describe uncertainty conditional on this dataset and these selected splits; they do not establish generalization to other datasets.

Production `recommender.py`, `hybrid_recommender.py`, and `app.py` remain unchanged.

### Day 20 – User Profile Seed-Count Sensitivity Analysis

- Created `evaluate_day20_seed_sensitivity.py` to investigate how the maximum number of liked training movies used to construct a multi-seed user profile affects recommendation quality and catalogue coverage.
- Compared four profile configurations using maximum seed counts of **5, 10, 20, and 40**.
- Used the same MovieLens dataset and per-user **80:20 train-test split** with random state **42** for all configurations.
- Evaluated **600 eligible users** for each configuration.
- Compared Precision@10, Recall@10, NDCG@10, and catalogue coverage against the Single-Seed Content baseline.
- Performed paired user-level bootstrap comparisons with **10,000 iterations**.
- Created four CSV outputs containing the seed sensitivity summary, user-level metrics, bootstrap comparisons, and seed diagnostics.
- Created `test_day20_seed_sensitivity.py` with **9 automated tests** covering bootstrap calculations, input validation, and summary ordering. All **9 tests passed**.
- Successfully compiled both Day 20 Python files using `python -m py_compile`.
- Ran the combined production and experimental regression suite: **94/94 tests passed**.

#### Day 20 – Seed-Count Comparison

The following results are from one fixed MovieLens holdout split using random state 42.

| Configuration | Precision@10 | Recall@10 | NDCG@10 | Catalog Coverage (%) |
|---|---:|---:|---:|---:|
| Single-Seed Content | 0.00683 | 0.00714 | 0.01066 | 24.70745 |
| Multi-Seed Profile (5) | 0.01983 | 0.01861 | 0.03008 | 15.34592 |
| Multi-Seed Profile (10) | 0.02300 | 0.02322 | **0.03171** | 11.51714 |
| Multi-Seed Profile (20) | 0.02067 | 0.02077 | 0.02809 | 8.55061 |
| Multi-Seed Profile (40) | 0.01867 | 0.01924 | 0.02504 | 7.42147 |

#### Day 20 – Paired Bootstrap NDCG@10 Comparisons

| Comparison | Mean Difference | 95% CI Lower | 95% CI Upper |
|---|---:|---:|---:|
| Profile (5) vs Single-Seed Content | +0.01942 | +0.01278 | +0.02645 |
| Profile (10) vs Single-Seed Content | +0.02105 | +0.01464 | +0.02780 |
| Profile (20) vs Single-Seed Content | +0.01743 | +0.01117 | +0.02388 |
| Profile (40) vs Single-Seed Content | +0.01438 | +0.00849 | +0.02047 |
| Profile (5) vs Profile (20) | +0.00199 | -0.00393 | +0.00786 |
| Profile (10) vs Profile (20) | +0.00362 | -0.00052 | +0.00770 |
| Profile (40) vs Profile (20) | -0.00304 | -0.00586 | -0.00039 |

**Key Findings:**

- The 10-seed profile achieved the highest observed NDCG@10 (**0.03171**) among the tested profile configurations.
- The 5-seed configuration achieved higher catalogue coverage (**15.34592%**) than the 10-seed configuration (**11.51714%**).
- All four profile configurations had higher observed Precision@10, Recall@10, and NDCG@10 than Single-Seed Content in this evaluation. The paired bootstrap confidence intervals for their NDCG@10 differences versus Single-Seed Content were above zero.
- The paired confidence intervals for 5-seed and 10-seed profiles versus the 20-seed baseline include zero for NDCG@10. Their observed improvements over 20 seeds were not statistically established by this analysis.
- The 40-seed profile had lower NDCG@10 than the 20-seed profile, with a paired 95% confidence interval entirely below zero.
- Increasing the profile seed count did not consistently improve recommendation quality or catalogue coverage.

**Day 20 Model Decision:** Retain the 10-seed profile as the leading experimental candidate based on its observed NDCG@10. Do not integrate it into production yet. Further multi-split validation is required before making a production model decision.

**Evaluation methodology note:** This experiment uses one fixed 80:20 MovieLens holdout split with random state 42 and 600 evaluated users. Bootstrap confidence intervals describe paired user-level uncertainty conditional on this split and dataset. They do not establish generalization across other random splits or datasets.

Production `recommender.py`, `hybrid_recommender.py`, and `app.py` remain unchanged.

## 🔜 Upcoming Development

### TMDb API Integration

- Proceed with TMDb API integration after receiving usage clarification.
- Retrieve movie posters and backdrops using an approved image source.
- Fetch additional movie information.
- Securely manage API credentials if an external API is approved.
- Replace gradient placeholder designs with approved movie artwork.

### Future Development

- Continue investigating content-based ranking improvements, including further validation of the V3 title/genre model on additional datasets or evaluation protocols.
- Explore additional offline ranking experiments and validation splits, with careful separation of model selection and final evaluation data.
- Continue validating the experimental V3 content and hybrid models on additional datasets or evaluation protocols; Day 17 did not establish a ranking-quality improvement over the original hybrid.
- Explore user-profile and multi-seed personalization experiments separately from the production application.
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

The current project test suite contains 50 tests across the production content-based, collaborative, and hybrid recommendation modules.

### 8. Run Day 16 Content-Based Experiments

The following scripts reproduce the experimental content-model comparisons. They require the MovieLens CSV files in `data/`.

```bash
# Tag-enhanced model and tag-weight experiments
python test_content_v2.py
python evaluate_content_v2.py

# Separate title and genre TF-IDF model
python test_content_v3.py
python evaluate_content_v3.py
python evaluate_content_v3_validation.py
python evaluate_content_v3_multisplit.py
python evaluate_content_v3_paired.py

# Genre Jaccard experiment
python test_content_v4.py
python evaluate_content_v4_multisplit.py

# Title bigram experiment
python test_content_v5.py
python evaluate_content_v5_multisplit.py

# Character-level title TF-IDF experiment
python test_content_v6.py
python evaluate_content_v6_multisplit.py
python evaluate_v3_vs_v6_paired.py
```

These Day 16 scripts are experimental evaluation tools. They do not replace the production recommender or automatically change the application's hybrid weights.

### 9. Run Day 17 Hybrid Experiments

The Day 17 scripts evaluate experimental V3 hybrid recommendations, shortlist candidate generation, raw-score versus percentile-rank fusion, and five-split validation. They use the MovieLens CSV files in `data/`.

```bash
# V3 hybrid focused tests and initial evaluation
python -m unittest test_hybrid_v3 -v
python evaluate_hybrid_v3.py

# Diagnose score distributions and candidate overlap
python diagnose_day17_hybrid.py

# Compare real content shortlists with collaborative candidates
python evaluate_hybrid_v3_shortlist.py

# Raw-score versus percentile-rank fusion
python -m unittest test_hybrid_rank_fusion -v
python evaluate_day17_rank_fusion.py

# Five-split raw-score validation
python evaluate_day17_multisplit.py
```

Day 17 output files include the comparison, paired-user, bootstrap, overlap, content-score, candidate-composition, and multi-split result CSVs listed in the Project Structure section.

**Day 17 experiment note:** These files are offline experimental tools. They do not replace the production `hybrid_recommender.py`, `recommender.py`, or `app.py`. The Day 17 results did not justify integrating V3 Hybrid or percentile-rank fusion into the production application.

### 10. Run Day 18 User Profile Experiments

The Day 18 scripts evaluate multi-seed user-profile content recommendations and compare them with single-seed content, hybrid, and collaborative-filtering baselines. They require the MovieLens CSV files in `data/`.

```bash
# Run focused profile recommender tests
python -m unittest test_content_user_profile -v

# Reproduce the Day 18 evaluation
python evaluate_day18_user_profile.py
```

The Day 18 output CSV files contain the model comparison, per-user metrics, bootstrap summary, and seed-selection diagnostics.

**Day 18 experiment note:** The reported comparison is based on one random split (random state 42). It is exploratory, does not establish generalization across splits, and does not justify production integration.

### 11. Run Day 19 Multi-Split Validation

Run the Day 19 evaluator:

```bash
python evaluate_day19_multisplit.py
```

Run the Day 19 unit tests:

```bash
python -m unittest test_day19_multisplit -v
```

Run the combined production and experimental regression tests:

```bash
python -m unittest test_recommender test_collaborative test_hybrid test_hybrid_v3 test_hybrid_rank_fusion test_content_user_profile test_day19_multisplit -v
```

The Day 19 evaluator generates five CSV output files:

- `day19_multisplit_split_results.csv`
- `day19_multisplit_model_summary.csv`
- `day19_multisplit_user_metrics.csv`
- `day19_multisplit_bootstrap_summary.csv`
- `day19_seed_diagnostics.csv`

These experiments require the MovieLens CSV files in the `data/` directory.

**Day 19 experiment note:** All results are offline experiments. They do not modify production recommendation modules.

### 12. Run Day 20 Seed-Count Sensitivity Experiments

The Day 20 experiment compares multi-seed user-profile recommendations using maximum profile seed counts of 5, 10, 20, and 40.

Run the evaluator:

```bash
python evaluate_day20_seed_sensitivity.py
```

Run the Day 20 unit tests:

```bash
python -m unittest test_day20_seed_sensitivity -v
```

Run the combined production and experimental regression suite:

```bash
python -m unittest test_recommender test_collaborative test_hybrid test_hybrid_v3 test_hybrid_rank_fusion test_content_user_profile test_day19_multisplit test_day20_seed_sensitivity -v
```

The Day 20 evaluator generates four CSV output files:

- `day20_seed_sensitivity_summary.csv`
- `day20_seed_sensitivity_user_metrics.csv`
- `day20_seed_sensitivity_bootstrap.csv`
- `day20_seed_sensitivity_seed_diagnostics.csv`

These experiments require the MovieLens CSV files in the `data/` directory.

**Day 20 experiment note:** This is a single-split offline evaluation. The 10-seed configuration is an experimental candidate, not a production recommendation setting. Production recommendation modules remain unchanged.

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
