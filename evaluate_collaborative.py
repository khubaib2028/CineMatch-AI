
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------
# LOAD AND SPLIT RATINGS
# --------------------------------------------------

ratings = pd.read_csv("data/ratings.csv")

train, test = train_test_split(
    ratings,
    test_size=0.20,
    random_state=42,
    stratify=ratings["userId"]
)

print("TRAINING RATINGS:", len(train))
print("TESTING RATINGS:", len(test))


# --------------------------------------------------
# BUILD TRAINING RATING MATRIX
# --------------------------------------------------

matrix = train.pivot(
    index="userId",
    columns="movieId",
    values="rating"
)

user_means = matrix.mean(axis=1)

centered = matrix.sub(
    user_means,
    axis=0
).fillna(0)


# --------------------------------------------------
# CALCULATE USER SIMILARITY
# --------------------------------------------------

similarities = cosine_similarity(centered)

similarity_df = pd.DataFrame(
    similarities,
    index=matrix.index,
    columns=matrix.index
)

TOP_N = 20
REGULARIZATION = 1.0

# Precompute the top positive-similarity neighbors for each user.

top_neighbors = {}

for user_id in matrix.index:

    user_similarities = similarity_df.loc[user_id].drop(user_id)

    top_neighbors[user_id] = user_similarities[
        user_similarities > 0
    ].nlargest(TOP_N)


# --------------------------------------------------
# EVALUATE DIFFERENT SUPPORT THRESHOLDS
# --------------------------------------------------

support_thresholds = [2, 3, 5, 10]

results = {
    threshold: {
        "actual": [],
        "predicted": [],
        "baseline": []
    }
    for threshold in support_thresholds
}


for row in test.itertuples(index=False):

    user_id = row.userId
    movie_id = row.movieId
    actual_rating = row.rating

    # Skip movies absent from the training matrix.

    if movie_id not in matrix.columns:
        continue

    neighbors = top_neighbors[user_id]

    # Keep only neighbors who rated this movie.

    movie_ratings = matrix[movie_id].dropna()

    neighbors = neighbors[
        neighbors.index.isin(movie_ratings.index)
    ]

    support = len(neighbors)

    if support < min(support_thresholds):
        continue

    neighbor_ratings = movie_ratings.loc[neighbors.index]

    neighbor_means = user_means.loc[neighbors.index]

    deviations = neighbor_ratings - neighbor_means

    numerator = (
        neighbors * deviations
    ).sum()

    denominator = (
        neighbors.abs().sum() + REGULARIZATION
    )

    prediction = (
        user_means.loc[user_id]
        + numerator / denominator
    )

    prediction = np.clip(prediction, 0.5, 5.0)

    # Store results for every applicable threshold.

    for threshold in support_thresholds:

        if support >= threshold:

            results[threshold]["actual"].append(
                actual_rating
            )

            results[threshold]["predicted"].append(
                prediction
            )

            results[threshold]["baseline"].append(
                user_means.loc[user_id]
            )


# --------------------------------------------------
# DISPLAY COMPARISON
# --------------------------------------------------

print("\n========== SUPPORT THRESHOLD COMPARISON ==========")

for threshold in support_thresholds:

    actual = np.array(results[threshold]["actual"])

    predicted = np.array(results[threshold]["predicted"])

    baseline = np.array(results[threshold]["baseline"])

    if len(actual) == 0:
        print(f"\nMinimum support {threshold}: No predictions.")
        continue

    model_mae = mean_absolute_error(actual, predicted)

    model_rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    baseline_mae = mean_absolute_error(actual, baseline)

    baseline_rmse = np.sqrt(
        mean_squared_error(actual, baseline)
    )

    coverage = len(actual) / len(test) * 100

    print(f"\nMINIMUM SUPPORT: {threshold}")
    print("Predictions:", len(actual))
    print("Coverage:", round(coverage, 2), "%")
    print("Model MAE:", round(model_mae, 4))
    print("Model RMSE:", round(model_rmse, 4))
    print("Baseline MAE:", round(baseline_mae, 4))
    print("Baseline RMSE:", round(baseline_rmse, 4))

print("\n==================================================")
