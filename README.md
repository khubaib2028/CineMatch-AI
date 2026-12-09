# 🎬 CineMatch AI

**AI-Powered Movie Recommendation System**

Discover. Match. Watch.

CineMatch AI is a Python-based movie recommendation project designed to recommend similar movies using movie metadata and machine learning techniques.

## 🚀 Project Overview

The goal of CineMatch AI is to build a recommendation system that helps users discover movies based on their interests.

The project is being developed step by step, starting with data exploration and progressing towards content-based movie recommendations.

## 🛠️ Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Jupyter Notebook

## 📂 Project Structure

```text
CineMatch-AI/
├── data/
├── notebooks/
│   └── 01_data_exploration.ipynb
├── app.py
├── recommender.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 📊 Dataset

This project uses the **MovieLens Latest Small Dataset** provided by GroupLens Research.

Dataset source: https://grouplens.org/datasets/movielens/latest/

Download `ml-latest-small.zip` and extract the CSV files into the `data/` directory:

- movies.csv
- ratings.csv
- tags.csv
- links.csv

The dataset files are excluded from this Git repository.

## ✅ Current Progress

**Day 1 – Data Exploration and Analysis**

- Python virtual environment setup.
- Required libraries installed.
- MovieLens dataset integrated locally.
- Movie dataset loaded using Pandas.
- Missing values and duplicate records checked.
- Movie genre analysis performed.
- Genre distribution visualized.
- Ratings dataset explored.
- Rating statistics and distribution analyzed.
- Top 10 most-rated movies identified.
- Movie and ratings data merged using `movieId`.

## 🔜 Upcoming Development

- Data preprocessing and feature engineering.
- Content-based recommendation system.
- TF-IDF vectorization.
- Cosine similarity.
- Interactive Streamlit application.
- Testing and deployment.

## ⚙️ Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd CineMatch-AI
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download and extract the MovieLens dataset into `data/`.

## 👨‍💻 Author

**Khubaib Alam**

GitHub: https://github.com/khubaib2028

LinkedIn: https://www.linkedin.com/in/khubaib454/

---

*This project is currently under development as a learning and portfolio project.*