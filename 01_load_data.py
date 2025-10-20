import pandas as pd

# Load ratings
column_names = ["user_id", "item_id", "rating", "timestamp"]
ratings = pd.read_csv("data/ml-100k/u.data", sep="\t", names=column_names)

# Load movies
movies = pd.read_csv(
    "data/ml-100k/u.item",
    sep="|",
    header=None,
    usecols=[0, 1],
    names=["movie_id", "title"],
    encoding="latin-1"
)

# Quick check
print("First 5 ratings:")
print(ratings.head())
print("\nRatings shape:", ratings.shape)
print("Unique users:", ratings.user_id.nunique())
print("Unique movies:", ratings.item_id.nunique())