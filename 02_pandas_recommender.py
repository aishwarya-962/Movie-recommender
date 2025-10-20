import pandas as pd

# Load ratings and movies (reuse from previous step)
column_names = ["user_id", "item_id", "rating", "timestamp"]
ratings = pd.read_csv("data/ml-100k/u.data", sep="\t", names=column_names)
movies = pd.read_csv(
    "data/ml-100k/u.item",
    sep="|",
    header=None,
    usecols=[0,1],
    names=["movie_id","title"],
    encoding="latin-1"
)

# Create user-item matrix
user_movie_matrix = ratings.pivot(index='user_id', columns='item_id', values='rating')

# Simple recommendation: get top rated movies overall
top_movies = ratings.groupby('item_id')['rating'].mean().sort_values(ascending=False).head(10)
top_movies = top_movies.reset_index().merge(movies, left_on='item_id', right_on='movie_id')
print("Top 10 movies overall:")
print(top_movies[['title','rating']])

# Optional: recommend to a specific user (movies they haven't rated yet)
def recommend_for_user(user_id, n=10):
    seen = ratings[ratings.user_id == user_id]['item_id'].tolist()
    unseen = user_movie_matrix.drop(columns=seen)
    mean_ratings = unseen.mean().sort_values(ascending=False).head(n)
    return pd.DataFrame({'movie_id': mean_ratings.index, 'predicted_rating': mean_ratings.values}) \
             .merge(movies, on='movie_id')[['title','predicted_rating']]

print("\nTop 10 recommended for user 1:")
print(recommend_for_user(1))
