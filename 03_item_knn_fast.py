import pandas as pd
import numpy as np

# ----------------------------
# 1️⃣ Load MovieLens 100k data
# ----------------------------
column_names = ["user_id", "item_id", "rating", "timestamp"]
ratings = pd.read_csv("data/ml-100k/u.data", sep="\t", names=column_names)

# Correct genre names
genre_names = ["unknown","Action","Adventure","Animation","Children's","Comedy","Crime","Documentary",
               "Drama","Fantasy","Film-Noir","Horror","Musical","Mystery","Romance","Sci-Fi","Thriller","War","Western"]

# Load first 24 columns: movie_id, title, release_date, video_link, 19 genres, extra column
movies = pd.read_csv(
    "data/ml-100k/u.item",
    sep="|",
    header=None,
    encoding="latin-1",
    usecols=range(24)
)

# Assign proper column names (4 + 19 + 1 = 24)
movies.columns = ["movie_id","title","release_date","video_link"] + genre_names + ["extra"]

# Create 'genres' column using only the 19 genre columns
movies['genres'] = movies[genre_names].apply(lambda x: [genre_names[i] for i,v in enumerate(x) if v==1], axis=1)

# ----------------------------
# 2️⃣ Create user-item matrix
# ----------------------------
user_movie_matrix = ratings.pivot(index='user_id', columns='item_id', values='rating')

# ----------------------------
# 3️⃣ Fast item-based recommendation function
# ----------------------------
def recommend_fast(user_id, top_n=10, genre_filter=None):
    user_ratings = user_movie_matrix.loc[user_id]
    seen = user_ratings[user_ratings.notna()].index.tolist()
    
    scores = {}
    for movie in seen:
        m1 = user_movie_matrix[movie].fillna(0)
        for candidate in user_movie_matrix.columns:
            if candidate not in seen:
                # genre filtering
                if genre_filter and genre_filter not in movies.loc[movies['movie_id']==candidate,'genres'].values[0]:
                    continue
                m2 = user_movie_matrix[candidate].fillna(0)
                sim = np.dot(m1, m2) / (np.linalg.norm(m1) * np.linalg.norm(m2))
                scores[candidate] = scores.get(candidate, 0) + sim * user_ratings[movie]
    
    sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
    recommendations = pd.DataFrame(sorted_scores, columns=['movie_id','predicted_rating']).merge(
        movies[['movie_id','title']], on='movie_id'
    )
    recommendations['predicted_rating'] = recommendations['predicted_rating'].round(2)
    
    # Save to CSV
    recommendations.to_csv(f"user_{user_id}_recommendations.csv", index=False)
    
    return recommendations[['title','predicted_rating']]

# ----------------------------
# 4️⃣ Interactive loop
# ----------------------------
if __name__ == "__main__":
    print("🎬 MovieLens 100k Recommender (Fast Item-KNN) with CSV export & genre filtering\n")
    
    while True:
        try:
            user_id = int(input("Enter a user ID (1-943) or 0 to quit: "))
            if user_id == 0:
                print("Bye! 👋")
                break
            if user_id < 1 or user_id > 943:
                print("Invalid user ID. Try again.")
                continue
            
            genre = input("Enter a genre to filter (or press Enter to skip): ").strip()
            genre = genre if genre else None
            
            recommendations = recommend_fast(user_id, genre_filter=genre)
            print("\nTop 10 recommendations for user", user_id)
            print(recommendations)
            print(f"\n✅ Recommendations saved to user_{user_id}_recommendations.csv")
            print("-"*40)
            
        except ValueError:
            print("Please enter a valid number.")

            



