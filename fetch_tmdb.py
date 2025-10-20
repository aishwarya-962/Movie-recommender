import pandas as pd
import requests
from tqdm import tqdm
import sys

# -------------------- CONFIG --------------------
TMDB_API_KEY = "33c75b96c0653e074c3d850160eec222"  # <--- put your actual TMDb key here
INPUT_CSV = "user_2_recommendations.csv"
OUTPUT_CSV = "user_2_recommendations_enriched.csv"

# -------------------- FUNCTIONS --------------------
def test_api_key():
    url = f"https://api.themoviedb.org/3/configuration?api_key={TMDB_API_KEY}"
    try:
        r = requests.get(url, verify=False)  # SSL bypass for macOS testing
        if r.status_code == 200:
            print("✅ TMDb API Key works! Proceeding to fetch movie details...")
            return True
        else:
            print(f"❌ API Key invalid or rejected. Status Code: {r.status_code}")
            return False
    except Exception as e:
        print("❌ Error connecting to TMDb:", e)
        return False

def fetch_movie_details(title):
    url = f"https://api.themoviedb.org/3/search/movie?api_key={TMDB_API_KEY}&query={title}"
    try:
        response = requests.get(url, verify=False)  # SSL bypass for Mac
        data = response.json()
        results = data.get("results")
        if not results:
            return {"poster": "https://via.placeholder.com/300x450?text=No+Poster", "genres": "Unknown"}

        movie = results[0]
        poster_path = movie.get("poster_path")
        poster_url = f"https://image.tmdb.org/t/p/w300{poster_path}" if poster_path else "https://via.placeholder.com/300x450?text=No+Poster"

        genre_ids = movie.get("genre_ids", [])
        tmdb_genres = {
            28:"Action", 12:"Adventure", 16:"Animation", 35:"Comedy", 80:"Crime",
            99:"Documentary", 18:"Drama", 10751:"Family", 14:"Fantasy", 36:"History",
            27:"Horror", 10402:"Music", 9648:"Mystery", 10749:"Romance", 878:"Science Fiction",
            10770:"TV Movie", 53:"Thriller", 10752:"War", 37:"Western"
        }
        genres = [tmdb_genres[g] for g in genre_ids if g in tmdb_genres]
        genres_str = "|".join(genres) if genres else "Unknown"

        return {"poster": poster_url, "genres": genres_str}

    except Exception as e:
        print(f"⚠️ Failed to fetch {title}: {e}")
        return {"poster": "https://via.placeholder.com/300x450?text=No+Poster", "genres": "Unknown"}

# -------------------- MAIN --------------------
if not test_api_key():
    sys.exit("❌ Exiting. Fix your API key and try again.")

# Load CSV
try:
    movies = pd.read_csv(INPUT_CSV)
except Exception as e:
    sys.exit(f"❌ Failed to load CSV: {e}")

# Add new columns
movies['poster'] = ""
movies['genres'] = ""

# Fetch details
for i, row in tqdm(movies.iterrows(), total=len(movies)):
    details = fetch_movie_details(row['title'])
    movies.at[i, 'poster'] = details['poster']
    movies.at[i, 'genres'] = details['genres']

# Save enriched CSV
movies.to_csv(OUTPUT_CSV, index=False)
print(f"✅ Enriched CSV saved as {OUTPUT_CSV}")
