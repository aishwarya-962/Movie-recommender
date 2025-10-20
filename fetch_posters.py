import os, pandas as pd, requests, json
from tqdm import tqdm

TMDB_API_KEY = "33c75b96c0653e074c3d850160eec222"
MOVIES_FILE = os.path.join('ml-latest-small', 'movies.csv')
CACHE_FILE = 'poster_cache.json'
BASE_URL = "https://api.themoviedb.org/3/search/movie"
IMAGE_BASE = "https://image.tmdb.org/t/p/w500"

movies_df = pd.read_csv(MOVIES_FILE)
poster_cache = {}

if os.path.exists(CACHE_FILE):
    with open(CACHE_FILE, "r") as f:
        try: poster_cache = json.load(f)
        except json.JSONDecodeError: poster_cache = {}

for title in tqdm(movies_df['title'], desc="Fetching posters 🎬"):
    if title in poster_cache:  # exact match
        continue
    try:
        # strip the year for the query but keep full title as key
        query = title.split('(')[0].strip()
        response = requests.get(BASE_URL, params={"api_key": TMDB_API_KEY, "query": query})
        data = response.json()
        if data.get("results"):
            poster_path = data["results"][0].get("poster_path")
            if poster_path:
                poster_cache[title] = IMAGE_BASE + poster_path
            else:
                poster_cache[title] = "https://via.placeholder.com/500x750.png?text=No+Poster"
        else:
            poster_cache[title] = "https://via.placeholder.com/500x750.png?text=No+Poster"
    except Exception as e:
        print(f"Error fetching {title}: {e}")
        poster_cache[title] = "https://via.placeholder.com/500x750.png?text=Error"

    if len(poster_cache) % 100 == 0:
        with open(CACHE_FILE, "w") as f:
            json.dump(poster_cache, f, indent=4)

with open(CACHE_FILE, "w") as f:
    json.dump(poster_cache, f, indent=4)

print("✨ Poster cache updated successfully! ✨")
