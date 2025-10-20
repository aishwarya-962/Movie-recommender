import requests

TMDB_API_KEY = "33c75b96c0653e074c3d850160eec222"  # replace with your TMDb API key

try:
    r = requests.get(f"https://api.themoviedb.org/3/configuration?api_key={TMDB_API_KEY}")
    print("SSL Test Status Code:", r.status_code)
    if r.status_code == 200:
        print("✅ SSL connection works! You can now fetch movie posters and genres.")
    else:
        print("❌ Unexpected response, check API key or network.")
except Exception as e:
    print("❌ SSL Test Failed:", e)
