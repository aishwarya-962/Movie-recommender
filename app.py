import os
import pandas as pd
import streamlit as st
import base64
import requests
import re
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import importlib
import numpy as np

# --- ML IMPORTS: Handle optional 'surprise' package ---
try:
    # Attempt to import necessary components from the surprise library
    _surprise_mod = importlib.import_module("surprise")
    Reader = getattr(_surprise_mod, "Reader", None)
    Dataset = getattr(_surprise_mod, "Dataset", None)
    SVD = getattr(_surprise_mod, "SVD", None)
    SURPRISE_AVAILABLE = bool(Reader and Dataset and SVD)
except Exception:
    # Surprise library not found
    SURPRISE_AVAILABLE = False
    Reader = None
    Dataset = None
    SVD = None

# ---------- CONFIG ----------
st.set_page_config(page_title="✨ ML Movie Recommender", layout="wide", initial_sidebar_state="collapsed") 

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# NOTE: Assuming bg.jpg exists in the same directory as the script.
BG_PATH = os.path.join(BASE_DIR, "bg.jpg")
MOVIES_PATH = os.path.join(BASE_DIR, "ml-latest-small", "movies.csv")
RATINGS_PATH = os.path.join(BASE_DIR, "ml-latest-small", "ratings.csv")

# <--- TMDB CONFIGURATION (UNCHANGED) --->
TMDB_API_KEY = "33c75b96c0653e074c3d850160eec222"
TMDB_BASE_URL = "https://api.themoviedb.org/3"
POSTER_BASE_URL = "https://image.tmdb.org/t/p/w200"

# ---------- LOAD DATA ----------
try:
    movies_df = pd.read_csv(MOVIES_PATH)
    ratings_df = pd.read_csv(RATINGS_PATH)
except FileNotFoundError:
    st.error("Error: MovieLens files not found. Please ensure 'movies.csv' and 'ratings.csv' are in the correct 'ml-latest-small' subfolder.")
    st.stop()


# --- ML MODEL SETUP ---
@st.cache_resource(show_spinner="Training advanced recommendation model (SVD)...")
def train_collaborative_filter_model():
    """Loads and trains the SVD Collaborative Filtering model (or a fallback popularity model)."""
    if SURPRISE_AVAILABLE:
        reader = Reader(rating_scale=(0.5, 5.0))
        data = Dataset.load_from_df(ratings_df[['userId', 'movieId', 'rating']], reader)
        
        trainset = data.build_full_trainset()
        
        # Use SVD (Singular Value Decomposition) algorithm
        model = SVD(n_epochs=20, lr_all=0.005, reg_all=0.4, random_state=42)
        model.fit(trainset)
        return model, trainset
    else:
        # Fallback: compute average rating per movie to act as a popularity model
        popularity_model = ratings_df.groupby('movieId')['rating'].mean()
        # Returns a pandas Series (popularity_model) and None for trainset
        return popularity_model, None

# Initialize the collaborative/popularity model once
try:
    svd_model, svd_trainset = train_collaborative_filter_model()
except Exception as e:
    st.error(f"Failed to train ML model: {e}")
    # Fallback to safe popularity model if training fails
    svd_model = ratings_df.groupby('movieId')['rating'].mean()
    svd_trainset = None


# --- ML RECOMMENDATION FUNCTION ---
def get_ml_recommendations(user_id, top_n=10, genre_list=None):
    """Generates personalized recommendations using SVD or a fallback popularity model."""
    
    # 1. Get movies the user has NOT rated
    all_movie_ids = movies_df['movieId'].unique()
    rated_movie_ids = set(ratings_df[ratings_df['userId'] == user_id]['movieId'])
    movies_to_predict = [mid for mid in all_movie_ids if mid not in rated_movie_ids]
    
    predictions = []
    
    # Check if user is known to the SVD model (important for cold-start handling)
    is_known_user = False
    if SURPRISE_AVAILABLE and svd_trainset is not None:
        try:
            # Check if the user ID has an internal ID in the trainset
            svd_trainset.to_inner_uid(user_id)
            is_known_user = True
        except ValueError:
            is_known_user = False

    # 2. Predict the rating for unrated movies
    for movie_id in movies_to_predict:
        predicted_rating = 0.0
        
        if is_known_user and svd_model is not None and hasattr(svd_model, "predict"):
            # Use SVD model for known users
            try:
                predicted_rating = svd_model.predict(uid=user_id, iid=movie_id).est
            except Exception:
                # Prediction failed (e.g., movie is cold-start); fallback to movie average
                pass 
        
        if predicted_rating == 0.0:
            # Fallback to popularity model (average rating) if SVD failed or user is unknown
            if movie_id in svd_model:
                predicted_rating = svd_model[movie_id]
            else:
                # If movie is not in popularity model (rarely rated), use global average
                predicted_rating = ratings_df['rating'].mean()

        # Ensure rating is a float and not NaN 
        predicted_rating = float(predicted_rating) if not np.isnan(predicted_rating) else 0.0
        predictions.append((movie_id, predicted_rating))
        
    # 3. Process results
    predictions_df = pd.DataFrame(predictions, columns=['movieId', 'PredictedRating'])
    
    # 4. Merge with movie data
    recommendations_df = pd.merge(predictions_df, movies_df, on='movieId')
    
    # 5. Apply Genre Filter (Hybrid step)
    if genre_list:
        def filter_by_genre(genres_string):
            return any(g in genres_string for g in genre_list)
        recommendations_df = recommendations_df[recommendations_df['genres'].apply(filter_by_genre)]
    
    # 6. Sort by PredictedRating and return top N
    final_recs = recommendations_df.sort_values(by='PredictedRating', ascending=False).head(top_n)
    return final_recs


# ---------- SHARED CSS (UPDATED) ----------
def inject_css(bg_path):
    bg_data = ""
    if os.path.exists(bg_path):
        with open(bg_path, "rb") as f:
            bg_data = base64.b64encode(f.read()).decode()

    st.markdown(f"""
    <style>
    /* Global Background */
    [data-testid="stAppViewContainer"] {{
        background: url("data:image/jpg;base64,{bg_data}") no-repeat center center fixed;
        background-size: cover;
    }}
    header, footer, [data-testid="stDecoration"], [data-testid="stHeader"], [data-testid="stSidebar"] {{
        display: none !important; 
    }}

    /* Main Content Spacing for Home Page */
    .block-container {{
        max-width: 800px !important; 
        padding: 50px 28px !important;
        margin-left: auto !important;
        margin-right: auto !important;
    }}
    
    /* Home Page Container */
    .home-card {{
        max-width: 500px;
        margin: 50px auto;
        padding: 30px;
        background: rgba(255, 255, 255, 0.08); 
        border-radius: 20px;
        box-shadow: 0 10px 40px 0 rgba(0, 0, 0, 0.4); 
        backdrop-filter: blur(25px) saturate(180%); 
        -webkit-backdrop-filter: blur(25px) saturate(180%);
        border: 1px solid rgba(255, 255, 255, 0.15);
        color: #fff;
    }}

    /* Input/Select Boxes */
    .stNumberInput, .stMultiSelect, .stSlider {{
        margin-bottom: 20px;
    }}
    /* Ensure inputs have dark text for readability against light background fields */
    input[type="number"], input[type="text"] {{
        color: #000000 !important;
        background-color: rgba(255, 255, 255, 0.9) !important;
        border: none;
        padding: 10px;
        border-radius: 8px;
    }}

    /* Button Glow Fix */
    [data-testid="stButton"] button {{
        transition: all 0.3s ease-in-out;
        color: white !important; 
        background-color: rgba(255, 255, 255, 0.15) !important; 
        border: 1px solid rgba(255, 255, 255, 0.3) !important; 
        box-shadow: 0 0 5px rgba(255, 255, 255, 0.2); 
        width: 100%; 
    }}
    [data-testid="stButton"] button:hover {{
        background-color: rgba(255, 255, 255, 0.3) !important;
        box-shadow: 0 0 15px rgba(255, 255, 255, 0.7), 0 0 30px rgba(135, 206, 250, 0.5); 
        transform: translateY(-2px); 
    }}

    /* Movie Card Liquid Glass Effect (for Recommendation Page) */
    .movie-card {{
        background: rgba(255, 255, 255, 0.08); 
        border-radius: 14px;
        padding: 14px;
        margin-bottom: 16px;
        backdrop-filter: blur(15px) saturate(150%); 
        -webkit-backdrop-filter: blur(15px) saturate(150%);
        box-shadow: 0 6px 18px rgba(0,0,0,0.35); 
        color: #fff;
        display: flex;
        gap: 18px;
        align-items: center;
        border: 1px solid rgba(255, 255, 255, 0.1); 
        transition: transform 0.2s ease-in-out; 
    }}
    .movie-card:hover {{
        transform: translateY(-3px);
        box-shadow: 0 10px 25px rgba(0,0,0,0.45); 
    }}
    .movie-card img {{
        width: 90px;
        height: 130px;
        border-radius: 10px;
        object-fit: cover;
        box-shadow: 0 4px 10px rgba(0,0,0,0.3); 
    }}
    .movie-info {{
        display: flex;
        flex-direction: column;
        flex-grow: 1;
    }}
    .movie-title {{
        font-weight: 700;
        font-size: 18px;
        color: #f0f0f0; 
        margin-bottom: 4px;
    }}
    .muted {{
        color: rgba(255,255,255,0.7); 
        font-size: 13px;
    }}
    /* FIX: Change Predicted Rating Color to White */
    .predicted-rating {{
        font-size: 14px; 
        font-weight: bold; 
        color: white !important; 
    }}
    
    </style>
    """, unsafe_allow_html=True)

inject_css(BG_PATH)

# ---------- SESSION STATE INITIALIZATION (UNCHANGED) ----------
if 'user_id' not in st.session_state:
    st.session_state['user_id'] = 1
if 'genre_input' not in st.session_state:
    st.session_state['genre_input'] = []
if 'top_n' not in st.session_state: 
    st.session_state['top_n'] = 10
if 'page' not in st.session_state:
    st.session_state['page'] = 'home'

# Function to handle button click and set the flag
def navigate_to_recommendations():
    # Store the input values
    st.session_state['user_id'] = st.session_state['temp_user_id']
    st.session_state['genre_input'] = st.session_state['temp_genre_input']
    st.session_state['top_n'] = st.session_state['temp_top_n']
    st.session_state['page'] = 'recommendations'

def navigate_to_home():
    st.session_state['page'] = 'home'

# ---------- PAGE FUNCTIONS (CORRECTED) ----------

def home_page():
    # The 'home-card' class now correctly wraps all content and applies the liquid glass style.
    st.markdown("<div class='home-card'>", unsafe_allow_html=True)
    
    # Display warning if ML model isn't available
    if not SURPRISE_AVAILABLE:
        st.warning("⚠️ **ML Model Not Available:** Using a **Popularity-Based** recommender (movie average rating) instead of the personalized Collaborative Filtering model. Please install the `scikit-surprise` library for full features.")
    
    st.markdown("<h1 style='text-align:center; color:white; margin-top:0;'>🧠 Personalized Movie Engine</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align:center; color:rgba(255,255,255,0.8); margin-bottom: 30px;'>Powered by Collaborative Filtering to predict your perfect rating.</p>", unsafe_allow_html=True)
    
    st.markdown("---")
    
    # 1. User ID Input
    st.caption("Step 1: Personalization")
    st.number_input(
        "Enter your MovieLens User ID", 
        min_value=1, 
        max_value=ratings_df['userId'].max(), 
        step=1,
        value=st.session_state['user_id'],
        key='temp_user_id',
        help=f"This ID is used to predict your personal preferences. Max ID: {ratings_df['userId'].max()}"
    )
    
    # 2. Top N Input
    st.caption("Step 2: Recommendation Quantity")
    st.slider(
        "How many movies do you want to see?",
        min_value=5,
        max_value=20,
        value=st.session_state['top_n'],
        step=5,
        key='temp_top_n'
    )
    
    # 3. Genre Input
    st.caption("Step 3: Define Your Mood (Optional Filter)")
    st.multiselect(
        "Filter results by favorite genres",
        # CORRECTED GENRE EXTRACTION LOGIC:
        sorted(set(genre for genre_list in movies_df['genres'].str.split('|') for genre in genre_list if genre and genre != '(no genres listed)')),
        default=st.session_state['genre_input'],
        key='temp_genre_input',
        placeholder="Choose genres (e.g., Action, Romance)...",
        help="The ML model predicts the rating first, then the results are filtered by genre."
    )
    
    st.markdown("---")
    
    # 4. Action Button
    st.button("✨ Get Personalized Recommendations", on_click=navigate_to_recommendations) 
    
    model_info = "SVD Model Trained: Collaborative Filtering" if SURPRISE_AVAILABLE else "Popularity Model: Average Rating"
    st.markdown(f"<p style='text-align:center; margin-top: 20px;'><small class='muted'>{model_info}</small></p>", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)


def recommendation_page():
    user_id = st.session_state['user_id']
    genre_list = st.session_state['genre_input']
    top_n = st.session_state['top_n']
    
    # --- FIX 1: Header Section using columns to remove "False" ---
    col_title, col_button = st.columns([4, 1])

    with col_title:
        st.markdown(f"<h1 style='color:white; margin:0;'>🌌 Your Personalized Moodboard ({top_n} Results)</h1>", unsafe_allow_html=True)

    with col_button:
        # Added small margin-top for better vertical alignment with the title
        st.markdown("<div style='margin-top: 22px;'>", unsafe_allow_html=True) 
        st.button("↩️ Back to Home", on_click=navigate_to_home, key='back_button')
        st.markdown("</div>", unsafe_allow_html=True)
    
    # Information text below the header
    st.markdown(f"""
    <hr style='border-top: 1px solid rgba(255, 255, 255, 0.2); margin-bottom: 20px;'>
    <p style='color: rgba(255,255,255,0.9);'>
        Showing results for **User ID {user_id}**. 
        {f"Results are filtered by **{', '.join(genre_list)}**." if genre_list else "No genre filter applied."}
        <br>
        <small style='color: rgba(255,255,255,0.6);'>The predicted rating (★) estimates what you would rate the movie based on similar users.</small>
    </p>
    <hr style='border-top: 1px solid rgba(255, 255, 255, 0.2); margin-bottom: 20px;'>
    """, unsafe_allow_html=True)
    
    # Recommendation Logic and Display
    with st.spinner(f'Generating top {top_n} predictions for User {user_id}...'):
        recs = get_ml_recommendations(user_id, top_n, genre_list)
    
    if recs.empty:
        st.warning("💔 No recommendations found matching your criteria. Try removing the genre filter or reducing the number of requested movies!")
    else:
        cols = st.columns(2) 
        
        for i, (index, row) in enumerate(recs.iterrows()):
            poster = get_movie_poster(row['title'])
            # Clean the title of the year for display
            display_title = re.sub(r'\s*\((18|19|20)\d{2}\)', '', row['title']).strip()
            
            # Use the PredictedRating
            predicted_rating = row['PredictedRating'] 

            card_html = f"""
            <div class="movie-card">
                <img src="{poster}" alt="{display_title} Poster">
                <div class="movie-info">
                    <div class="movie-title">{display_title}</div>
                    <div class="muted">
                        <span class="predicted-rating">★ {predicted_rating:.2f} Predicted Rating</span><br>
                        Genres: {row['genres']}
                    </div>
                </div>
            </div>
            """
            with cols[i % 2]:
                st.markdown(card_html, unsafe_allow_html=True)

# ---------- TMDB FETCHING (UNCHANGED) ----------
@st.cache_resource
def get_session():
    retry_strategy = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504], allowed_methods={"HEAD", "GET", "OPTIONS"})
    adapter = HTTPAdapter(max_retries=retry_strategy) 
    session = requests.Session()
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session

api_session = get_session()

@st.cache_data(ttl=3600, show_spinner=False)
def get_movie_poster(title):
    year = None
    clean_title = title
    match = re.search(r'\s*\((18|19|20)\d{2}\)', title)
    if match:
        year = match.group(0).strip().strip('()')
        clean_title = re.sub(r'\s*\((18|19|20)\d{2}\)', '', title).strip()

    def perform_tmdb_search(query_title, query_year=None):
        url = f"{TMDB_BASE_URL}/search/movie"
        params = {"api_key": TMDB_API_KEY, "query": query_title, "language": "en-US"}
        if query_year:
            params["primary_release_year"] = query_year

        try:
            response = api_session.get(url, params=params, timeout=10) 
            response.raise_for_status()
            data = response.json()
            if data['results']:
                poster_path = data['results'][0].get('poster_path')
                if poster_path:
                    return POSTER_BASE_URL + poster_path
            return None
        except requests.exceptions.RequestException as e:
            # Handle API/Network errors gracefully
            return None

    poster_url = perform_tmdb_search(clean_title, year)
    if poster_url:
        return poster_url

    if year: 
        poster_url = perform_tmdb_search(clean_title)
        if poster_url:
            return poster_url

    # Default placeholder image if TMDB fails
    return f"https://via.placeholder.com/90x130.png?text={clean_title.replace(' ', '+')}"


# ---------- MAIN APP EXECUTION (UNCHANGED) ----------

if st.session_state['page'] == 'home':
    home_page()
elif st.session_state['page'] == 'recommendations':
    recommendation_page()