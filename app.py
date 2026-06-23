import streamlit as st
import requests
import pickle
import pandas as pd

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CineMatch — Movie Recommender",
    page_icon="🎬",
    layout="wide"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Background */
    .stApp { background-color: #0f0f1a; color: #ffffff; }

    /* Hide default header */
    header { visibility: hidden; }

    /* Hero title */
    .hero-title {
        font-size: 3rem;
        font-weight: 800;
        background: linear-gradient(135deg, #e50914, #ff6b35);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.2rem;
    }
    .hero-subtitle {
        text-align: center;
        color: #aaaaaa;
        font-size: 1rem;
        margin-bottom: 2rem;
    }

    /* Movie card */
    .movie-card {
        background: #1a1a2e;
        border-radius: 12px;
        padding: 0;
        overflow: hidden;
        transition: transform 0.2s ease;
        border: 1px solid #2a2a3e;
        height: 100%;
    }
    .movie-card:hover { transform: translateY(-4px); }

    .movie-card img {
        width: 100%;
        border-radius: 12px 12px 0 0;
        display: block;
    }

    .card-body {
        padding: 10px 12px 14px;
    }

    .movie-title {
        font-size: 0.88rem;
        font-weight: 600;
        color: #ffffff;
        margin: 0 0 4px;
        line-height: 1.3;
        min-height: 2.2em;
    }

    .movie-rating {
        font-size: 0.78rem;
        color: #f5c518;
        font-weight: 600;
    }

    .movie-year {
        font-size: 0.75rem;
        color: #888888;
    }

    .similarity-badge {
        display: inline-block;
        background: #e50914;
        color: white;
        font-size: 0.7rem;
        font-weight: 700;
        padding: 2px 7px;
        border-radius: 20px;
        margin-top: 5px;
    }

    /* Search box styling */
    div[data-testid="stSelectbox"] > div {
        background-color: #1a1a2e !important;
        border: 1px solid #3a3a5e !important;
        border-radius: 8px !important;
        color: white !important;
    }

    /* Button */
    .stButton > button {
        background: linear-gradient(135deg, #e50914, #ff6b35);
        color: white;
        font-weight: 700;
        font-size: 1rem;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 2.5rem;
        width: 100%;
        transition: opacity 0.2s;
    }
    .stButton > button:hover { opacity: 0.88; }

    /* Section header */
    .section-header {
        font-size: 1.15rem;
        font-weight: 700;
        color: #ffffff;
        margin: 1.5rem 0 1rem;
        padding-left: 4px;
        border-left: 3px solid #e50914;
        padding-left: 10px;
    }

    /* Divider */
    hr { border-color: #2a2a3e; }

    /* Selected movie detail box */
    .detail-box {
        background: #1a1a2e;
        border-radius: 12px;
        padding: 20px;
        border: 1px solid #2a2a3e;
        margin-bottom: 1.5rem;
    }
    .detail-title {
        font-size: 1.5rem;
        font-weight: 800;
        color: #ffffff;
    }
    .detail-meta {
        color: #aaaaaa;
        font-size: 0.88rem;
        margin-top: 4px;
    }
    .detail-rating {
        font-size: 1.1rem;
        color: #f5c518;
        font-weight: 700;
        margin-top: 6px;
    }
</style>
""", unsafe_allow_html=True)

# ── Load Data ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    movies = pickle.load(open('movie_list.pkl', 'rb'))
    similarity = pickle.load(open('similarity.pkl', 'rb'))
    return movies, similarity

movies, similarity = load_data()

# ── TMDB Poster Fetch ─────────────────────────────────────────────────────────
TMDB_API_KEY = "8265bd1679663a7ea12ac168da84d2e8"   # same key as original
PLACEHOLDER  = "https://via.placeholder.com/300x450/1a1a2e/ffffff?text=No+Poster"

@st.cache_data(show_spinner=False)
def fetch_movie_details(movie_id):
    """Fetch poster + rating + year from TMDB — improved over original (only fetched poster)."""
    try:
        url = (f"https://api.themoviedb.org/3/movie/{movie_id}"
               f"?api_key={TMDB_API_KEY}&language=en-US")
        data = requests.get(url, timeout=5).json()
        poster = ("https://image.tmdb.org/t/p/w500" + data['poster_path']
                  if data.get('poster_path') else PLACEHOLDER)
        rating = round(data.get('vote_average', 0), 1)
        year   = data.get('release_date', '')[:4]
        return poster, rating, year
    except Exception:
        return PLACEHOLDER, 'N/A', 'N/A'

# ── Recommend Function ────────────────────────────────────────────────────────
def recommend(movie_title, n=10):
    """
    Returns top-n recommendations with poster, rating, year, similarity score.
    Original returned only 5 with poster + name. We return 10 with extra metadata.
    """
    index = movies[movies['title'] == movie_title].index[0]
    distances = sorted(
        list(enumerate(similarity[index])),
        reverse=True,
        key=lambda x: x[1]
    )

    results = []
    for i, score in distances[1:n+1]:
        row = movies.iloc[i]
        poster, rating, year = fetch_movie_details(row['movie_id'])
        results.append({
            'title': row['title'],
            'movie_id': row['movie_id'],
            'poster': poster,
            'rating': rating,
            'year': year,
            'score': round(score * 100, 1)   # similarity as percentage
        })
    return results

# ── UI ────────────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">🎬 CineMatch</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-subtitle">Content-Based Movie Recommender · TMDB Dataset · Cosine Similarity</div>',
            unsafe_allow_html=True)

st.markdown("---")

col_select, col_btn = st.columns([4, 1])

with col_select:
    selected_movie = st.selectbox(
        "Search for a movie you like:",
        movies['title'].sort_values().values,
        label_visibility="collapsed",
        placeholder="🔍  Type or select a movie..."
    )

with col_btn:
    recommend_clicked = st.button("🎯  Recommend")

# ── Show Selected Movie Detail ────────────────────────────────────────────────
if selected_movie:
    row = movies[movies['title'] == selected_movie].iloc[0]
    poster, rating, year = fetch_movie_details(row['movie_id'])
    local_rating = round(row.get('vote_average', rating), 1)
    local_year   = str(row.get('release_date', year))[:4]

    with st.container():
        c1, c2 = st.columns([1, 5])
        with c1:
            st.image(poster, width=110)
        with c2:
            st.markdown(f"""
            <div class="detail-box">
                <div class="detail-title">{selected_movie}</div>
                <div class="detail-meta">📅 {local_year}</div>
                <div class="detail-rating">⭐ {local_rating} / 10</div>
            </div>
            """, unsafe_allow_html=True)

# ── Recommendations ───────────────────────────────────────────────────────────
if recommend_clicked and selected_movie:
    st.markdown('<div class="section-header">Recommended Movies</div>', unsafe_allow_html=True)

    with st.spinner("Finding the best matches..."):
        recommendations = recommend(selected_movie, n=10)

    # Row 1: first 5
    cols = st.columns(5)
    for col, movie in zip(cols, recommendations[:5]):
        with col:
            st.markdown(f"""
            <div class="movie-card">
                <img src="{movie['poster']}" alt="{movie['title']}"/>
                <div class="card-body">
                    <p class="movie-title">{movie['title']}</p>
                    <p class="movie-rating">⭐ {movie['rating']}</p>
                    <p class="movie-year">{movie['year']}</p>
                    <span class="similarity-badge">{movie['score']}% match</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Row 2: next 5
    cols2 = st.columns(5)
    for col, movie in zip(cols2, recommendations[5:]):
        with col:
            st.markdown(f"""
            <div class="movie-card">
                <img src="{movie['poster']}" alt="{movie['title']}"/>
                <div class="card-body">
                    <p class="movie-title">{movie['title']}</p>
                    <p class="movie-rating">⭐ {movie['rating']}</p>
                    <p class="movie-year">{movie['year']}</p>
                    <span class="similarity-badge">{movie['score']}% match</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(
        f"<p style='color:#555;font-size:0.8rem;text-align:center;'>"
        f"Powered by TMDB · Content-Based Filtering · Cosine Similarity</p>",
        unsafe_allow_html=True
    )
