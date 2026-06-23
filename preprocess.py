import numpy as np
import pandas as pd
import ast
import pickle
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.stem.porter import PorterStemmer
import nltk
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

print("="*50)
print("   Movie Recommender — Preprocessing Script")
print("="*50)

# ── Step 1: Load Data ─────────────────────────────
print("\n[1/6] Loading datasets...")
try:
    movies  = pd.read_csv('tmdb_5000_movies.csv')
    credits = pd.read_csv('tmdb_5000_credits.csv')
    print(f"      Movies:  {movies.shape[0]} rows")
    print(f"      Credits: {credits.shape[0]} rows")
except FileNotFoundError as e:
    print(f"\n ERROR: {e}")
    print(" Make sure both CSV files are in the same folder as this script.")
    print(" Download from: https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata")
    exit()

# ── Step 2: Merge & Select Columns ───────────────
print("\n[2/6] Merging and selecting columns...")
movies = movies.merge(credits, on='title')
movies = movies[['movie_id', 'title', 'overview', 'genres',
                  'keywords', 'cast', 'crew', 'vote_average', 'release_date']]
movies.dropna(inplace=True)
print(f"      After merge & clean: {movies.shape[0]} movies")

# ── Step 3: Extract Features ──────────────────────
print("\n[3/6] Extracting features (genres, cast, crew, keywords)...")

def extract_names(obj, limit=None):
    items = ast.literal_eval(obj)
    if limit:
        items = items[:limit]
    return [i['name'] for i in items]

def extract_director(obj):
    for i in ast.literal_eval(obj):
        if i['job'] == 'Director':
            return [i['name']]
    return []

movies['genres']   = movies['genres'].apply(lambda x: extract_names(x))
movies['keywords'] = movies['keywords'].apply(lambda x: extract_names(x))
movies['cast']     = movies['cast'].apply(lambda x: extract_names(x, limit=3))
movies['crew']     = movies['crew'].apply(extract_director)
movies['overview'] = movies['overview'].apply(lambda x: x.split())

# Remove spaces from names so they stay as one token
for col in ['genres', 'keywords', 'cast', 'crew']:
    movies[col] = movies[col].apply(lambda x: [i.replace(' ', '') for i in x])

# ── Step 4: Build Tags ────────────────────────────
print("\n[4/6] Building tags column...")
movies['tags'] = (movies['overview'] + movies['genres'] +
                  movies['keywords'] + movies['cast'] + movies['crew'])

new_df = movies[['movie_id', 'title', 'tags', 'vote_average', 'release_date']].copy()
new_df['tags'] = new_df['tags'].apply(lambda x: ' '.join(x).lower())

# ── Step 5: Stemming + Vectorization ─────────────
print("\n[5/6] Stemming and vectorizing...")
ps = PorterStemmer()
new_df['tags'] = new_df['tags'].apply(
    lambda x: ' '.join([ps.stem(w) for w in x.split()])
)

cv = CountVectorizer(max_features=5000, stop_words='english')
vectors = cv.fit_transform(new_df['tags']).toarray()
print(f"      Vector shape: {vectors.shape}")

similarity = cosine_similarity(vectors)
print(f"      Similarity matrix: {similarity.shape}")

# ── Step 6: Save Pickle Files ─────────────────────
print("\n[6/6] Saving pickle files...")
pickle.dump(new_df, open('movie_list.pkl', 'wb'))
pickle.dump(similarity, open('similarity.pkl', 'wb'))

print("\n" + "="*50)
print("  ✅ Done! Files saved:")
print("     movie_list.pkl")
print("     similarity.pkl")
print(f"     Total movies: {len(new_df)}")
print("\n  Now run:  streamlit run app.py")
print("="*50)
