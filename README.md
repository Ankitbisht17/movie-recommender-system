# 🎬 CineMatch — Movie Recommender System

Content-Based Movie Recommender using TMDB dataset, CountVectorizer & Cosine Similarity.
Built with Python, Scikit-learn, and Streamlit.

---

## 📁 Project Structure

```
movie-recommender/
│
├── movie_recommender.ipynb   ← Preprocessing notebook (run this FIRST)
├── app.py                    ← Streamlit web app
├── requirements.txt          ← All dependencies
│
├── tmdb_5000_movies.csv      ← Download from Kaggle (see below)
├── tmdb_5000_credits.csv     ← Download from Kaggle (see below)
│
├── movie_list.pkl            ← Auto-generated after running notebook
└── similarity.pkl            ← Auto-generated after running notebook
```

---

## ⚙️ Setup Instructions (VS Code)

### 1. Download the Dataset
Go to: https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata

Download and place these two files in the project folder:
- `tmdb_5000_movies.csv`
- `tmdb_5000_credits.csv`

### 2. Create a Virtual Environment
```bash
python -m venv venv
```

Activate it:
- Windows:  `venv\Scripts\activate`
- Mac/Linux: `source venv/bin/activate`

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Jupyter Notebook
Open `movie_recommender.ipynb` in VS Code and run all cells top to bottom.

This will generate:
- `movie_list.pkl`
- `similarity.pkl`

### 5. Run the Streamlit App
```bash
streamlit run app.py
```

The app opens automatically at: http://localhost:8501

---

## ✅ Improvements Over Original CampusX Project

| Feature                  | Original          | This Version             |
|--------------------------|-------------------|--------------------------|
| Recommendations shown    | 5                 | **10** (2 rows of 5)     |
| Similarity score shown   | ❌                | ✅ (% match badge)       |
| Movie rating shown       | ❌                | ✅ (TMDB rating ⭐)      |
| Release year shown       | ❌                | ✅                       |
| Selected movie preview   | ❌                | ✅ (poster + details)    |
| Dark cinema theme        | ❌ (default)      | ✅ (custom dark UI)      |
| Hover animation on cards | ❌                | ✅                       |
| Stemming applied         | ✅                | ✅                       |
| Poster fetching          | ✅                | ✅ (cached)              |

---

## 🧠 How It Works

1. **Data Merging** — Join movies + credits CSV on `title`
2. **Feature Extraction** — Extract genres, keywords, top 3 cast, director
3. **Tag Building** — Combine overview + genres + keywords + cast + director into one `tags` string
4. **Stemming** — Apply PorterStemmer to normalize words
5. **Vectorization** — CountVectorizer (5000 features, English stop words removed)
6. **Cosine Similarity** — Compute pairwise similarity matrix (4806×4806)
7. **Streamlit App** — Select movie → fetch top 10 similar → display with TMDB posters

---

## 🔑 TMDB API Key
The project uses a public demo API key (same as original CampusX project).
For production use, register at https://www.themoviedb.org/ and get your own free key.
Replace `TMDB_API_KEY` in `app.py` line 38.
