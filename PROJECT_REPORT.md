# CINEPHILE WORLD — MOVIE RECOMMENDATION SYSTEM  
## AI Lab Project Report

---

## COVER PAGE *(not counted in page limit)*

| Field | Details |
|--------|---------|
| **Project Title** | Cinephile World — AI-Based Movie Recommendation System |
| **Domain** | Entertainment / Recommender Systems / Natural Language Processing |
| **Course Code** | *[Fill in, e.g. CS-XXX]* |
| **Semester** | *[Fill in, e.g. Spring 2026]* |
| **Group Members** | *[Name 1 — Roll No.]* · *[Name 2 — Roll No.]* · *[Name 3 — Roll No.]* |

---

## 1. SUMMARY *(~0.5 page)*

### Problem Description
Users face information overload on streaming platforms: thousands of titles with little guidance beyond popularity lists. Manual browsing is slow, and generic “top rated” lists rarely match a viewer’s taste after they pick a specific film. The problem is to **recommend movies that are semantically similar** to a user-selected title, using only catalog metadata (title, synopsis, cast, genre, language, region, year, rating).

### Proposed AI Solution
**Cinephile World** is a content-based recommender built in Python. Movie metadata is merged into a single text field, vectorized with **TF-IDF**, and indexed with **K-Nearest Neighbors (KNN)** using **cosine distance**. When the user searches a title, the system finds the nearest neighbors in vector space and returns the top similar movies with a similarity percentage. A **Flask** web GUI provides search, filters, movie details, and a metrics dashboard with evaluation charts.

### Expected Outcome
- Instant, explainable recommendations tied to metadata similarity  
- Filterable results (genre, region, year, language, minimum rating)  
- Reproducible evaluation (Accuracy, Precision, Recall, F1, 5-fold CV)  
- Professional demo suitable for AI Lab submission and viva

---

## 2. TECHNOLOGIES USED

| Category | Technology | Role in Project |
|----------|------------|-----------------|
| Language | Python 3 | Core application and ML pipeline |
| Web framework | Flask | HTTP routes, templates, REST APIs |
| Data processing | Pandas, NumPy | CSV loading, cleaning, feature tables |
| Machine learning | Scikit-learn | `TfidfVectorizer`, `NearestNeighbors`, `KNeighborsClassifier`, metrics, `KFold` |
| Visualization | Matplotlib | Confusion matrix, metric bar chart, region/rating plots |
| Frontend | HTML5, CSS3, JavaScript | Responsive UI, canvas charts, autocomplete |
| Data source | TMDB / MovieLens–style CSV | `data/movies.csv` catalog |
| Optional API | TMDB API (`requests`) | Poster enrichment via `refresh_posters.py` |
| Version control | Git / GitHub | Source hosting and submission link |

---

## 3. DATASET DESCRIPTION

### Source
Primary file: `data/movies.csv` (bundled catalog inspired by **MovieLens** and **TMDB** metadata). The loader also supports regenerating a 7,500+ row academic fallback if the file is missing or too small.

### Size and Features
| Property | Value |
|----------|--------|
| **Records** | 9,742 movies |
| **Features (columns)** | 11: `movie_id`, `title`, `poster`, `synopsis`, `cast`, `genre`, `release_year`, `rating`, `language`, `runtime`, `region` |
| **Cleaned output** | `data/cleaned_movies.csv` (after preprocessing) |

### Preprocessing Steps
1. Load CSV via `MovieDataLoader`  
2. Drop duplicate rows (`title` + `release_year`)  
3. Fill missing values; coerce numeric `release_year`, `rating`, `runtime`  
4. Fix synopsis text and poster URLs (`PosterResolver`)  
5. Build combined text feature `clean_text` from title, synopsis, cast, genre, language, region  
6. Persist cleaned dataset for inspection and report evidence  

### Train / Test Split (Evaluation)
For **model evaluation** (region proxy classification on TF-IDF vectors):
- Subset: first **2,000** movies (fixed cap in `evaluation.py`)  
- Split: **75% train / 25% test**, `random_state=42`, stratified by region when possible  
- Cross-validation: **5-fold**, `shuffle=True`, `random_state=42`  

*Note: The live recommender uses the **full catalog** for KNN similarity search; the split applies only to the supervised evaluation proxy.*

### Sample Row

| movie_id | title | genre | release_year | rating | language | runtime | region |
|----------|-------|-------|--------------|--------|----------|---------|--------|
| 1 | Toy Story | Adventure\|Animation\|Children\|Comedy\|Fantasy | 1995 | 8.3 | English | 83 | Hollywood |

*Full row also includes `poster`, `synopsis`, and `cast` columns in the CSV.*

---

## 4. ML MODEL EXPLANATION

### Algorithm Chosen
**Content-based filtering** with:
1. **TF-IDF** (`TfidfVectorizer`, `max_features=12000`, English stop words)  
2. **KNN** (`NearestNeighbors`, `metric="cosine"`, `algorithm="brute"`, `n_neighbors=11`)

### Reason for Selection
| Requirement | Why KNN + TF-IDF fits |
|-------------|-------------------------|
| No user–item rating matrix required | Works on movie metadata alone (cold-start friendly) |
| Interpretable “similar to X” results | Neighbors are explicit; similarity = \(1 - \text{cosine distance}\) |
| Text-heavy features | TF-IDF captures genre/cast/plot terms in synopsis and tags |
| Moderate catalog size (~10k) | Brute-force cosine KNN is fast enough at this scale |
| Simple AI Lab scope | One clear pipeline: text → vectors → neighbors |

Alternatives such as collaborative filtering need large user rating data; deep learning needs more compute and data. KNN on TF-IDF is a standard, teachable baseline for metadata recommenders.

### Training Process
1. `MoviePreprocessor.preprocess()` builds `clean_text` per movie  
2. `vectorizer.fit_transform(clean_text)` → sparse TF-IDF matrix  
3. `knn_model.fit(tfidf_matrix)` indexes all movies  
4. At query time: locate movie index (exact title or nearest text match)  
5. `kneighbors()` returns top-N similar movies; optional filters re-rank candidates  

Evaluation uses a related **KNeighborsClassifier** (`k=7`, cosine) to predict **region** from TF-IDF vectors—a proxy task that measures how well metadata vectors separate catalog structure.

---

## 5. SYSTEM ARCHITECTURE

End-to-end data flow:

```text
User Input (browser)
    → Flask UI (ui.py / templates)
    → MovieRecommendationService (recommender.py)
    → KNNRecommender (model.py)
        → Preprocessing (preprocess.py) → movies.csv
        → TF-IDF + NearestNeighbors
    → Similar movies + similarity scores
    → HTML results / JSON APIs / Matplotlib & canvas charts
```

### Architecture Diagram *(required)*

Embed in PDF/Word from project file:

![System Architecture](architecture.svg)

*Layers: **Presentation** (Browser, Templates, REST, Charts) → **Application** (Flask routes, Recommendation service) → **ML** (Preprocessor, TF-IDF, KNN) → **Data** (CSV, cleaned catalog, poster cache) → **Output** (recommendations, metrics, graphs).*

---

## 6. SCREENSHOTS *(at least 3 annotated)*

> **Action required:** Run `python main.py`, open `http://127.0.0.1:5000`, capture screenshots, and paste below before submission. Suggested filenames: `screenshots/01_home.png`, `02_search.png`, `03_results.png`.

### Screenshot 1 — Input / Home Screen
**[Insert: Home page with hero banner, movie grid, and filter bar]**

*Annotation:* User lands on Cinephile World; catalog and filters (genre, region, year, language, rating) narrow browse results before search.

### Screenshot 2 — Processing / Search
**[Insert: Autocomplete dropdown while typing a movie title]**

*Annotation:* Live autocomplete (`/api/autocomplete`) suggests titles from the trained index; user selects e.g. “Inception” and clicks Recommend.

### Screenshot 3 — Results / Output
**[Insert: Movie details page with poster, metadata, and 10 KNN recommendations with similarity %]**

*Annotation:* System displays selected movie and top-10 similar titles ranked by cosine similarity; optional filters applied in the same view.

### Screenshot 4 *(optional)* — Metrics Dashboard
**[Insert: `/metrics` page with Accuracy/Precision/Recall/F1 cards and charts]**

*Annotation:* Academic metrics and Matplotlib/canvas charts prove evaluation requirements.

---

## 7. RESULTS & EVALUATION

### Methodology
- **Proxy task:** Predict movie `region` from TF-IDF vectors using `KNeighborsClassifier` (k=7, cosine).  
- **Metrics:** Accuracy, weighted Precision, Recall, F1-score.  
- **Stability:** `random_state=42` for train/test split and 5-fold CV.  
- **Runs:** Five folds = five independent evaluation runs (required minimum).

### Generate Exact Numbers on Your Machine
```bash
pip install -r requirements.txt
python generate_report_metrics.py
```
This writes `report/evaluation_results.txt` and charts under `report/charts/`.

### Five Evaluation Runs (5-Fold Cross-Validation)

> **Replace the table below** with output from `generate_report_metrics.py` after you run it once.

| Run | Accuracy | Precision | Recall | F1-Score |
|-----|----------|-----------|--------|----------|
| 1 | *[run script]* | *[run script]* | *[run script]* | *[run script]* |
| 2 | *[run script]* | *[run script]* | *[run script]* | *[run script]* |
| 3 | *[run script]* | *[run script]* | *[run script]* | *[run script]* |
| 4 | *[run script]* | *[run script]* | *[run script]* | *[run script]* |
| 5 | *[run script]* | *[run script]* | *[run script]* | *[run script]* |
| **Mean ± Std (Accuracy)** | ***[mean] ± [std]*** | — | — | — |

### Hold-Out Test Set (25%)

| Metric | Value |
|--------|--------|
| Accuracy | *[from script]* |
| Precision | *[from script]* |
| Recall | *[from script]* |
| F1-Score | *[from script]* |

### Evaluation Charts *(Matplotlib)*

After running `generate_report_metrics.py`, include these figures in the report:

| Figure | File | Description |
|--------|------|-------------|
| Metric scores | `report/charts/evaluation_metrics.png` | Bar chart: Accuracy, Precision, Recall, F1 |
| Confusion matrix | `report/charts/confusion_matrix.png` | Region classification errors |
| Catalog coverage | `report/charts/movies_by_region.png` | Movies per region |
| Rating distribution | `report/charts/rating_distribution.png` | Histogram of ratings |

### Recommendation Quality (Illustrative)
For query **“Inception”**, the engine returns neighbors sharing Sci-Fi / Thriller / Action metadata (e.g. *Interstellar*, *The Dark Knight*) with similarity scores typically in the **high 70–90%** range on cosine-derived scale—visible in the GUI per recommendation card.

---

## 8. GITHUB LINK

| Item | Details |
|------|---------|
| **Repository URL** | *[Paste your public GitHub URL here, e.g. https://github.com/username/movie-recommendation-system]* |
| **Verification** | Repository must be **public**; README includes install/run steps; grader can clone and run `python main.py` |

**Before submitting:** Open the URL in an incognito browser and confirm the link works without login.

---

## APPENDIX — HOW TO RUN THE PROJECT

```bash
cd movie_recommendation_system
pip install -r requirements.txt
python main.py
```

Open: `http://127.0.0.1:5000`  
Metrics page: `http://127.0.0.1:5000/metrics`

---

*Document version: aligned with Cinephile World codebase (KNN + TF-IDF, Flask GUI, 9,742-movie catalog).*
