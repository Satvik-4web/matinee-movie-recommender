# Matinee

Movie discovery with a Flask frontend and a separate machine-learning CLI laboratory.

## Run locally

Requires Python 3.10 or newer. From this directory:

```bash
python -m pip install -r requirements.txt
python web_app.py
```

Open http://127.0.0.1:8502. The included CSV files are sufficient; startup does not download metadata or load a pickle. First startup builds a sparse TF-IDF index locally.

## What the web app does

- Searches all 10,781 bundled catalog records, including films without posters or ratings.
- Finds similar films using TF-IDF content vectors, cosine similarity, a regional-industry bonus, and a small observed-rating bonus for ordering.
- Displays **Similarity 0–100** as the actual cosine similarity times 100. This is not a predicted probability or recommendation accuracy.
- Derives audience ratings and counts only from the 105,339 recorded interactions in `data/ratings.csv`. Films without interactions show **Not rated**.
- Uses **Global** and language `und` (undetermined) for original records whose language/industry is unverified. Known regional labels are retained; metadata still needs broader verification. Global does not mean Hollywood or English.
- Shows local metadata and cached fields; missing posters use generated SVG artwork. Runtime does not resolve missing metadata from Wikipedia.

One duplicate Lagaan record was merged while preserving the rated movie ID. No new ratings were fabricated. `scripts/repair_catalog.py` reproducibly reconciles these bundled data corrections.

## ML laboratory

```bash
python main.py --scaling standardization --activation relu --user-id 1 --top-n 5 --skip-plots
```

This independently trains regression, classification/ANN, clustering and association-rule models. These models are **not** the engine used by the web UI. Remove `--skip-plots` to generate charts in `outputs/`.

## Layout

- `web_app.py`: Flask routes and input validation
- `main.py`: ML training and evaluation CLI
- `src/movie_recommender/`: preprocessing, models, discovery and catalog utilities
- `templates/index.html`: page template
- `static/`: CSS and JavaScript
- `data/`: bundled movies, catalog and recorded ratings
- `scripts/repair_catalog.py`: offline data reconciliation
- `tests/test_app.py`: API, catalog and score regression tests

The optional catalog builder can fetch Wikipedia metadata and export a sparse artifact. It is not invoked by normal app startup. Its scraping heuristics are not a verified metadata provider.

## Tests

```bash
python -m pytest -q
```

## API

| Endpoint | Purpose |
| --- | --- |
| `/api/home` | Featured film and curated sections |
| `/api/movies?industry=All&genre=All&q=&limit=16` | Filtered catalog |
| `/api/search?q=Balto&limit=8` | Title autocomplete |
| `/api/recommend/1?limit=16` | Similar films |
| `/api/movie/1` | Details and similar titles |
| `/api/poster/1?fallback=1` | SVG fallback poster |

Limits must be positive integers. Invalid values return JSON with HTTP 400; large valid values are capped. Missing movie details/recommendations return 404.

## Offline evaluation (no personalization feature)

From the inner `matinee-movie-recommender` folder, run:

```bash
python evaluate.py
```

Open `evaluation_results/Evaluation-Report.md` for measured recommendation and supervised-model comparisons. The folder also contains raw CSV/JSON results and a PNG chart. `python evaluate.py --ranking-only` skips supervised training.

Ranking evaluation uses a global chronological holdout, training-only popularity/rating statistics, the latest previously liked film as the seed, and all unseen catalog films as candidates. Precision@10, Recall@10, NDCG@10, hit rate and catalog coverage are reported against popularity and random baselines. Only 25 users qualify in the bundled dataset; these results are preliminary and do not establish general recommendation quality. The measured popularity baseline outperforms the content recommender on this protocol.
