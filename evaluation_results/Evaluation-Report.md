# Matinee: measured evaluation

## Recommendation ranking

Global chronological split: 84,271 training ratings and 21,068 test ratings. Cutoff: 2011-03-14 15:56:40+00:00. Eligible users: 25 of 157 with test interactions.

| Method | Precision@10 | Recall@10 | NDCG@10 | Hit rate@10 | Catalog coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Popularity | 0.1160 | 0.0098 | 0.1216 | 0.4000 | 0.0082 |
| TF-IDF cosine | 0.0080 | 0.0001 | 0.0122 | 0.0400 | 0.0195 |
| Matinee ranking | 0.0160 | 0.0007 | 0.0194 | 0.1200 | 0.0189 |
| Random | 0.0080 | 0.0004 | 0.0122 | 0.0800 | 0.0224 |

Matinee minus popularity NDCG@10: -0.1022. These are measured results, not a claim that the content model beats the baseline.

![Ranking comparison](ranking_comparison.png)

## How to interpret this

- Precision@10: fraction of ten returned films that are held-out likes.
- Recall@10: fraction of a user’s held-out likes recovered in those ten films.
- NDCG@10: rewards placing held-out likes nearer the top (binary relevance).
- Hit rate@10: fraction of users receiving at least one held-out liked film.
- Coverage: distinct recommended films divided by the union of eligible candidate films.
- Only a small cohort qualifies in this dataset (25 users in the bundled run). Treat these as preliminary results, not broad quality claims.
- Per-user CSV and JSON include reproducible metrics and bootstrap intervals. Intervals are descriptive; no significance test is claimed.

## Protocol and limitations

- Each query uses only the latest previously liked film. This evaluates the existing similar-film engine; no user-profile feature was added.
- At least five training interactions, one training like, and one unseen held-out like are required. Users failing this criterion are excluded.
- All catalog films compete; only training-seen films are removed. There is no easy sampled-negative candidate set.
- Popularity counts and Matinee rating bonuses are recomputed from training data only. Static text features contain no held-out rating statistics.
- Full present-day catalog metadata is available at training time (transductive evaluation), including films with no training interactions. This is not a historical deployment simulation.
- Missing ratings are treated as non-relevance, although users may like those films. Sparse historical ratings and weak metadata limit this benchmark.
- No click-through, live-user satisfaction, or regional-language quality claims are supported by these offline metrics.

## Separate supervised ML laboratory

These models are not used by the website. They use the existing random stratified 80/20 split after active-user/movie filtering, not the chronological ranking split above. User/movie aggregates and scalers use only the training split. Training-row averages include their own target rating, so out-of-fold target encoding would improve the training protocol. No test labels enter these aggregates.

| Regressor | RMSE | MAE | R² |
| --- | ---: | ---: | ---: |
| Simple Linear Regression | 0.9061 | 0.7029 | 0.1452 |
| Multiple Linear Regression | 0.8220 | 0.6283 | 0.2964 |
| Polynomial Regression (deg=2) | 0.8193 | 0.6265 | 0.3012 |
| Ridge Regularization (L2) | 0.8220 | 0.6283 | 0.2964 |
| Lasso Regularization (L1) | 0.8223 | 0.6291 | 0.2959 |
| ANN Regressor (relu) | 0.8238 | 0.6300 | 0.2934 |

| Classifier | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.7602 | 0.7865 | 0.8952 | 0.8373 |
| Decision Tree (Entropy) | 0.7532 | 0.7756 | 0.9033 | 0.8346 |
| Decision Tree (Gini) | 0.7551 | 0.7774 | 0.9035 | 0.8357 |
| Random Forest | 0.7605 | 0.7834 | 0.9018 | 0.8385 |
| Naive Bayes | 0.6895 | 0.8171 | 0.7082 | 0.7587 |
| K-Nearest Neighbours (K=15) | 0.7482 | 0.7779 | 0.8884 | 0.8295 |
| Support Vector Machine (SVM) | 0.7521 | 0.7665 | 0.9209 | 0.8367 |
| ANN Classifier (relu) | 0.7593 | 0.7825 | 0.9015 | 0.8378 |

## Reproduce

```bash
python evaluate.py
python -m pytest -q
```

Use `python evaluate.py --ranking-only` to skip supervised training. Outputs are written to `evaluation_results/`. Fixed random seed: 42. Dependencies and versions are recorded in `environment.json`.