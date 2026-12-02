# Matinee: measured evaluation

## Recommendation ranking

Global chronological split: 84,271 training ratings and 21,068 test ratings. Cutoff: 2011-03-14 15:56:40+00:00. Eligible users: 25 of 157 with test interactions.

| Method | Precision@10 | Recall@10 | NDCG@10 | Hit rate@10 | Catalog coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Popularity | 0.1160 | 0.0098 | 0.1216 | 0.4000 | 0.0082 |
| TF-IDF cosine | 0.0080 | 0.0001 | 0.0122 | 0.0400 | 0.0195 |
| Matinee ranking | 0.0160 | 0.0007 | 0.0194 | 0.1200 | 0.0189 |
| Random | 0.0080 | 0.0004 | 0.0122 | 0.0800 | 0.0224 |
| Profile content | 0.0080 | 0.0004 | 0.0144 | 0.0400 | 0.0111 |
| Collaborative | 0.1680 | 0.0390 | 0.1836 | 0.4800 | 0.0144 |
| Hybrid | 0.0880 | 0.0179 | 0.0906 | 0.3200 | 0.0160 |

Hybrid minus popularity NDCG@10: -0.0310. These are measured results, not a claim that the hybrid model beats the baseline.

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

- Single-seed methods use the latest training like; profile content, collaborative and hybrid use up to 20 recent training likes. Compare profile content and collaborative with hybrid as component ablations; single-seed methods receive less preference information.
- At least five training interactions, one training like, and one unseen held-out like are required. Users failing this criterion are excluded.
- All catalog films compete; only training-seen films are removed. There is no easy sampled-negative candidate set.
- Popularity counts and Matinee rating bonuses are recomputed from training data only. Static text features contain no held-out rating statistics.
- Full present-day catalog metadata is available at training time (transductive evaluation), including films with no training interactions. This is not a historical deployment simulation.
- Missing ratings are treated as non-relevance, although users may like those films. Sparse historical ratings and weak metadata limit this benchmark.
- No click-through, live-user satisfaction, or regional-language quality claims are supported by these offline metrics.

## Separate supervised ML laboratory

These models are not used by the website. They use the existing random stratified 80/20 split after active-user/movie filtering, not the chronological ranking split above. User/movie aggregates and scalers use only the training split. Training rows use five-fold out-of-fold target aggregates; test rows use full-training aggregates. No row uses its own target to build its training features. Active-user/movie filtering is based on the full interaction table, so this remains an exploratory warm-start benchmark.

| Regressor | RMSE | MAE | R² |
| --- | ---: | ---: | ---: |
| Simple Linear Regression | 0.9057 | 0.7032 | 0.1460 |
| Multiple Linear Regression | 0.8217 | 0.6272 | 0.2970 |
| Polynomial Regression (deg=2) | 0.8190 | 0.6252 | 0.3017 |
| Ridge Regularization (L2) | 0.8217 | 0.6272 | 0.2970 |
| Lasso Regularization (L1) | 0.8225 | 0.6298 | 0.2956 |
| ANN Regressor (relu) | 0.8283 | 0.6309 | 0.2857 |

| Classifier | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.7599 | 0.7771 | 0.9139 | 0.8400 |
| Decision Tree (Entropy) | 0.7483 | 0.7725 | 0.8999 | 0.8314 |
| Decision Tree (Gini) | 0.7452 | 0.7712 | 0.8963 | 0.8291 |
| Random Forest | 0.7582 | 0.7761 | 0.9126 | 0.8388 |
| Naive Bayes | 0.6933 | 0.8090 | 0.7267 | 0.7656 |
| K-Nearest Neighbours (K=15) | 0.7448 | 0.7731 | 0.8914 | 0.8281 |
| Support Vector Machine (SVM) | 0.7479 | 0.7579 | 0.9321 | 0.8360 |
| ANN Classifier (relu) | 0.7538 | 0.7723 | 0.9117 | 0.8362 |

## Reproduce

```bash
python evaluate.py
python -m pytest -q
```

Use `python evaluate.py --ranking-only` to skip supervised training. Outputs are written to `evaluation_results/`. Fixed random seed: 42. Dependencies and versions are recorded in `environment.json`.