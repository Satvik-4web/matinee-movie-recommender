"""Recommendation scoring using supervised syllabus models (Regression, Classification, ANN)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from .preprocessing import PreparedDataset, attach_features


def recommend_for_user_with_model(
    dataset: PreparedDataset,
    model: BaseEstimator,
    user_id: int,
    n: int = 10,
    mode: str = "classification",
) -> pd.DataFrame:
    """Rank unseen popular movies for user_id using a fitted regressor, classifier, or ANN."""
    if mode not in {"classification", "regression"}:
        raise ValueError("mode must be 'classification' or 'regression'")

    all_interactions = pd.concat([dataset.train_df, dataset.test_df], ignore_index=True)
    seen_movie_ids = set(
        all_interactions.loc[all_interactions["userId"] == user_id, "movieId"]
        .astype(int)
        .tolist()
    )
    popular_movie_ids = set(dataset.movie_stats["movieId"].astype(int).tolist())
    candidate_ids = sorted(popular_movie_ids - seen_movie_ids)
    if not candidate_ids:
        return pd.DataFrame(columns=["movieId", "title", "genres", "score"])

    candidates = dataset.movies[dataset.movies["movieId"].isin(candidate_ids)].copy()
    candidates["userId"] = int(user_id)

    genre_cols = [c for c in dataset.feature_names if c.startswith("genre_")]
    X_cand_raw, _ = attach_features(
        candidates,
        dataset.user_stats,
        dataset.movie_stats,
        dataset.global_mean,
        genre_cols,
    )
    X_cand = dataset.scaler.transform(X_cand_raw)

    if mode == "classification":
        if hasattr(model, "predict_proba"):
            scores = model.predict_proba(X_cand)[:, 1]
        else:
            scores = model.predict(X_cand).astype(np.float64)
    else:
        scores = np.clip(model.predict(X_cand), 0.5, 5.0)

    candidates["score"] = scores
    return (
        candidates[["movieId", "title", "genres", "score"]]
        .sort_values("score", ascending=False)
        .head(n)
        .reset_index(drop=True)
    )
