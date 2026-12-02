"""Data preprocessing pipeline strictly following syllabus stages:
Data Cleaning, Data Integration, Data Transformation, Data Reduction,
Feature Scaling (Normalization & Standardization), and Train/Test Splitting.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data"


@dataclass(frozen=True)
class PreparedDataset:
    """Train/test feature matrices, targets, scalers, and lookup tables."""

    movies: pd.DataFrame
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    X_train: np.ndarray
    X_test: np.ndarray
    y_train_reg: np.ndarray
    y_test_reg: np.ndarray
    y_train_clf: np.ndarray
    y_test_clf: np.ndarray
    feature_names: list[str]
    scaler: MinMaxScaler | StandardScaler
    scaling_method: str
    user_stats: pd.DataFrame
    movie_stats: pd.DataFrame
    global_mean: float


def load_raw_data(data_dir: Path | str = DEFAULT_DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw movies.csv and ratings.csv files."""
    data_path = Path(data_dir)
    movies_path = data_path / "movies.csv"
    ratings_path = data_path / "ratings.csv"
    if not movies_path.exists() or not ratings_path.exists():
        raise FileNotFoundError(f"Expected movies.csv and ratings.csv inside {data_path}")
    return pd.read_csv(movies_path), pd.read_csv(ratings_path)


def clean_data(
    movies: pd.DataFrame, ratings: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Data Cleaning: drop invalid/missing records, enforce types, and deduplicate."""
    m = movies.copy()
    m = m.dropna(subset=["movieId", "title"]).drop_duplicates(subset=["movieId"])
    m["movieId"] = m["movieId"].astype(int)
    m["title"] = m["title"].astype(str).str.strip()
    m["genres"] = m["genres"].fillna("(no genres listed)").astype(str)

    r = ratings.copy()
    r = r.dropna(subset=["userId", "movieId", "rating"])
    r["userId"] = r["userId"].astype(int)
    r["movieId"] = r["movieId"].astype(int)
    r["rating"] = pd.to_numeric(r["rating"], errors="coerce")
    r = r.dropna(subset=["rating"])
    r = r[(r["rating"] >= 0.5) & (r["rating"] <= 5.0)]
    # Keep latest rating if duplicate (userId, movieId) pairs exist
    if "timestamp" in r.columns:
        r = r.sort_values("timestamp")
    r = r.drop_duplicates(subset=["userId", "movieId"], keep="last").reset_index(drop=True)
    return m.reset_index(drop=True), r


def transform_movies(movies: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Data Transformation: extract release_year and one-hot encode movie genres."""
    m = movies.copy()
    years = pd.to_numeric(m["title"].str.extract(r"\((\d{4})\)\s*$")[0], errors="coerce")
    median_year = float(years.median()) if years.notna().any() else 2000.0
    m["release_year"] = years.fillna(median_year).astype(float)

    genre_dummies = m["genres"].str.get_dummies(sep="|")
    if "(no genres listed)" in genre_dummies.columns and len(genre_dummies.columns) > 1:
        genre_dummies = genre_dummies.drop(columns=["(no genres listed)"])
    genre_dummies = genre_dummies.add_prefix("genre_")
    genre_cols = list(genre_dummies.columns)

    transformed = pd.concat([m.reset_index(drop=True), genre_dummies.reset_index(drop=True)], axis=1)
    return transformed, genre_cols


def integrate_data(movies_transformed: pd.DataFrame, ratings: pd.DataFrame) -> pd.DataFrame:
    """Data Integration: merge cleaned ratings with transformed movie metadata."""
    merged = ratings.merge(movies_transformed, on="movieId", how="inner")
    merged["liked"] = (merged["rating"] >= 3.5).astype(int)
    return merged


def reduce_data(
    integrated: pd.DataFrame,
    min_user_ratings: int = 50,
    min_movie_ratings: int = 50,
) -> pd.DataFrame:
    """Data Reduction: retain active users and frequently rated movies (> threshold)."""
    user_counts = integrated.groupby("userId")["rating"].count()
    movie_counts = integrated.groupby("movieId")["rating"].count()

    active_users = user_counts[user_counts > min_user_ratings].index
    popular_movies = movie_counts[movie_counts > min_movie_ratings].index

    reduced = integrated[
        integrated["userId"].isin(active_users) & integrated["movieId"].isin(popular_movies)
    ].copy()
    return reduced.reset_index(drop=True)


def split_dataset(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Splitting dataset into Training and Testing sets (stratified on liked label)."""
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["liked"] if "liked" in df.columns and df["liked"].nunique() > 1 else None,
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def compute_aggregate_stats(
    train_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Compute user and movie rating statistics strictly on the training split."""
    global_mean = float(train_df["rating"].mean())
    user_stats = (
        train_df.groupby("userId")["rating"]
        .agg(user_avg_rating="mean", user_rating_count="count")
        .reset_index()
    )
    movie_stats = (
        train_df.groupby("movieId")["rating"]
        .agg(movie_avg_rating="mean", movie_rating_count="count")
        .reset_index()
    )
    return user_stats, movie_stats, global_mean


def attach_features(
    df: pd.DataFrame,
    user_stats: pd.DataFrame,
    movie_stats: pd.DataFrame,
    global_mean: float,
    genre_cols: list[str],
) -> tuple[np.ndarray, list[str]]:
    """Join training-derived user/movie statistics with movie metadata features."""
    enriched = df.merge(user_stats, on="userId", how="left").merge(
        movie_stats, on="movieId", how="left"
    )
    enriched["user_avg_rating"] = enriched["user_avg_rating"].fillna(global_mean)
    enriched["user_rating_count"] = enriched["user_rating_count"].fillna(0.0)
    enriched["movie_avg_rating"] = enriched["movie_avg_rating"].fillna(global_mean)
    enriched["movie_rating_count"] = enriched["movie_rating_count"].fillna(0.0)

    feature_names = [
        "user_avg_rating",
        "user_rating_count",
        "movie_avg_rating",
        "movie_rating_count",
        "release_year",
        *genre_cols,
    ]
    return enriched[feature_names].to_numpy(dtype=np.float64), feature_names


def scale_features(
    X_train: np.ndarray,
    X_test: np.ndarray,
    method: str = "standardization",
) -> tuple[np.ndarray, np.ndarray, MinMaxScaler | StandardScaler]:
    """Feature Scaling via Normalization (MinMaxScaler) or Standardization (StandardScaler)."""
    if method == "normalization":
        scaler: MinMaxScaler | StandardScaler = MinMaxScaler()
    elif method == "standardization":
        scaler = StandardScaler()
    else:
        raise ValueError("scaling method must be 'normalization' or 'standardization'")

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler


def prepare_dataset(
    data_dir: Path | str = DEFAULT_DATA_DIR,
    min_user_ratings: int = 50,
    min_movie_ratings: int = 50,
    test_size: float = 0.2,
    scaling_method: str = "standardization",
    random_state: int = 42,
) -> PreparedDataset:
    """Execute the full syllabus preprocessing pipeline end-to-end."""
    raw_movies, raw_ratings = load_raw_data(data_dir)
    movies_clean, ratings_clean = clean_data(raw_movies, raw_ratings)
    movies_transformed, genre_cols = transform_movies(movies_clean)
    integrated = integrate_data(movies_transformed, ratings_clean)
    reduced = reduce_data(
        integrated,
        min_user_ratings=min_user_ratings,
        min_movie_ratings=min_movie_ratings,
    )
    train_df, test_df = split_dataset(reduced, test_size=test_size, random_state=random_state)

    user_stats, movie_stats, global_mean = compute_aggregate_stats(train_df)
    # Out-of-fold target statistics prevent a training row from encoding its own rating.
    if len(train_df) < 2:
        raise ValueError("At least two training interactions are required")
    X_train_raw = None
    for fit_idx, held_idx in KFold(n_splits=min(5, len(train_df)), shuffle=True, random_state=random_state).split(train_df):
        fold_users, fold_movies, fold_mean = compute_aggregate_stats(train_df.iloc[fit_idx])
        fold_features, feature_names = attach_features(train_df.iloc[held_idx], fold_users, fold_movies, fold_mean, genre_cols)
        if X_train_raw is None:
            X_train_raw = np.empty((len(train_df), len(feature_names)))
        X_train_raw[held_idx] = fold_features
    X_test_raw, _ = attach_features(
        test_df, user_stats, movie_stats, global_mean, genre_cols
    )
    X_train, X_test, scaler = scale_features(X_train_raw, X_test_raw, method=scaling_method)

    return PreparedDataset(
        movies=movies_transformed,
        train_df=train_df,
        test_df=test_df,
        X_train=X_train,
        X_test=X_test,
        y_train_reg=train_df["rating"].to_numpy(dtype=np.float64),
        y_test_reg=test_df["rating"].to_numpy(dtype=np.float64),
        y_train_clf=train_df["liked"].to_numpy(dtype=int),
        y_test_clf=test_df["liked"].to_numpy(dtype=int),
        feature_names=feature_names,
        scaler=scaler,
        scaling_method=scaling_method,
        user_stats=user_stats,
        movie_stats=movie_stats,
        global_mean=global_mean,
    )
