"""Clustering algorithms from the syllabus:
- Partitioned method: k-Means
- Hierarchical method: Agglomerative Clustering
- Density-based method: DBSCAN
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class ClusterSummary:
    """Cluster assignment result for movies."""

    method: str
    movie_clusters: pd.DataFrame
    n_clusters: int
    n_noise: int


def build_movie_clustering_table(
    movies_transformed: pd.DataFrame,
    ratings: pd.DataFrame,
    min_movie_ratings: int = 20,
) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Prepare scaled movie feature table for clustering (genres + rating stats + year)."""
    stats = (
        ratings.groupby("movieId")["rating"]
        .agg(movie_avg_rating="mean", movie_rating_count="count")
        .reset_index()
    )
    table = movies_transformed.merge(stats, on="movieId", how="inner")
    table = table[table["movie_rating_count"] > min_movie_ratings].reset_index(drop=True)
    if table.empty:
        raise ValueError("No movies meet the min_movie_ratings threshold for clustering.")

    genre_cols = [c for c in table.columns if c.startswith("genre_")]
    feature_cols = ["movie_avg_rating", "movie_rating_count", "release_year", *genre_cols]
    X_scaled = StandardScaler().fit_transform(table[feature_cols].to_numpy(dtype=np.float64))
    return table, X_scaled, feature_cols


def fit_movie_clusters(
    movies_transformed: pd.DataFrame,
    ratings: pd.DataFrame,
    method: str = "kmeans",
    n_clusters: int = 8,
    eps: float = 2.5,
    min_samples: int = 5,
    min_movie_ratings: int = 20,
    random_state: int = 42,
) -> ClusterSummary:
    """Cluster movies using k-Means (partitioned), Agglomerative (hierarchical), or DBSCAN."""
    table, X_scaled, _ = build_movie_clustering_table(
        movies_transformed, ratings, min_movie_ratings=min_movie_ratings
    )
    effective_k = min(n_clusters, len(table))

    if method == "kmeans":
        labels = KMeans(n_clusters=effective_k, n_init=10, random_state=random_state).fit_predict(
            X_scaled
        )
    elif method == "hierarchical":
        labels = AgglomerativeClustering(n_clusters=effective_k, linkage="ward").fit_predict(
            X_scaled
        )
    elif method == "dbscan":
        labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X_scaled)
    else:
        raise ValueError("method must be 'kmeans', 'hierarchical', or 'dbscan'")

    result = table[
        ["movieId", "title", "genres", "release_year", "movie_avg_rating", "movie_rating_count"]
    ].copy()
    result["cluster"] = labels.astype(int)

    unique_labels = set(labels.tolist())
    n_noise = int(np.sum(labels == -1))
    n_valid_clusters = len(unique_labels - {-1})

    return ClusterSummary(
        method=method,
        movie_clusters=result,
        n_clusters=n_valid_clusters,
        n_noise=n_noise,
    )


def recommend_from_clusters(
    cluster_summary: ClusterSummary,
    liked_movie_ids: list[int],
    n: int = 10,
) -> pd.DataFrame:
    """Recommend top-rated movies sharing clusters with the user's liked movies."""
    df = cluster_summary.movie_clusters
    seed_rows = df[df["movieId"].isin(liked_movie_ids) & (df["cluster"] != -1)]

    if seed_rows.empty:
        # Fall back to globally highest-rated popular movies outside noise
        candidates = df[(~df["movieId"].isin(liked_movie_ids)) & (df["cluster"] != -1)]
    else:
        preferred_clusters = seed_rows["cluster"].value_counts().index.tolist()
        candidates = df[
            df["cluster"].isin(preferred_clusters) & (~df["movieId"].isin(liked_movie_ids))
        ]

    return (
        candidates.sort_values(
            by=["movie_avg_rating", "movie_rating_count"], ascending=[False, False]
        )
        .head(n)
        .reset_index(drop=True)
    )
