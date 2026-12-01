"""Visualization helpers for EDA, Regression, Classification, and Clustering."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .classification import ClassificationReport
from .clustering import ClusterSummary
from .regression import RegressionReport


def generate_syllabus_plots(
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
    reg_reports: list[RegressionReport],
    clf_reports: list[ClassificationReport],
    cluster_summary: ClusterSummary,
    output_dir: Path | str,
) -> list[Path]:
    """Generate and save syllabus project plots to output_dir."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved: list[Path] = []

    # 1. Rating Distribution & Top 10 Rated Movies
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    counts = ratings["rating"].value_counts().sort_index()
    axes[0].bar(counts.index.astype(str), counts.values, color="steelblue")
    axes[0].set_title("Rating Distribution")
    axes[0].set_xlabel("Rating")
    axes[0].set_ylabel("Count")

    top_movies = (
        ratings.groupby("movieId")["rating"]
        .count()
        .reset_index(name="views")
        .merge(movies[["movieId", "title"]], on="movieId", how="left")
        .sort_values("views", ascending=False)
        .head(10)
    )
    sns.barplot(data=top_movies, x="views", y="title", color="steelblue", ax=axes[1])
    axes[1].set_title("Top 10 Most Rated Movies")
    axes[1].set_xlabel("Number of Ratings")
    axes[1].set_ylabel("")
    fig.tight_layout()
    p1 = out / "data_overview.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. Regression Models Performance (RMSE & R-Square)
    reg_df = pd.DataFrame([r.__dict__ for r in reg_reports])
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    sns.barplot(data=reg_df, x="rmse", y="model_name", color="coral", ax=axes[0])
    axes[0].set_title("Regression Models: RMSE (Lower is Better)")
    axes[0].set_xlabel("RMSE")
    axes[0].set_ylabel("")

    sns.barplot(data=reg_df, x="r2", y="model_name", color="seagreen", ax=axes[1])
    axes[1].set_title("Regression Models: R-Square (Higher is Better)")
    axes[1].set_xlabel("R-Square")
    axes[1].set_ylabel("")
    fig.tight_layout()
    p2 = out / "regression_comparison.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3. Classification Models Performance (Accuracy, Sensitivity, Specificity, Precision)
    clf_df = pd.DataFrame([c.__dict__ for c in clf_reports])
    melted = clf_df.melt(
        id_vars="model_name",
        value_vars=["accuracy", "sensitivity", "specificity", "precision"],
        var_name="metric",
        value_name="score",
    )
    fig, ax = plt.subplots(figsize=(12, 5.5))
    sns.barplot(data=melted, x="score", y="model_name", hue="metric", ax=ax)
    ax.set_title("Classification Models: Accuracy, Sensitivity, Specificity & Precision")
    ax.set_xlabel("Score")
    ax.set_ylabel("")
    ax.set_xlim(0, 1.05)
    fig.tight_layout()
    p3 = out / "classification_comparison.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    # 4. Clustering Scatter (Average Rating vs Rating Count colored by Cluster)
    cdf = cluster_summary.movie_clusters
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.scatterplot(
        data=cdf,
        x="movie_rating_count",
        y="movie_avg_rating",
        hue="cluster",
        palette="tab10",
        alpha=0.8,
        ax=ax,
    )
    ax.set_title(f"Movie Clusters ({cluster_summary.method.upper()})")
    ax.set_xlabel("Movie Rating Count")
    ax.set_ylabel("Average Movie Rating")
    fig.tight_layout()
    p4 = out / "movie_clusters.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4)

    return saved
