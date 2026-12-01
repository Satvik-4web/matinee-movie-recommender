"""CLI laboratory & recommendation pipeline implementing all syllabus ML methods."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from movie_recommender.association_rules import (
    apriori_frequent_itemsets,
    build_liked_baskets,
    generate_association_rules,
    naive_frequent_itemsets,
    recommend_from_rules,
)
from movie_recommender.classification import train_and_evaluate_classifiers
from movie_recommender.clustering import fit_movie_clusters, recommend_from_clusters
from movie_recommender.preprocessing import clean_data, load_raw_data, prepare_dataset
from movie_recommender.recommender import recommend_for_user_with_model
from movie_recommender.regression import train_and_evaluate_regressors
from movie_recommender.visualization import generate_syllabus_plots


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Movie Recommendation System using ML Syllabus Methods Only"
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument(
        "--scaling",
        choices=["standardization", "normalization"],
        default="standardization",
    )
    parser.add_argument(
        "--activation",
        choices=["relu", "logistic", "tanh"],
        default="relu",
        help="Activation function for ANN Regressor and ANN Classifier",
    )
    parser.add_argument("--user-id", type=int, default=1)
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--skip-plots", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # 1. Data Pre-processing
    raw_movies, raw_ratings = load_raw_data(args.data_dir)
    movies_clean, ratings_clean = clean_data(raw_movies, raw_ratings)
    dataset = prepare_dataset(
        data_dir=args.data_dir,
        min_user_ratings=50,
        min_movie_ratings=50,
        test_size=0.2,
        scaling_method=args.scaling,
        random_state=42,
    )
    print(
        f"Data Pre-processing ({args.scaling}): "
        f"train={len(dataset.train_df):,}, test={len(dataset.test_df):,}, "
        f"features={len(dataset.feature_names)}"
    )

    # 2. Regression & ANN Regressor
    reg_models, reg_reports = train_and_evaluate_regressors(
        dataset.X_train,
        dataset.y_train_reg,
        dataset.X_test,
        dataset.y_test_reg,
        feature_names=dataset.feature_names,
        activation=args.activation,
        random_state=42,
    )
    print("\n=== Regression Models (Predicting Rating 0.5 - 5.0) ===")
    for r in reg_reports:
        print(
            f"- {r.model_name:32s} | RMSE={r.rmse:.4f} | MAE={r.mae:.4f} "
            f"| Corr={r.correlation:.4f} | R2={r.r2:.4f}"
        )

    # 3. Classification & ANN Classifier
    clf_models, clf_reports = train_and_evaluate_classifiers(
        dataset.X_train,
        dataset.y_train_clf,
        dataset.X_test,
        dataset.y_test_clf,
        activation=args.activation,
        k_neighbors=15,
        random_state=42,
    )
    print("\n=== Classification Models (Predicting Liked: rating >= 3.5) ===")
    for c in clf_reports:
        print(
            f"- {c.model_name:32s} | Acc={c.accuracy:.4f} | Sens(Rec)={c.sensitivity:.4f} "
            f"| Spec={c.specificity:.4f} | Prec={c.precision:.4f} | F1={c.f1:.4f}"
        )

    # 4. Clustering (k-Means, Hierarchical, DBSCAN)
    kmeans_res = fit_movie_clusters(
        dataset.movies, ratings_clean, method="kmeans", n_clusters=8, min_movie_ratings=50
    )
    hier_res = fit_movie_clusters(
        dataset.movies, ratings_clean, method="hierarchical", n_clusters=8, min_movie_ratings=50
    )
    dbscan_res = fit_movie_clusters(
        dataset.movies, ratings_clean, method="dbscan", eps=2.5, min_samples=5, min_movie_ratings=50
    )
    print("\n=== Clustering Summary (Movies with >50 ratings) ===")
    for cs in (kmeans_res, hier_res, dbscan_res):
        print(
            f"- {cs.method:14s} | clusters={cs.n_clusters} | noise_points={cs.n_noise}"
        )

    # 5. Association Rules Learning (Naive & Apriori)
    baskets = build_liked_baskets(ratings_clean, min_rating=4.0, min_movie_ratings=50)
    naive_sets = naive_frequent_itemsets(baskets, min_support=0.15, max_length=2, max_items=25)
    apriori_sets = apriori_frequent_itemsets(baskets, min_support=0.12, max_length=3)
    rules = generate_association_rules(
        apriori_sets, movies_clean, min_confidence=0.60, min_lift=1.2
    )
    print(
        f"\n=== Association Rules Learning ({len(baskets)} user baskets) ===\n"
        f"- Naive frequent itemsets (top-25 items, min_sup=0.15): {len(naive_sets)}\n"
        f"- Apriori frequent itemsets (min_sup=0.12): {len(apriori_sets)}\n"
        f"- Extracted rules (min_conf=0.60, min_lift=1.2): {len(rules)}"
    )
    for idx, rule in enumerate(rules[:5], start=1):
        print(
            f"  {idx}. {rule.antecedent_titles} => {rule.consequent_titles} "
            f"(sup={rule.support:.3f}, conf={rule.confidence:.3f}, lift={rule.lift:.3f})"
        )

    # 6. Movie Recommendations for Target User using Syllabus Methods
    active_users = set(dataset.user_stats["userId"].astype(int).tolist())
    uid = args.user_id if args.user_id in active_users else min(active_users)
    liked_by_user = (
        ratings_clean[(ratings_clean["userId"] == uid) & (ratings_clean["rating"] >= 4.0)][
            "movieId"
        ]
        .astype(int)
        .tolist()
    )

    print(f"\n=== Top {args.top_n} Recommendations for User {uid} (Random Forest Classifier) ===")
    rf_recs = recommend_for_user_with_model(
        dataset, clf_models["Random Forest"], user_id=uid, n=args.top_n, mode="classification"
    )
    for row in rf_recs.itertuples(index=False):
        print(f"- {row.title} [{row.genres}] (P(like)={row.score:.3f})")

    print(f"\n=== Top {args.top_n} Recommendations for User {uid} (Ridge Regression) ===")
    ridge_recs = recommend_for_user_with_model(
        dataset,
        reg_models["Ridge Regularization (L2)"],
        user_id=uid,
        n=args.top_n,
        mode="regression",
    )
    for row in ridge_recs.itertuples(index=False):
        print(f"- {row.title} [{row.genres}] (pred_rating={row.score:.3f})")

    print(f"\n=== Top {args.top_n} Recommendations for User {uid} (k-Means Clustering) ===")
    cluster_recs = recommend_from_clusters(kmeans_res, liked_by_user, n=args.top_n)
    for row in cluster_recs.itertuples(index=False):
        print(
            f"- {row.title} [{row.genres}] (cluster={row.cluster}, avg={row.movie_avg_rating:.2f})"
        )

    print(f"\n=== Top {args.top_n} Recommendations for User {uid} (Apriori Association Rules) ===")
    rule_recs = recommend_from_rules(rules, set(liked_by_user), n=args.top_n)
    for row in rule_recs:
        print(
            f"- {row['title']} (conf={row['confidence']:.3f}, lift={row['lift']:.3f}, "
            f"via {row['triggered_by']})"
        )

    if not args.skip_plots:
        paths = generate_syllabus_plots(
            ratings_clean, movies_clean, reg_reports, clf_reports, kmeans_res, args.output_dir
        )
        print("\nSaved syllabus visualization plots:")
        for p in paths:
            print(f"- {p}")


if __name__ == "__main__":
    main()
