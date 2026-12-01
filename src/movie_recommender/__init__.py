"""Movie Recommendation System built strictly with the ML course syllabus methods."""

from .association_rules import (
    AssociationRule,
    apriori_frequent_itemsets,
    build_liked_baskets,
    generate_association_rules,
    naive_frequent_itemsets,
    recommend_from_rules,
)
from .classification import (
    ClassificationReport,
    build_classification_models,
    evaluate_classification,
    train_and_evaluate_classifiers,
)
from .clustering import (
    ClusterSummary,
    fit_movie_clusters,
    recommend_from_clusters,
)
from .preprocessing import (
    PreparedDataset,
    clean_data,
    integrate_data,
    load_raw_data,
    prepare_dataset,
    reduce_data,
    scale_features,
    split_dataset,
    transform_movies,
)
from .recommender import recommend_for_user_with_model
from .regression import (
    RegressionReport,
    build_regression_models,
    evaluate_regression,
    train_and_evaluate_regressors,
)

__all__ = [
    "AssociationRule",
    "ClassificationReport",
    "ClusterSummary",
    "PreparedDataset",
    "RegressionReport",
    "apriori_frequent_itemsets",
    "build_classification_models",
    "build_liked_baskets",
    "build_regression_models",
    "clean_data",
    "evaluate_classification",
    "evaluate_regression",
    "fit_movie_clusters",
    "generate_association_rules",
    "integrate_data",
    "load_raw_data",
    "naive_frequent_itemsets",
    "prepare_dataset",
    "recommend_for_user_with_model",
    "recommend_from_clusters",
    "recommend_from_rules",
    "reduce_data",
    "scale_features",
    "split_dataset",
    "train_and_evaluate_classifiers",
    "train_and_evaluate_regressors",
    "transform_movies",
]
