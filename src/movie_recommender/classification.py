"""Classification models and evaluation metrics from the syllabus:
Logistic Regression, Decision Tree (Information Gain / Entropy & Gini Index),
Random Forest, Naive Bayes, K-Nearest Neighbours (K-NN), Support Vector Machine (SVM),
ANN Classifier (ReLU / Sigmoid / Tanh), and Sensitivity, Specificity, Precision, Recall.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


@dataclass(frozen=True)
class ClassificationReport:
    """Evaluation metrics for binary like/dislike recommendation classification."""

    model_name: str
    accuracy: float
    sensitivity: float
    specificity: float
    precision: float
    recall: float
    f1: float
    tn: int
    fp: int
    fn: int
    tp: int


def build_classification_models(
    activation: str = "relu",
    k_neighbors: int = 15,
    random_state: int = 42,
) -> dict[str, BaseEstimator]:
    """Construct all syllabus classifiers keyed by name."""
    if activation not in {"relu", "logistic", "tanh"}:
        raise ValueError("activation must be 'relu', 'logistic' (sigmoid), or 'tanh'")

    return {
        "Logistic Regression": LogisticRegression(max_iter=500, random_state=random_state),
        "Decision Tree (Entropy)": DecisionTreeClassifier(
            criterion="entropy", max_depth=8, random_state=random_state
        ),
        "Decision Tree (Gini)": DecisionTreeClassifier(
            criterion="gini", max_depth=8, random_state=random_state
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, max_depth=12, n_jobs=-1, random_state=random_state
        ),
        "Naive Bayes": GaussianNB(),
        f"K-Nearest Neighbours (K={k_neighbors})": KNeighborsClassifier(
            n_neighbors=k_neighbors, n_jobs=-1
        ),
        "Support Vector Machine (SVM)": SVC(
            kernel="rbf", probability=True, random_state=random_state
        ),
        f"ANN Classifier ({activation})": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation=activation,
            max_iter=200,
            early_stopping=True,
            random_state=random_state,
        ),
    }


def evaluate_classification(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> ClassificationReport:
    """Compute Accuracy, Sensitivity (Recall), Specificity, Precision, F1, and confusion counts."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    accuracy = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    return ClassificationReport(
        model_name=model_name,
        accuracy=accuracy,
        sensitivity=sensitivity,
        specificity=specificity,
        precision=precision,
        recall=recall,
        f1=f1,
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
    )


def _fit_with_optional_cap(
    model: BaseEstimator,
    X_train: np.ndarray,
    y_train: np.ndarray,
    max_svm_samples: int,
    random_state: int,
) -> BaseEstimator:
    """Fit model, using a stratified subsample for kernel SVM on large training sets."""
    if isinstance(model, SVC) and len(X_train) > max_svm_samples:
        splitter = StratifiedShuffleSplit(
            n_splits=1, train_size=max_svm_samples, random_state=random_state
        )
        idx, _ = next(splitter.split(X_train, y_train))
        model.fit(X_train[idx], y_train[idx])
    else:
        model.fit(X_train, y_train)
    return model


def train_and_evaluate_classifiers(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    activation: str = "relu",
    k_neighbors: int = 15,
    max_svm_samples: int = 6000,
    random_state: int = 42,
) -> tuple[dict[str, BaseEstimator], list[ClassificationReport]]:
    """Train all syllabus classifiers and evaluate them on the test set."""
    models = build_classification_models(
        activation=activation,
        k_neighbors=k_neighbors,
        random_state=random_state,
    )
    reports: list[ClassificationReport] = []
    for name, model in models.items():
        _fit_with_optional_cap(model, X_train, y_train, max_svm_samples, random_state)
        preds = model.predict(X_test)
        reports.append(evaluate_classification(name, y_test, preds))
    return models, reports
