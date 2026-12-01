"""Regression models and evaluation metrics from the syllabus:
Simple Linear Regression, Multiple Linear Regression, Polynomial Regression,
Regularization Methods (Ridge & Lasso), ANN Regressor (ReLU / Sigmoid / Tanh),
and evaluation via RMSE, MAE, Pearson Correlation, and R-Square.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures


@dataclass(frozen=True)
class RegressionReport:
    """Performance metrics for a regression model."""

    model_name: str
    rmse: float
    mae: float
    correlation: float
    r2: float


class SingleFeatureRegressor(BaseEstimator, RegressorMixin):
    """Simple Linear Regression fitted on a single selected column index."""

    def __init__(self, feature_index: int = 2) -> None:
        self.feature_index = feature_index
        self.model_ = LinearRegression()

    def fit(self, X: np.ndarray, y: np.ndarray) -> SingleFeatureRegressor:
        self.model_.fit(X[:, [self.feature_index]], y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict(X[:, [self.feature_index]])


class PolynomialFeatureSubsetRegressor(BaseEstimator, RegressorMixin):
    """Polynomial Regression applied to continuous features (avoids binary blowup)."""

    def __init__(self, degree: int = 2, n_continuous: int = 5) -> None:
        self.degree = degree
        self.n_continuous = n_continuous
        self.pipeline_ = Pipeline(
            [
                ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
                ("reg", LinearRegression()),
            ]
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> PolynomialFeatureSubsetRegressor:
        cols = min(self.n_continuous, X.shape[1])
        self.pipeline_.fit(X[:, :cols], y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        cols = min(self.n_continuous, X.shape[1])
        return self.pipeline_.predict(X[:, :cols])


def build_regression_models(
    feature_names: list[str],
    activation: str = "relu",
    random_state: int = 42,
) -> dict[str, BaseEstimator]:
    """Build all syllabus regression models keyed by human-readable name."""
    if activation not in {"relu", "logistic", "tanh"}:
        raise ValueError("activation must be 'relu', 'logistic' (sigmoid), or 'tanh'")

    movie_avg_idx = (
        feature_names.index("movie_avg_rating")
        if "movie_avg_rating" in feature_names
        else 0
    )
    return {
        "Simple Linear Regression": SingleFeatureRegressor(feature_index=movie_avg_idx),
        "Multiple Linear Regression": LinearRegression(),
        "Polynomial Regression (deg=2)": PolynomialFeatureSubsetRegressor(degree=2, n_continuous=5),
        "Ridge Regularization (L2)": Ridge(alpha=1.0, random_state=random_state),
        "Lasso Regularization (L1)": Lasso(alpha=0.01, random_state=random_state),
        f"ANN Regressor ({activation})": MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation=activation,
            max_iter=200,
            early_stopping=True,
            random_state=random_state,
        ),
    }


def evaluate_regression(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> RegressionReport:
    """Compute RMSE, MAE, Pearson Correlation, and R-Square."""
    clipped = np.clip(y_pred, 0.5, 5.0)
    rmse = float(root_mean_squared_error(y_true, clipped))
    mae = float(mean_absolute_error(y_true, clipped))
    r2 = float(r2_score(y_true, clipped))

    if np.std(clipped) > 1e-12 and np.std(y_true) > 1e-12:
        corr = float(np.corrcoef(y_true, clipped)[0, 1])
    else:
        corr = 0.0

    return RegressionReport(
        model_name=model_name,
        rmse=rmse,
        mae=mae,
        correlation=corr,
        r2=r2,
    )


def train_and_evaluate_regressors(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
    activation: str = "relu",
    random_state: int = 42,
) -> tuple[dict[str, BaseEstimator], list[RegressionReport]]:
    """Train all syllabus regression models and return fitted estimators + reports."""
    models = build_regression_models(
        feature_names=feature_names,
        activation=activation,
        random_state=random_state,
    )
    reports: list[RegressionReport] = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        reports.append(evaluate_regression(name, y_test, preds))
    return models, reports
