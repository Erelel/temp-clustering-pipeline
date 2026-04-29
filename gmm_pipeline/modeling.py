import numpy as np
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture

from constants import RANDOM_STATE


def _compute_quality_metrics(
    X_scaled: np.ndarray,
    labels: np.ndarray,
) -> tuple[float, float, str]:
    labels_array = np.asarray(labels, dtype=int)
    unique_labels = np.unique(labels_array)

    if len(unique_labels) < 2:
        return (
            float("nan"),
            float("nan"),
            "Silhouette/DBI skipped because fewer than 2 clusters were predicted.",
        )

    silhouette = float(silhouette_score(X_scaled, labels_array))
    davies_bouldin = float(davies_bouldin_score(X_scaled, labels_array))
    return silhouette, davies_bouldin, ""


def fit_gmm_model(
    X_scaled: np.ndarray,
    n_components: int,
    covariance_type: str,
    random_state: int = RANDOM_STATE,
) -> dict:
    model = GaussianMixture(
        n_components=n_components,
        covariance_type=covariance_type,
        random_state=random_state,
    )
    labels = model.fit_predict(X_scaled)
    silhouette, davies_bouldin, note = _compute_quality_metrics(X_scaled, labels)

    return {
        "model": model,
        "labels": labels,
        "model_name": "GaussianMixture",
        "n_components": n_components,
        "covariance_type": covariance_type,
        "n_clusters": int(len(np.unique(labels))),
        "silhouette": silhouette,
        "davies_bouldin": davies_bouldin,
        "bic": float(model.bic(X_scaled)),
        "aic": float(model.aic(X_scaled)),
        "note": note,
    }
