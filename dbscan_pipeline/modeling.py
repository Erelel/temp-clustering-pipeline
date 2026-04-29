import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.metrics import davies_bouldin_score, silhouette_score


def _compute_cluster_cardinality(labels: np.ndarray) -> tuple[int, int]:
    labels_array = np.asarray(labels, dtype=int)
    unique_labels = set(labels_array.tolist())
    n_noise = int(np.sum(labels_array == -1))
    n_clusters = len(unique_labels - {-1})
    return n_clusters, n_noise


def _compute_quality_metrics(
    X_scaled: np.ndarray,
    labels: np.ndarray,
) -> tuple[float, float, str]:
    labels_array = np.asarray(labels, dtype=int)
    non_noise_mask = labels_array != -1

    if non_noise_mask.sum() < 2:
        return (
            float("nan"),
            float("nan"),
            "Silhouette/DBI skipped because too few non-noise samples were clustered.",
        )

    filtered_labels = labels_array[non_noise_mask]
    filtered_X = X_scaled[non_noise_mask]
    unique_filtered = np.unique(filtered_labels)

    if len(unique_filtered) < 2:
        return (
            float("nan"),
            float("nan"),
            "Silhouette/DBI skipped because fewer than 2 non-noise clusters were predicted.",
        )

    silhouette = float(silhouette_score(filtered_X, filtered_labels))
    davies_bouldin = float(davies_bouldin_score(filtered_X, filtered_labels))
    return silhouette, davies_bouldin, ""


def fit_dbscan_model(
    X_scaled: np.ndarray,
    eps: float,
    min_samples: int,
) -> dict:
    model = DBSCAN(eps=eps, min_samples=min_samples)
    labels = model.fit_predict(X_scaled)

    n_clusters, n_noise = _compute_cluster_cardinality(labels)
    noise_ratio = float(n_noise / len(labels)) if len(labels) > 0 else float("nan")
    silhouette, davies_bouldin, note = _compute_quality_metrics(X_scaled, labels)

    return {
        "model": model,
        "labels": labels,
        "model_name": "DBSCAN",
        "eps": eps,
        "min_samples": min_samples,
        "n_clusters": n_clusters,
        "n_noise": n_noise,
        "noise_ratio": noise_ratio,
        "silhouette": silhouette,
        "davies_bouldin": davies_bouldin,
        "note": note,
    }
