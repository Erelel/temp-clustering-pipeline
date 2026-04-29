"""
c:/Users/username/Desktop/folder/qwer/.venv/Scripts/python.exe dbscan_pipeline/main.py --csv mendeley_v5.csv --eps 0.12 --min-samples 10
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from constants import (
    DEFAULT_CSV_DIR,
    DEFAULT_EPS,
    DEFAULT_IMAGE_DIR,
    DEFAULT_MAIN_CSV,
    DEFAULT_MIN_SAMPLES,
    MINMAX_FEATURE_RANGE,
    resolve_project_path,
)
from modeling import fit_dbscan_model
from preprocessing import build_minmax_pipeline, load_and_preprocess
from visualization import (
    plot_dbscan_clusters_on_derived_features,
    plot_derived_feature_histograms,
    plot_minmax_scaled_derived_histograms,
)


def _build_cluster_distribution(labels: np.ndarray, dataset: str) -> pd.DataFrame:
    labels_array = np.asarray(labels, dtype=int)
    if labels_array.size == 0:
        return pd.DataFrame(columns=["dataset", "cluster", "count", "ratio"])

    cluster_distribution = (
        pd.Series(labels_array, name="cluster")
        .astype(int)
        .value_counts()
        .sort_index()
        .rename_axis("cluster")
        .reset_index(name="count")
    )
    cluster_distribution["ratio"] = (
        cluster_distribution["count"] / cluster_distribution["count"].sum()
    )
    cluster_distribution.insert(0, "dataset", dataset)
    return cluster_distribution


def _format_metric(value: float) -> str:
    if pd.isna(value):
        return "N/A"
    return f"{value:.6f}"


def main(
    csv_path: Path,
    eps: float,
    min_samples: int,
    image_dir: Path,
    csv_dir: Path,
) -> None:
    csv_path = resolve_project_path(csv_path)
    image_dir = resolve_project_path(image_dir)
    csv_dir = resolve_project_path(csv_dir)

    image_dir.mkdir(parents=True, exist_ok=True)
    csv_dir.mkdir(parents=True, exist_ok=True)

    X_train, _, train_metadata = load_and_preprocess(csv_path)
    X_minmax_scaled, _ = build_minmax_pipeline(X_train)

    dbscan_result = fit_dbscan_model(X_minmax_scaled, eps=eps, min_samples=min_samples)

    derived_hist_output = image_dir / "derived_feature_histograms.png"
    minmax_hist_output = image_dir / "derived_feature_histograms_minmax.png"
    cluster_output = image_dir / "dbscan_focus_switch_clusters.png"
    metrics_output = csv_dir / "dbscan_metrics.csv"
    cluster_distribution_output = csv_dir / "dbscan_cluster_distribution.csv"

    plot_derived_feature_histograms(X_derived=X_train, output_path=derived_hist_output)
    plot_minmax_scaled_derived_histograms(
        X_derived=X_train,
        X_minmax_scaled=X_minmax_scaled,
        output_path=minmax_hist_output,
    )
    plot_dbscan_clusters_on_derived_features(
        X_derived=X_train,
        labels=dbscan_result["labels"],
        output_path=cluster_output,
    )

    metrics_rows: list[dict] = [
        {
            "dataset": "baseline_train",
            "source_csv": csv_path.name,
            "n_rows": train_metadata["final_rows"],
            "scaler": "minmax",
            "feature_range": MINMAX_FEATURE_RANGE,
            "model": dbscan_result["model_name"],
            "eps": dbscan_result["eps"],
            "min_samples": dbscan_result["min_samples"],
            "n_clusters": dbscan_result["n_clusters"],
            "n_noise": dbscan_result["n_noise"],
            "noise_ratio": dbscan_result["noise_ratio"],
            "silhouette": dbscan_result["silhouette"],
            "davies_bouldin": dbscan_result["davies_bouldin"],
            "note": dbscan_result["note"],
        }
    ]
    cluster_distribution = _build_cluster_distribution(
        dbscan_result["labels"], dataset="baseline_train"
    )

    results = pd.DataFrame(metrics_rows)
    results.to_csv(metrics_output, index=False)
    cluster_distribution.to_csv(cluster_distribution_output, index=False)

    print("=== Preprocessing Summary ===")
    print(f"Source CSV: {csv_path}")
    print(f"Initial rows: {train_metadata['initial_rows']}")
    print(f"Rows after dropna: {train_metadata['final_rows']}")
    print(f"Dropped rows (NaN): {train_metadata['dropped_nan_rows']}")
    print(f"Used derived features: {train_metadata['used_columns']}")
    print(f"Source skewness: {train_metadata['source_skewness']}")
    print(f"Skew direction: {train_metadata['skew_direction']}")
    print(
        f"Applied log transform in derived features: "
        f"{train_metadata['log_transform_applied']}"
    )
    if not train_metadata["log_transform_applied"]:
        print(
            "Reason log transform was skipped: "
            f"{train_metadata['log_transform_block_reason']}"
        )

    print("\n=== DBSCAN Metrics ===")
    print(
        results.to_string(
            index=False,
            formatters={
                "noise_ratio": lambda value: f"{value:.4f}",
                "silhouette": _format_metric,
                "davies_bouldin": _format_metric,
            },
        )
    )

    print("\n=== Cluster Distribution ===")
    print(
        cluster_distribution.to_string(
            index=False,
            formatters={"ratio": lambda value: f"{value:.4f}"},
        )
    )

    print("\n=== Saved Outputs ===")
    print(f"Metrics CSV: {metrics_output}")
    print(f"Cluster distribution CSV: {cluster_distribution_output}")
    print(f"Derived histogram image: {derived_hist_output}")
    print(f"MinMax histogram image: {minmax_hist_output}")
    print(f"DBSCAN scatter image: {cluster_output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DBSCAN pipeline with MinMax scaling")
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_MAIN_CSV,
        help="Path to input CSV file",
    )
    parser.add_argument(
        "--eps",
        type=float,
        default=DEFAULT_EPS,
        help="DBSCAN eps parameter",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=DEFAULT_MIN_SAMPLES,
        help="DBSCAN min_samples parameter",
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=DEFAULT_IMAGE_DIR,
        help="Directory where plots will be saved",
    )
    parser.add_argument(
        "--csv-dir",
        type=Path,
        default=DEFAULT_CSV_DIR,
        help="Directory where metric CSV files will be saved",
    )
    args = parser.parse_args()

    main(args.csv, args.eps, args.min_samples, args.image_dir, args.csv_dir)
