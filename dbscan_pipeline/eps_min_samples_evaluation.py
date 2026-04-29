from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from constants import (
    DEFAULT_CSV_DIR,
    DEFAULT_EPS_GRID,
    DEFAULT_IMAGE_DIR,
    DEFAULT_MAIN_CSV,
    DEFAULT_MIN_SAMPLES_GRID,
    resolve_project_path,
)
from modeling import fit_dbscan_model
from preprocessing import build_minmax_pipeline, load_and_preprocess


def _parse_float_csv(values: str) -> list[float]:
    parsed = [float(v.strip()) for v in values.split(",") if v.strip()]
    if not parsed:
        raise ValueError("At least one eps value must be provided.")
    return parsed


def _parse_int_csv(values: str) -> list[int]:
    parsed = [int(v.strip()) for v in values.split(",") if v.strip()]
    if not parsed:
        raise ValueError("At least one min_samples value must be provided.")
    return parsed


def evaluate_grid(
    csv_path: Path,
    eps_values: list[float],
    min_samples_values: list[int],
) -> tuple[pd.DataFrame, dict]:
    X, _, metadata = load_and_preprocess(csv_path)
    X_scaled, _ = build_minmax_pipeline(X)

    rows: list[dict] = []
    for min_samples in min_samples_values:
        for eps in eps_values:
            result = fit_dbscan_model(X_scaled, eps=eps, min_samples=min_samples)
            rows.append(
                {
                    "eps": float(result["eps"]),
                    "min_samples": int(result["min_samples"]),
                    "n_clusters": int(result["n_clusters"]),
                    "n_noise": int(result["n_noise"]),
                    "noise_ratio": float(result["noise_ratio"]),
                    "silhouette": float(result["silhouette"]),
                    "davies_bouldin": float(result["davies_bouldin"]),
                    "note": result["note"],
                }
            )

    metrics_df = pd.DataFrame(rows).sort_values(["min_samples", "eps"]).reset_index(
        drop=True
    )
    return metrics_df, metadata


def plot_grid_diagnostics(metrics_df: pd.DataFrame, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for min_samples in sorted(metrics_df["min_samples"].unique()):
        subset = metrics_df[metrics_df["min_samples"] == min_samples].sort_values("eps")
        axes[0].plot(
            subset["eps"],
            subset["silhouette"],
            marker="o",
            label=f"min_samples={int(min_samples)}",
        )
        axes[1].plot(
            subset["eps"],
            subset["davies_bouldin"],
            marker="s",
            label=f"min_samples={int(min_samples)}",
        )

    axes[0].set_title("DBSCAN silhouette by eps")
    axes[0].set_xlabel("eps")
    axes[0].set_ylabel("Silhouette (higher is better)")
    axes[0].grid(alpha=0.25)

    axes[1].set_title("DBSCAN DBI by eps")
    axes[1].set_xlabel("eps")
    axes[1].set_ylabel("Davies-Bouldin (lower is better)")
    axes[1].grid(alpha=0.25)

    for ax in axes:
        ax.legend(loc="best", fontsize=8)

    plt.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)

    return output_path


def _select_best_row(metrics_df: pd.DataFrame) -> pd.Series | None:
    valid = metrics_df.dropna(subset=["silhouette", "davies_bouldin"]).copy()
    valid = valid[valid["n_clusters"] >= 2].copy()
    if valid.empty:
        return None

    valid["silhouette_rank"] = valid["silhouette"].rank(ascending=False, method="min")
    valid["dbi_rank"] = valid["davies_bouldin"].rank(ascending=True, method="min")
    valid["noise_rank"] = valid["noise_ratio"].rank(ascending=True, method="min")
    valid["total_rank"] = valid[["silhouette_rank", "dbi_rank", "noise_rank"]].sum(
        axis=1
    )

    best_row = valid.sort_values(
        ["total_rank", "silhouette", "davies_bouldin", "noise_ratio"],
        ascending=[True, False, True, True],
    ).iloc[0]
    return best_row


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate DBSCAN over eps/min_samples grid and save metrics + diagnostic plots."
        )
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_MAIN_CSV,
        help="Input CSV path",
    )
    parser.add_argument(
        "--eps-values",
        type=str,
        default=",".join(str(v) for v in DEFAULT_EPS_GRID),
        help="Comma-separated eps values. Example: 0.05,0.08,0.1",
    )
    parser.add_argument(
        "--min-samples-values",
        type=str,
        default=",".join(str(v) for v in DEFAULT_MIN_SAMPLES_GRID),
        help="Comma-separated min_samples values. Example: 5,8,10",
    )
    parser.add_argument(
        "--csv-dir",
        type=Path,
        default=DEFAULT_CSV_DIR,
        help="Directory for CSV output",
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=DEFAULT_IMAGE_DIR,
        help="Directory for plot output",
    )
    args = parser.parse_args()

    csv_path = resolve_project_path(args.csv)
    csv_dir = resolve_project_path(args.csv_dir)
    image_dir = resolve_project_path(args.image_dir)

    eps_values = _parse_float_csv(args.eps_values)
    min_samples_values = _parse_int_csv(args.min_samples_values)

    metrics_df, metadata = evaluate_grid(csv_path, eps_values, min_samples_values)

    csv_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    csv_output = csv_dir / "dbscan_eps_min_samples_metrics.csv"
    image_output = image_dir / "dbscan_eps_min_samples_diagnostics.png"

    metrics_df.to_csv(csv_output, index=False)
    plot_grid_diagnostics(metrics_df, image_output)

    best_row = _select_best_row(metrics_df)

    print("=== Preprocessing Summary ===")
    print(f"Rows after dropna: {metadata['final_rows']}")
    print(f"Derived features: {metadata['used_columns']}")
    print(f"Log transform applied: {metadata['log_transform_applied']}")

    print("\n=== DBSCAN Grid Metrics ===")
    print(
        metrics_df.to_string(
            index=False,
            formatters={
                "noise_ratio": lambda value: f"{value:.4f}",
                "silhouette": lambda value: "N/A"
                if pd.isna(value)
                else f"{value:.6f}",
                "davies_bouldin": lambda value: "N/A"
                if pd.isna(value)
                else f"{value:.6f}",
            },
        )
    )

    print("\n=== Best DBSCAN configuration ===")
    if best_row is None:
        print("No valid row with at least 2 non-noise clusters for silhouette/DBI.")
    else:
        print(
            "eps="
            f"{best_row['eps']:.4f}, min_samples={int(best_row['min_samples'])}, "
            f"clusters={int(best_row['n_clusters'])}, "
            f"noise_ratio={best_row['noise_ratio']:.4f}, "
            f"silhouette={best_row['silhouette']:.6f}, "
            f"DBI={best_row['davies_bouldin']:.6f}"
        )

    print("\n=== Saved outputs ===")
    print(f"CSV: {csv_output}")
    print(f"Plot: {image_output}")


if __name__ == "__main__":
    main()
