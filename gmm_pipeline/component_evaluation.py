from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from constants import (
    DEFAULT_COVARIANCE_TYPES,
    DEFAULT_CSV_DIR,
    DEFAULT_IMAGE_DIR,
    DEFAULT_MAIN_CSV,
    resolve_project_path,
)
from modeling import fit_gmm_model
from preprocessing import build_minmax_pipeline, load_and_preprocess


def _parse_covariance_types(value: str) -> list[str]:
    parsed = [v.strip() for v in value.split(",") if v.strip()]
    allowed = {"full", "diag", "tied", "spherical"}
    if not parsed:
        raise ValueError("At least one covariance type must be provided.")

    invalid = [v for v in parsed if v not in allowed]
    if invalid:
        raise ValueError(f"Unsupported covariance types: {invalid}")
    return parsed


def evaluate_components(
    csv_path: Path,
    k_min: int,
    k_max: int,
    covariance_types: list[str],
) -> tuple[pd.DataFrame, dict]:
    if k_min < 2:
        raise ValueError("k_min must be at least 2.")
    if k_max < k_min:
        raise ValueError("k_max must be greater than or equal to k_min.")

    X, _, metadata = load_and_preprocess(csv_path)
    X_scaled, _ = build_minmax_pipeline(X)

    rows: list[dict] = []
    for covariance_type in covariance_types:
        for n_components in range(k_min, k_max + 1):
            result = fit_gmm_model(
                X_scaled,
                n_components=n_components,
                covariance_type=covariance_type,
            )
            rows.append(
                {
                    "n_components": int(result["n_components"]),
                    "covariance_type": result["covariance_type"],
                    "n_clusters": int(result["n_clusters"]),
                    "silhouette": float(result["silhouette"]),
                    "davies_bouldin": float(result["davies_bouldin"]),
                    "bic": float(result["bic"]),
                    "aic": float(result["aic"]),
                    "note": result["note"],
                }
            )

    metrics_df = pd.DataFrame(rows).sort_values(
        ["covariance_type", "n_components"]
    ).reset_index(drop=True)
    return metrics_df, metadata


def plot_component_diagnostics(metrics_df: pd.DataFrame, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for covariance_type in sorted(metrics_df["covariance_type"].unique()):
        subset = metrics_df[metrics_df["covariance_type"] == covariance_type].sort_values(
            "n_components"
        )

        axes[0].plot(
            subset["n_components"],
            subset["silhouette"],
            marker="o",
            label=covariance_type,
        )
        axes[1].plot(
            subset["n_components"],
            subset["davies_bouldin"],
            marker="s",
            label=covariance_type,
        )
        axes[2].plot(
            subset["n_components"],
            subset["bic"],
            marker="^",
            label=covariance_type,
        )

    axes[0].set_title("GMM silhouette by components")
    axes[0].set_xlabel("n_components")
    axes[0].set_ylabel("Silhouette (higher is better)")
    axes[0].grid(alpha=0.25)

    axes[1].set_title("GMM DBI by components")
    axes[1].set_xlabel("n_components")
    axes[1].set_ylabel("Davies-Bouldin (lower is better)")
    axes[1].grid(alpha=0.25)

    axes[2].set_title("GMM BIC by components")
    axes[2].set_xlabel("n_components")
    axes[2].set_ylabel("BIC (lower is better)")
    axes[2].grid(alpha=0.25)

    for ax in axes:
        ax.legend(loc="best", fontsize=8)

    plt.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)

    return output_path


def _select_best_row(metrics_df: pd.DataFrame) -> pd.Series | None:
    valid = metrics_df.dropna(subset=["silhouette", "davies_bouldin", "bic"]).copy()
    if valid.empty:
        return None

    valid["silhouette_rank"] = valid["silhouette"].rank(ascending=False, method="min")
    valid["dbi_rank"] = valid["davies_bouldin"].rank(ascending=True, method="min")
    valid["bic_rank"] = valid["bic"].rank(ascending=True, method="min")
    valid["total_rank"] = valid[["silhouette_rank", "dbi_rank", "bic_rank"]].sum(
        axis=1
    )

    best_row = valid.sort_values(
        ["total_rank", "silhouette", "davies_bouldin", "bic"],
        ascending=[True, False, True, True],
    ).iloc[0]
    return best_row


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate GMM over component range and covariance types, "
            "then save metrics + diagnostics."
        )
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_MAIN_CSV,
        help="Input CSV path",
    )
    parser.add_argument("--k-min", type=int, default=2, help="Minimum component count")
    parser.add_argument("--k-max", type=int, default=8, help="Maximum component count")
    parser.add_argument(
        "--covariance-types",
        type=str,
        default=",".join(DEFAULT_COVARIANCE_TYPES),
        help="Comma-separated covariance types: full,diag,tied,spherical",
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
    covariance_types = _parse_covariance_types(args.covariance_types)

    metrics_df, metadata = evaluate_components(
        csv_path,
        k_min=args.k_min,
        k_max=args.k_max,
        covariance_types=covariance_types,
    )

    csv_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    csv_output = csv_dir / f"gmm_components_k_{args.k_min}_{args.k_max}_metrics.csv"
    image_output = image_dir / f"gmm_components_k_{args.k_min}_{args.k_max}_diagnostics.png"

    metrics_df.to_csv(csv_output, index=False)
    plot_component_diagnostics(metrics_df, image_output)

    best_row = _select_best_row(metrics_df)

    print("=== Preprocessing Summary ===")
    print(f"Rows after dropna: {metadata['final_rows']}")
    print(f"Derived features: {metadata['used_columns']}")
    print(f"Log transform applied: {metadata['log_transform_applied']}")

    print("\n=== GMM Component Metrics ===")
    print(
        metrics_df.to_string(
            index=False,
            formatters={
                "silhouette": lambda value: "N/A"
                if pd.isna(value)
                else f"{value:.6f}",
                "davies_bouldin": lambda value: "N/A"
                if pd.isna(value)
                else f"{value:.6f}",
                "bic": lambda value: f"{value:.2f}",
                "aic": lambda value: f"{value:.2f}",
            },
        )
    )

    print("\n=== Best GMM configuration ===")
    if best_row is None:
        print("No valid row for silhouette/DBI/BIC comparison.")
    else:
        print(
            "n_components="
            f"{int(best_row['n_components'])}, "
            f"covariance_type={best_row['covariance_type']}, "
            f"silhouette={best_row['silhouette']:.6f}, "
            f"DBI={best_row['davies_bouldin']:.6f}, "
            f"BIC={best_row['bic']:.2f}, "
            f"AIC={best_row['aic']:.2f}"
        )

    print("\n=== Saved outputs ===")
    print(f"CSV: {csv_output}")
    print(f"Plot: {image_output}")


if __name__ == "__main__":
    main()
