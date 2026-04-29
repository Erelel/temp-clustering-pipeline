import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

from constants import MINMAX_FEATURE_RANGE


def _validate_derived_columns(X_derived: pd.DataFrame) -> None:
    required_columns = {"focus_intensity", "switch_frequency"}
    if not required_columns.issubset(X_derived.columns):
        raise ValueError(
            "X_derived must include focus_intensity and switch_frequency columns."
        )


def plot_derived_feature_histograms(
    X_derived: pd.DataFrame,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _validate_derived_columns(X_derived)

    columns = [
        "focus_intensity",
        "switch_frequency",
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, column in zip(axes, columns):
        values = X_derived[column].to_numpy(dtype=float)

        ax.hist(values, bins=60, color="#2A6F97", alpha=0.85, edgecolor="white")
        ax.axvline(values.mean(), color="#D62828", linestyle="--", linewidth=1.5)
        ax.axvline(np.median(values), color="#1B4332", linestyle=":", linewidth=1.5)

        ax.set_title(f"{column} (raw derived)", fontsize=11)
        ax.set_xlabel(column)
        ax.set_ylabel("Count")

    fig.suptitle("Derived Feature Histograms", fontsize=13)
    plt.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_minmax_scaled_derived_histograms(
    X_derived: pd.DataFrame,
    X_minmax_scaled: np.ndarray,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _validate_derived_columns(X_derived)

    if X_minmax_scaled.shape != X_derived.shape:
        raise ValueError("X_minmax_scaled must have the same shape as X_derived.")

    scaled_df = pd.DataFrame(
        X_minmax_scaled,
        columns=X_derived.columns,
        index=X_derived.index,
    )

    columns = ["focus_intensity", "switch_frequency"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for col_idx, column in enumerate(columns):
        raw_values = X_derived[column].to_numpy(dtype=float)
        scaled_values = scaled_df[column].to_numpy(dtype=float)

        axes[0, col_idx].hist(
            raw_values, bins=60, color="#2A6F97", alpha=0.85, edgecolor="white"
        )
        axes[0, col_idx].set_title(f"{column} (raw)")
        axes[0, col_idx].set_xlabel(column)
        axes[0, col_idx].set_ylabel("Count")

        axes[1, col_idx].hist(
            scaled_values,
            bins=60,
            color="#F4A261",
            alpha=0.85,
            edgecolor="white",
        )
        axes[1, col_idx].set_title(
            f"{column} (MinMax scaled: {MINMAX_FEATURE_RANGE[0]:.0f} to {MINMAX_FEATURE_RANGE[1]:.0f})"
        )
        axes[1, col_idx].set_xlabel(column)
        axes[1, col_idx].set_ylabel("Count")
        axes[1, col_idx].set_xlim(
            MINMAX_FEATURE_RANGE[0] - 0.02,
            MINMAX_FEATURE_RANGE[1] + 0.02,
        )

    fig.suptitle("Derived Features: Raw vs MinMax Histogram Change", fontsize=13)
    plt.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_dbscan_clusters_on_derived_features(
    X_derived: pd.DataFrame,
    labels: np.ndarray,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _validate_derived_columns(X_derived)

    labels_array = np.asarray(labels, dtype=int)
    if labels_array.shape[0] != len(X_derived):
        raise ValueError("labels length must match number of rows in X_derived.")

    fig, ax = plt.subplots(figsize=(9, 7))

    non_noise_labels = sorted(label for label in np.unique(labels_array) if label != -1)
    cmap = plt.get_cmap("tab10", max(len(non_noise_labels), 1))

    if np.any(labels_array == -1):
        noise_mask = labels_array == -1
        ax.scatter(
            X_derived.loc[noise_mask, "focus_intensity"],
            X_derived.loc[noise_mask, "switch_frequency"],
            color="#9AA0A6",
            alpha=0.5,
            s=10,
            linewidths=0,
            label="noise (-1)",
        )

    for color_idx, cluster_id in enumerate(non_noise_labels):
        cluster_mask = labels_array == cluster_id
        ax.scatter(
            X_derived.loc[cluster_mask, "focus_intensity"],
            X_derived.loc[cluster_mask, "switch_frequency"],
            color=cmap(color_idx),
            alpha=0.35,
            s=10,
            linewidths=0,
            label=f"cluster {cluster_id}",
        )

    ax.set_title("DBSCAN clusters on derived features")
    ax.set_xlabel("focus_intensity")
    ax.set_ylabel("switch_frequency")

    cluster_counts = pd.Series(labels_array).value_counts().sort_index()
    cluster_ratios = cluster_counts / cluster_counts.sum()
    summary_lines = []
    for cluster_id, count in cluster_counts.items():
        cluster_name = "noise" if int(cluster_id) == -1 else f"cluster {int(cluster_id)}"
        summary_lines.append(
            f"{cluster_name}: n={int(count)} ({cluster_ratios.loc[cluster_id]:.1%})"
        )
    summary_text = "\n".join(summary_lines)

    ax.text(
        0.98,
        0.98,
        summary_text,
        transform=ax.transAxes,
        va="top",
        ha="right",
        fontsize=9,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
    )

    if len(cluster_counts) <= 12:
        ax.legend(loc="lower left", fontsize=8)

    plt.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
