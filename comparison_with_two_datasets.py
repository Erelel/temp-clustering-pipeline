from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import MinMaxScaler

try:
    from hdbscan import HDBSCAN  # type: ignore

    HDBSCAN_BACKEND = "hdbscan"
except ImportError:
    from sklearn.cluster import HDBSCAN

    HDBSCAN_BACKEND = "sklearn.cluster.HDBSCAN"


RANDOM_STATE = 42
DEFAULT_OUTPUT_DIR = Path("result/0414/comparison_with_2_datasets")

FEATURE_COMBINATIONS: dict[str, list[str]] = {
    "Combination 1 (2D): focus_intensity + SFI": ["focus_intensity", "SFI"],
    "Combination 2 (2D): focus_intensity + H_norm": ["focus_intensity", "H_norm"],
    "Combination 3 (3D): focus_intensity + SFI + H_norm": [
        "focus_intensity",
        "SFI",
        "H_norm",
    ],
}


def _sanitize_for_filename(value: str) -> str:
    lowered = value.lower()
    cleaned = re.sub(r"[^a-z0-9]+", "_", lowered)
    return cleaned.strip("_")


def _parse_numeric_or_time(value: object) -> float:
    if value is None:
        return 0.0

    text = str(value).strip()
    if not text:
        return 0.0

    try:
        return float(text)
    except ValueError:
        pass

    if ":" not in text:
        return 0.0

    parts = text.split(":")
    if not all(part.strip().replace(".", "", 1).isdigit() for part in parts):
        return 0.0

    nums = [float(part) for part in parts]
    if len(nums) == 2:
        minutes, seconds = nums
        return minutes + (seconds / 60.0)
    if len(nums) == 3:
        hours, minutes, seconds = nums
        return (hours * 60.0) + minutes + (seconds / 60.0)

    return 0.0


def _parse_duration_mapping(value: object) -> dict[str, float]:
    if isinstance(value, dict):
        raw_dict = value
        aggregated: dict[str, float] = {}
        for key, duration in raw_dict.items():
            numeric = _parse_numeric_or_time(duration)
            if numeric > 0:
                aggregated[str(key)] = aggregated.get(str(key), 0.0) + numeric
        return aggregated

    if not isinstance(value, str):
        return {}

    text = value.strip()
    if not text:
        return {}

    # JSON/dict-like formats
    for parser in (json.loads, ast.literal_eval):
        try:
            parsed = parser(text)
            if isinstance(parsed, dict):
                return _parse_duration_mapping(parsed)
            if isinstance(parsed, list):
                merged: dict[str, float] = {}
                for item in parsed:
                    parsed_item = _parse_duration_mapping(item)
                    for key, duration in parsed_item.items():
                        merged[key] = merged.get(key, 0.0) + duration
                return merged
        except Exception:
            pass

    # Custom "app:duration|app:duration" format
    aggregated_custom: dict[str, float] = {}
    for token in text.split("|"):
        token = token.strip()
        if not token or ":" not in token:
            continue

        app_key, raw_duration = token.split(":", 1)
        app_key = app_key.strip()
        numeric_duration = _parse_numeric_or_time(raw_duration)
        if app_key and numeric_duration > 0:
            aggregated_custom[app_key] = (
                aggregated_custom.get(app_key, 0.0) + numeric_duration
            )

    return aggregated_custom


def _compute_h_norm(duration_map: dict[str, float]) -> float:
    values = np.array([value for value in duration_map.values() if value > 0], dtype=float)
    if values.size <= 1:
        return 0.0

    total = values.sum()
    if total <= 0:
        return 0.0

    probs = values / total
    probs = probs[probs > 0]
    n_apps = probs.size
    if n_apps <= 1:
        return 0.0

    entropy = -float(np.sum(probs * np.log(probs)))
    max_entropy = float(np.log(n_apps))
    if max_entropy <= 0:
        return 0.0

    return float(np.clip(entropy / max_entropy, 0.0, 1.0))


def _infer_duration_hours(duration_base: pd.Series) -> tuple[pd.Series, str]:
    duration_numeric = pd.to_numeric(duration_base, errors="coerce")
    finite = duration_numeric.dropna()
    if finite.empty:
        return duration_numeric, "unknown"

    q95 = float(finite.quantile(0.95))
    if q95 > 24 * 60:
        return duration_numeric / 3600.0, "seconds"
    if q95 > 24:
        return duration_numeric / 60.0, "minutes"
    return duration_numeric, "hours"


def _resolve_sessions(df: pd.DataFrame) -> tuple[pd.Series, str]:
    direct_columns = [
        "N_sessions",
        "n_sessions",
        "interactive_sessions",
        "session_count",
        "foreground_app_count",
    ]
    for col in direct_columns:
        if col in df.columns:
            sessions = pd.to_numeric(df[col], errors="coerce").clip(lower=0)
            return sessions, col

    if "foreground_app_switch_count" in df.columns:
        switches = pd.to_numeric(df["foreground_app_switch_count"], errors="coerce")
        return (switches.fillna(0) + 1).clip(lower=0), "foreground_app_switch_count(+1)"

    if "unique_foreground_app_count" in df.columns:
        fallback = pd.to_numeric(df["unique_foreground_app_count"], errors="coerce")
        return fallback.fillna(1).clip(lower=1), "unique_foreground_app_count(fallback)"

    return pd.Series(1.0, index=df.index), "constant_1(fallback)"


def build_feature_frame(source_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    required = ["foreground_app_duration_sum", "concentration_ratio"]
    missing = [col for col in required if col not in source_df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    duration_base = pd.to_numeric(
        source_df["foreground_app_duration_sum"], errors="coerce"
    ).clip(lower=0)
    concentration_ratio = pd.to_numeric(
        source_df["concentration_ratio"], errors="coerce"
    ).clip(lower=0, upper=1)

    duration_hours, duration_unit = _infer_duration_hours(duration_base)
    sessions, session_source_column = _resolve_sessions(source_df)

    app_duration_source_column = None
    for candidate in [
        "foreground_apps_and_durations",
        "unique_foreground_apps_and_durations",
        "app_durations",
    ]:
        if candidate in source_df.columns:
            app_duration_source_column = candidate
            break

    if app_duration_source_column is None:
        raise ValueError(
            "Cannot compute H_norm: no app-duration mapping column found. "
            "Expected one of foreground_apps_and_durations, "
            "unique_foreground_apps_and_durations, app_durations."
        )

    parsed_maps = source_df[app_duration_source_column].apply(_parse_duration_mapping)

    features = pd.DataFrame(index=source_df.index)
    features["focus_intensity"] = np.log1p(duration_base) * concentration_ratio
    features["SFI"] = sessions * (duration_hours / 24.0)
    features["H_norm"] = parsed_maps.apply(_compute_h_norm)

    features = features.replace([np.inf, -np.inf], np.nan).dropna(how="any")

    metadata = {
        "input_rows": int(len(source_df)),
        "feature_rows": int(len(features)),
        "dropped_rows": int(len(source_df) - len(features)),
        "duration_unit_assumption": duration_unit,
        "session_source_column": session_source_column,
        "app_duration_source_column": app_duration_source_column,
        "hdbscan_backend": HDBSCAN_BACKEND,
    }
    return features, metadata


def _build_cluster_summary_text(labels: np.ndarray) -> str:
    counts = pd.Series(labels).value_counts().sort_index()
    ratios = counts / counts.sum()
    lines = []
    for cluster_id, count in counts.items():
        cluster_name = "noise(-1)" if int(cluster_id) == -1 else f"cluster {int(cluster_id)}"
        lines.append(f"{cluster_name}: n={int(count)} ({ratios.loc[cluster_id]:.1%})")
    return "\n".join(lines)


def _plot_clusters_2d(
    dataset_name: str,
    combination_name: str,
    algorithm_name: str,
    X_plot_df: pd.DataFrame,
    labels: np.ndarray,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels_array = np.asarray(labels, dtype=int)

    fig, ax = plt.subplots(figsize=(10, 7))

    unique_labels = np.unique(labels_array)
    non_noise_labels = [label for label in unique_labels if label != -1]
    cmap = plt.get_cmap("tab10", max(len(non_noise_labels), 1))

    if np.any(labels_array == -1):
        noise_mask = labels_array == -1
        ax.scatter(
            X_plot_df.loc[noise_mask, X_plot_df.columns[0]],
            X_plot_df.loc[noise_mask, X_plot_df.columns[1]],
            color="#9AA0A6",
            alpha=0.45,
            s=10,
            linewidths=0,
            label="noise(-1)",
        )

    for idx, cluster_id in enumerate(non_noise_labels):
        mask = labels_array == cluster_id
        ax.scatter(
            X_plot_df.loc[mask, X_plot_df.columns[0]],
            X_plot_df.loc[mask, X_plot_df.columns[1]],
            color=cmap(idx),
            alpha=0.35,
            s=10,
            linewidths=0,
            label=f"cluster {int(cluster_id)}",
        )

    ax.set_title(f"{dataset_name} | {algorithm_name} | {combination_name}")
    ax.set_xlabel(X_plot_df.columns[0])
    ax.set_ylabel(X_plot_df.columns[1])

    summary_text = _build_cluster_summary_text(labels_array)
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

    if len(unique_labels) <= 12:
        ax.legend(loc="lower left", fontsize=8)

    plt.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _plot_clusters_3d(
    dataset_name: str,
    combination_name: str,
    algorithm_name: str,
    X_plot_df: pd.DataFrame,
    labels: np.ndarray,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels_array = np.asarray(labels, dtype=int)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    unique_labels = np.unique(labels_array)
    non_noise_labels = [label for label in unique_labels if label != -1]
    cmap = plt.get_cmap("tab10", max(len(non_noise_labels), 1))

    if np.any(labels_array == -1):
        noise_mask = labels_array == -1
        ax.scatter(
            X_plot_df.loc[noise_mask, X_plot_df.columns[0]],
            X_plot_df.loc[noise_mask, X_plot_df.columns[1]],
            X_plot_df.loc[noise_mask, X_plot_df.columns[2]],
            color="#9AA0A6",
            alpha=0.40,
            s=8,
            linewidths=0,
            label="noise(-1)",
        )

    for idx, cluster_id in enumerate(non_noise_labels):
        mask = labels_array == cluster_id
        ax.scatter(
            X_plot_df.loc[mask, X_plot_df.columns[0]],
            X_plot_df.loc[mask, X_plot_df.columns[1]],
            X_plot_df.loc[mask, X_plot_df.columns[2]],
            color=cmap(idx),
            alpha=0.35,
            s=8,
            linewidths=0,
            label=f"cluster {int(cluster_id)}",
        )

    ax.set_title(f"{dataset_name} | {algorithm_name} | {combination_name}")
    ax.set_xlabel(X_plot_df.columns[0])
    ax.set_ylabel(X_plot_df.columns[1])
    ax.set_zlabel(X_plot_df.columns[2])

    if len(unique_labels) <= 12:
        ax.legend(loc="upper left", fontsize=8)

    plt.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _compute_metrics(
    X_scaled: np.ndarray,
    labels: np.ndarray,
    exclude_noise: bool,
    silhouette_sample_size: int,
) -> tuple[float, float, int, int, str]:
    labels_array = np.asarray(labels, dtype=int)
    if exclude_noise:
        mask = labels_array != -1
        X_eval = X_scaled[mask]
        labels_eval = labels_array[mask]
        noise_count = int(np.sum(labels_array == -1))
    else:
        X_eval = X_scaled
        labels_eval = labels_array
        noise_count = 0

    unique_labels = np.unique(labels_eval)
    if X_eval.shape[0] < 2 or len(unique_labels) < 2:
        return (
            float("nan"),
            float("nan"),
            int(len(unique_labels)),
            noise_count,
            "Insufficient valid clusters for silhouette/DBI.",
        )

    note_parts: list[str] = []
    if X_eval.shape[0] > silhouette_sample_size:
        silhouette = float(
            silhouette_score(
                X_eval,
                labels_eval,
                sample_size=silhouette_sample_size,
                random_state=RANDOM_STATE,
            )
        )
        note_parts.append(f"Silhouette sampled at {silhouette_sample_size} points.")
    else:
        silhouette = float(silhouette_score(X_eval, labels_eval))

    dbi = float(davies_bouldin_score(X_eval, labels_eval))
    return silhouette, dbi, int(len(unique_labels)), noise_count, " ".join(note_parts)


def _build_summary_table(results_df: pd.DataFrame) -> pd.DataFrame:
    ordered_combinations = list(FEATURE_COMBINATIONS.keys())
    summary = pd.DataFrame({"Feature Combination": ordered_combinations})

    for algorithm in ["KMeans", "GMM", "HDBSCAN"]:
        subset = results_df[results_df["algorithm"] == algorithm].set_index(
            "feature_combination"
        )
        summary[f"{algorithm} Silhouette"] = [
            subset.loc[combo, "silhouette"] if combo in subset.index else float("nan")
            for combo in ordered_combinations
        ]
        summary[f"{algorithm} DBI"] = [
            subset.loc[combo, "dbi"] if combo in subset.index else float("nan")
            for combo in ordered_combinations
        ]

    return summary


def _to_markdown_table(df: pd.DataFrame) -> str:
    def _format_value(value: object) -> str:
        if isinstance(value, (float, np.floating)):
            if np.isnan(value):
                return "N/A"
            return f"{float(value):.4f}"
        return str(value)

    headers = list(df.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for _, row in df.iterrows():
        lines.append(
            "| " + " | ".join(_format_value(row[col]) for col in headers) + " |"
        )

    return "\n".join(lines)


def run_dataset_pipeline(
    dataset_name: str,
    csv_path: Path,
    output_root: Path,
    silhouette_sample_size: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    dataset_dir = output_root / dataset_name
    plot_dir = dataset_dir / "plots"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    source_df = pd.read_csv(csv_path)
    features_df, metadata = build_feature_frame(source_df)
    metadata["dataset_name"] = dataset_name
    metadata["source_csv"] = str(csv_path)
    metadata["silhouette_sample_size"] = silhouette_sample_size

    results_rows: list[dict] = []

    for combination_name, feature_cols in FEATURE_COMBINATIONS.items():
        X_plot_df = features_df[feature_cols].copy()
        scaler = MinMaxScaler()
        X_scaled = scaler.fit_transform(X_plot_df)

        # KMeans
        kmeans = KMeans(
            n_clusters=4,
            random_state=RANDOM_STATE,
            init="k-means++",
            n_init="auto",
        )
        kmeans_labels = kmeans.fit_predict(X_scaled)
        k_sil, k_dbi, k_clusters, k_noise, k_note = _compute_metrics(
            X_scaled,
            kmeans_labels,
            exclude_noise=False,
            silhouette_sample_size=silhouette_sample_size,
        )
        results_rows.append(
            {
                "dataset": dataset_name,
                "feature_combination": combination_name,
                "algorithm": "KMeans",
                "silhouette": k_sil,
                "dbi": k_dbi,
                "n_clusters_used": k_clusters,
                "noise_count": k_noise,
                "n_samples": int(len(X_scaled)),
                "note": k_note,
            }
        )

        # GMM
        gmm = GaussianMixture(
            n_components=4,
            random_state=RANDOM_STATE,
            covariance_type="full",
        )
        gmm_labels = gmm.fit_predict(X_scaled)
        g_sil, g_dbi, g_clusters, g_noise, g_note = _compute_metrics(
            X_scaled,
            gmm_labels,
            exclude_noise=False,
            silhouette_sample_size=silhouette_sample_size,
        )
        results_rows.append(
            {
                "dataset": dataset_name,
                "feature_combination": combination_name,
                "algorithm": "GMM",
                "silhouette": g_sil,
                "dbi": g_dbi,
                "n_clusters_used": g_clusters,
                "noise_count": g_noise,
                "n_samples": int(len(X_scaled)),
                "note": g_note,
            }
        )

        # HDBSCAN
        hdbscan_kwargs: dict[str, object] = {
            "min_cluster_size": 15,
            "min_samples": 5,
        }
        if "copy" in HDBSCAN.__init__.__code__.co_varnames:
            hdbscan_kwargs["copy"] = False
        hdbscan = HDBSCAN(**hdbscan_kwargs)
        hdbscan_labels = hdbscan.fit_predict(X_scaled)
        h_sil, h_dbi, h_clusters, h_noise, h_note = _compute_metrics(
            X_scaled,
            hdbscan_labels,
            exclude_noise=True,
            silhouette_sample_size=silhouette_sample_size,
        )
        results_rows.append(
            {
                "dataset": dataset_name,
                "feature_combination": combination_name,
                "algorithm": "HDBSCAN",
                "silhouette": h_sil,
                "dbi": h_dbi,
                "n_clusters_used": h_clusters,
                "noise_count": h_noise,
                "n_samples": int(len(X_scaled)),
                "note": h_note,
            }
        )

        combo_tag = _sanitize_for_filename(combination_name)
        if len(feature_cols) == 2:
            _plot_clusters_2d(
                dataset_name=dataset_name,
                combination_name=combination_name,
                algorithm_name="KMeans",
                X_plot_df=X_plot_df,
                labels=kmeans_labels,
                output_path=plot_dir / f"{combo_tag}_kmeans_2d.png",
            )
            _plot_clusters_2d(
                dataset_name=dataset_name,
                combination_name=combination_name,
                algorithm_name="GMM",
                X_plot_df=X_plot_df,
                labels=gmm_labels,
                output_path=plot_dir / f"{combo_tag}_gmm_2d.png",
            )
            _plot_clusters_2d(
                dataset_name=dataset_name,
                combination_name=combination_name,
                algorithm_name="HDBSCAN",
                X_plot_df=X_plot_df,
                labels=hdbscan_labels,
                output_path=plot_dir / f"{combo_tag}_hdbscan_2d.png",
            )
        else:
            _plot_clusters_3d(
                dataset_name=dataset_name,
                combination_name=combination_name,
                algorithm_name="KMeans",
                X_plot_df=X_plot_df,
                labels=kmeans_labels,
                output_path=plot_dir / f"{combo_tag}_kmeans_3d.png",
            )
            _plot_clusters_3d(
                dataset_name=dataset_name,
                combination_name=combination_name,
                algorithm_name="GMM",
                X_plot_df=X_plot_df,
                labels=gmm_labels,
                output_path=plot_dir / f"{combo_tag}_gmm_3d.png",
            )
            _plot_clusters_3d(
                dataset_name=dataset_name,
                combination_name=combination_name,
                algorithm_name="HDBSCAN",
                X_plot_df=X_plot_df,
                labels=hdbscan_labels,
                output_path=plot_dir / f"{combo_tag}_hdbscan_3d.png",
            )

    results_df = pd.DataFrame(results_rows)
    summary_df = _build_summary_table(results_df)

    features_df.to_csv(dataset_dir / "derived_features.csv", index=False)
    results_df.to_csv(dataset_dir / "comparison_metrics_long.csv", index=False)
    summary_df.to_csv(dataset_dir / "comparison_metrics_summary.csv", index=False)
    (dataset_dir / "comparison_metrics_summary.md").write_text(
        _to_markdown_table(summary_df),
        encoding="utf-8",
    )
    (dataset_dir / "dataset_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    return results_df, summary_df, metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run KMeans/GMM/HDBSCAN comparison on mendeley_v5.csv and collected.csv "
            "with derived features (focus_intensity, SFI, H_norm)."
        )
    )
    parser.add_argument(
        "--mendeley-csv",
        type=Path,
        default=Path("mendeley_v5.csv"),
        help="Path to mendeley_v5.csv",
    )
    parser.add_argument(
        "--collected-csv",
        type=Path,
        default=Path("collected.csv"),
        help="Path to collected.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for metrics and plots",
    )
    parser.add_argument(
        "--silhouette-sample-size",
        type=int,
        default=4000,
        help="Max sample size for silhouette computation on large datasets",
    )
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_specs = [
        ("mendeley_v5", args.mendeley_csv),
        ("collected", args.collected_csv),
    ]

    combined_results_frames: list[pd.DataFrame] = []
    combined_summary_frames: list[pd.DataFrame] = []
    all_metadata: dict[str, dict] = {
        "hdbscan_backend": HDBSCAN_BACKEND,
        "datasets": {},
    }

    for dataset_name, csv_path in dataset_specs:
        if not csv_path.exists():
            raise FileNotFoundError(f"Dataset not found: {csv_path}")

        results_df, summary_df, metadata = run_dataset_pipeline(
            dataset_name=dataset_name,
            csv_path=csv_path,
            output_root=out_dir,
            silhouette_sample_size=args.silhouette_sample_size,
        )
        combined_results_frames.append(results_df)

        summary_with_dataset = summary_df.copy()
        summary_with_dataset.insert(0, "Dataset", dataset_name)
        combined_summary_frames.append(summary_with_dataset)
        all_metadata["datasets"][dataset_name] = metadata

    combined_results_df = pd.concat(combined_results_frames, ignore_index=True)
    combined_summary_df = pd.concat(combined_summary_frames, ignore_index=True)

    combined_results_path = out_dir / "combined_metrics_long.csv"
    combined_summary_path = out_dir / "combined_metrics_summary.csv"
    combined_markdown_path = out_dir / "combined_metrics_summary.md"
    combined_metadata_path = out_dir / "run_metadata.json"

    combined_results_df.to_csv(combined_results_path, index=False)
    combined_summary_df.to_csv(combined_summary_path, index=False)
    combined_markdown_path.write_text(
        _to_markdown_table(combined_summary_df),
        encoding="utf-8",
    )
    combined_metadata_path.write_text(
        json.dumps(all_metadata, indent=2),
        encoding="utf-8",
    )

    print("=== Combined Summary Table ===")
    print(_to_markdown_table(combined_summary_df))
    print("\n=== Saved Outputs ===")
    print(f"Combined long CSV: {combined_results_path}")
    print(f"Combined summary CSV: {combined_summary_path}")
    print(f"Combined summary Markdown: {combined_markdown_path}")
    print(f"Run metadata: {combined_metadata_path}")


if __name__ == "__main__":
    main()
