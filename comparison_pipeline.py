from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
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
OUTPUT_DIR = Path("result/comparison")

FEATURE_COMBINATIONS: dict[str, list[str]] = {
    "Combination 1 (2D): focus_intensity + SFI": ["focus_intensity", "SFI"],
    "Combination 2 (2D): focus_intensity + H_norm": ["focus_intensity", "H_norm"],
    "Combination 3 (3D): focus_intensity + SFI + H_norm": [
        "focus_intensity",
        "SFI",
        "H_norm",
    ],
}


def _generate_app_duration_map(
    total_duration_seconds: float,
    n_apps: int,
    mode: str,
    rng: np.random.Generator,
) -> dict[str, float]:
    if n_apps <= 1:
        return {"app_1": float(max(total_duration_seconds, 0.0))}

    if mode == "focused":
        dominant = float(rng.uniform(0.55, 0.85))
        rest = rng.dirichlet(np.ones(n_apps - 1) * 0.8) * (1.0 - dominant)
        probs = np.concatenate([[dominant], rest])
    elif mode == "fragmented":
        probs = rng.dirichlet(np.ones(n_apps) * 3.5)
    elif mode == "balanced":
        probs = rng.dirichlet(np.ones(n_apps) * 1.8)
    else:
        probs = rng.dirichlet(np.linspace(0.9, 2.4, n_apps))

    rng.shuffle(probs)
    durations = probs * max(total_duration_seconds, 0.0)
    return {f"app_{i + 1}": float(value) for i, value in enumerate(durations)}


def generate_mock_source_df(
    n_rows: int = 1600,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    personas = rng.choice(
        ["deep_focus", "fragmented_heavy", "light_purposeful", "explorer"],
        size=n_rows,
        p=[0.30, 0.30, 0.20, 0.20],
    )

    rows: list[dict] = []
    for persona in personas:
        if persona == "deep_focus":
            duration_hours = float(np.clip(rng.lognormal(np.log(4.8), 0.35), 0.5, 14.0))
            concentration = float(np.clip(rng.normal(0.82, 0.08), 0.45, 0.98))
            n_sessions = int(np.clip(rng.normal(30, 10), 8, 120))
            n_apps = int(np.clip(rng.normal(6, 2), 2, 16))
            mode = "focused"
        elif persona == "fragmented_heavy":
            duration_hours = float(np.clip(rng.lognormal(np.log(6.5), 0.30), 1.0, 16.0))
            concentration = float(np.clip(rng.normal(0.28, 0.10), 0.05, 0.70))
            n_sessions = int(np.clip(rng.normal(150, 35), 30, 320))
            n_apps = int(np.clip(rng.normal(20, 5), 6, 36))
            mode = "fragmented"
        elif persona == "light_purposeful":
            duration_hours = float(np.clip(rng.lognormal(np.log(2.0), 0.35), 0.3, 8.0))
            concentration = float(np.clip(rng.normal(0.72, 0.10), 0.35, 0.96))
            n_sessions = int(np.clip(rng.normal(45, 12), 8, 150))
            n_apps = int(np.clip(rng.normal(8, 2), 2, 18))
            mode = "balanced"
        else:
            duration_hours = float(np.clip(rng.lognormal(np.log(3.8), 0.40), 0.4, 13.0))
            concentration = float(np.clip(rng.normal(0.45, 0.12), 0.08, 0.88))
            n_sessions = int(np.clip(rng.normal(95, 25), 15, 250))
            n_apps = int(np.clip(rng.normal(14, 4), 4, 30))
            mode = "explorer"

        total_duration_seconds = duration_hours * 3600.0
        app_map = _generate_app_duration_map(total_duration_seconds, n_apps, mode, rng)
        rows.append(
            {
                "persona_seed": persona,
                "foreground_app_duration_sum": total_duration_seconds,
                "concentration_ratio": concentration,
                "N_sessions": n_sessions,
                "foreground_apps_and_durations": json.dumps(app_map, ensure_ascii=True),
            }
        )

    return pd.DataFrame(rows)


def _parse_duration_mapping(value: object) -> dict[str, float]:
    if isinstance(value, dict):
        parsed = value
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return {}

        parsed = None
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(text)
                break
            except Exception:
                continue
        if parsed is None:
            return {}
    else:
        return {}

    if isinstance(parsed, dict):
        raw_items = parsed.items()
    elif isinstance(parsed, list):
        rebuilt: dict[str, float] = {}
        for item in parsed:
            if isinstance(item, dict):
                if len(item) == 1:
                    k, v = next(iter(item.items()))
                    rebuilt[str(k)] = v
                elif "app" in item and "duration" in item:
                    rebuilt[str(item["app"])] = item["duration"]
        raw_items = rebuilt.items()
    else:
        return {}

    cleaned: dict[str, float] = {}
    for key, value in raw_items:
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if numeric > 0:
            cleaned[str(key)] = numeric
    return cleaned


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
    duration_base = pd.to_numeric(duration_base, errors="coerce")
    finite = duration_base.dropna()
    if finite.empty:
        return duration_base, "unknown"

    q95 = float(finite.quantile(0.95))
    if q95 > 24 * 60:
        return duration_base / 3600.0, "seconds"
    if q95 > 24:
        return duration_base / 60.0, "minutes"
    return duration_base, "hours"


def _resolve_sessions(df: pd.DataFrame) -> tuple[pd.Series, str]:
    for col in ["N_sessions", "n_sessions", "interactive_sessions", "session_count"]:
        if col in df.columns:
            sessions = pd.to_numeric(df[col], errors="coerce").clip(lower=0)
            return sessions, col

    if "foreground_app_switch_count" in df.columns:
        sessions = pd.to_numeric(df["foreground_app_switch_count"], errors="coerce")
        return (sessions.fillna(0) + 1).clip(lower=0), "foreground_app_switch_count(+1)"

    rng = np.random.default_rng(RANDOM_STATE)
    fallback = pd.Series(
        rng.integers(10, 80, size=len(df)),
        index=df.index,
        dtype=float,
    )
    return fallback, "synthetic_fallback"


def _synthesize_app_maps(
    duration_base: pd.Series,
    concentration_ratio: pd.Series,
    n_apps_series: pd.Series,
) -> pd.Series:
    rng = np.random.default_rng(RANDOM_STATE)
    synthetic_maps: list[dict[str, float]] = []
    for duration, concentration, n_apps in zip(
        duration_base.to_numpy(),
        concentration_ratio.to_numpy(),
        n_apps_series.to_numpy(),
    ):
        if pd.isna(duration) or duration <= 0:
            synthetic_maps.append({"app_1": 0.0})
            continue

        safe_n_apps = int(np.clip(n_apps, 1, 40))
        if safe_n_apps == 1:
            synthetic_maps.append({"app_1": float(duration)})
            continue

        dominant = float(np.clip(concentration, 0.05, 0.95))
        remainder = rng.dirichlet(np.ones(safe_n_apps - 1)) * (1.0 - dominant)
        probs = np.concatenate([[dominant], remainder])
        rng.shuffle(probs)
        app_map = {f"app_{i + 1}": float(duration * prob) for i, prob in enumerate(probs)}
        synthetic_maps.append(app_map)

    return pd.Series(synthetic_maps)


def build_feature_frame(source_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    required = ["foreground_app_duration_sum", "concentration_ratio"]
    missing = [col for col in required if col not in source_df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = source_df.copy()
    duration_base = pd.to_numeric(df["foreground_app_duration_sum"], errors="coerce").clip(
        lower=0
    )
    concentration_ratio = pd.to_numeric(df["concentration_ratio"], errors="coerce").clip(
        lower=0,
        upper=1,
    )
    duration_hours, duration_unit = _infer_duration_hours(duration_base)
    sessions, session_col = _resolve_sessions(df)

    app_duration_col = None
    for candidate in [
        "foreground_apps_and_durations",
        "unique_foreground_apps_and_durations",
        "app_durations",
    ]:
        if candidate in df.columns:
            app_duration_col = candidate
            break

    if app_duration_col is not None:
        app_maps = df[app_duration_col].apply(_parse_duration_mapping)
    else:
        n_apps_series = pd.to_numeric(
            df.get("unique_foreground_app_count", pd.Series(6, index=df.index)),
            errors="coerce",
        ).fillna(6)
        app_maps = _synthesize_app_maps(duration_base, concentration_ratio, n_apps_series)
        app_duration_col = "synthesized_from_unique_foreground_app_count"

    features = pd.DataFrame(index=df.index)
    features["focus_intensity"] = np.log1p(duration_base) * concentration_ratio
    features["SFI"] = sessions * (duration_hours / 24.0)
    features["H_norm"] = app_maps.apply(_compute_h_norm)

    features = features.replace([np.inf, -np.inf], np.nan).dropna(how="any")

    metadata = {
        "input_rows": int(len(df)),
        "feature_rows": int(len(features)),
        "dropped_rows": int(len(df) - len(features)),
        "duration_unit_assumption": duration_unit,
        "session_source_column": session_col,
        "app_duration_source_column": app_duration_col,
        "hdbscan_backend": HDBSCAN_BACKEND,
    }
    return features, metadata


def _compute_cluster_metrics(
    X_scaled: np.ndarray,
    labels: np.ndarray,
    exclude_noise: bool,
) -> tuple[float, float, int, int, str]:
    labels_array = np.asarray(labels)

    if exclude_noise:
        mask = labels_array != -1
        X_eval = X_scaled[mask]
        labels_eval = labels_array[mask]
        n_noise = int(np.sum(labels_array == -1))
    else:
        X_eval = X_scaled
        labels_eval = labels_array
        n_noise = 0

    unique_labels = np.unique(labels_eval)
    if X_eval.shape[0] < 2 or len(unique_labels) < 2:
        return (
            float("nan"),
            float("nan"),
            int(len(unique_labels)),
            n_noise,
            "Insufficient valid clusters for silhouette/DBI.",
        )

    silhouette = float(silhouette_score(X_eval, labels_eval))
    dbi = float(davies_bouldin_score(X_eval, labels_eval))
    return silhouette, dbi, int(len(unique_labels)), n_noise, ""


def run_comparison(features: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []

    for combo_name, combo_cols in FEATURE_COMBINATIONS.items():
        X_combo = features[combo_cols].to_numpy(dtype=float)
        X_scaled = MinMaxScaler().fit_transform(X_combo)

        kmeans = KMeans(
            n_clusters=4,
            random_state=RANDOM_STATE,
            init="k-means++",
            n_init="auto",
        )
        kmeans_labels = kmeans.fit_predict(X_scaled)
        k_sil, k_dbi, k_clusters, k_noise, k_note = _compute_cluster_metrics(
            X_scaled,
            kmeans_labels,
            exclude_noise=False,
        )
        rows.append(
            {
                "feature_combination": combo_name,
                "algorithm": "KMeans",
                "silhouette": k_sil,
                "dbi": k_dbi,
                "n_clusters_used": k_clusters,
                "noise_count": k_noise,
                "n_samples": int(len(X_scaled)),
                "note": k_note,
            }
        )

        gmm = GaussianMixture(
            n_components=4,
            random_state=RANDOM_STATE,
            covariance_type="full",
        )
        gmm_labels = gmm.fit_predict(X_scaled)
        g_sil, g_dbi, g_clusters, g_noise, g_note = _compute_cluster_metrics(
            X_scaled,
            gmm_labels,
            exclude_noise=False,
        )
        rows.append(
            {
                "feature_combination": combo_name,
                "algorithm": "GMM",
                "silhouette": g_sil,
                "dbi": g_dbi,
                "n_clusters_used": g_clusters,
                "noise_count": g_noise,
                "n_samples": int(len(X_scaled)),
                "note": g_note,
            }
        )

        hdbscan_kwargs: dict[str, object] = {
            "min_cluster_size": 15,
            "min_samples": 5,
        }
        if "copy" in HDBSCAN.__init__.__code__.co_varnames:
            hdbscan_kwargs["copy"] = False

        hdbscan = HDBSCAN(**hdbscan_kwargs)
        hdbscan_labels = hdbscan.fit_predict(X_scaled)
        h_sil, h_dbi, h_clusters, h_noise, h_note = _compute_cluster_metrics(
            X_scaled,
            hdbscan_labels,
            exclude_noise=True,
        )
        rows.append(
            {
                "feature_combination": combo_name,
                "algorithm": "HDBSCAN",
                "silhouette": h_sil,
                "dbi": h_dbi,
                "n_clusters_used": h_clusters,
                "noise_count": h_noise,
                "n_samples": int(len(X_scaled)),
                "note": h_note,
            }
        )

    return pd.DataFrame(rows)


def build_summary_table(results_df: pd.DataFrame) -> pd.DataFrame:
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
    def _format_cell(value: object) -> str:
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
            "| "
            + " | ".join(_format_cell(row[col]) for col in headers)
            + " |"
        )

    return "\n".join(lines)


def save_outputs(
    source_df: pd.DataFrame,
    feature_df: pd.DataFrame,
    results_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    metadata: dict,
    output_dir: Path = OUTPUT_DIR,
) -> tuple[Path, Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)

    source_path = output_dir / "source_data_used.csv"
    features_path = output_dir / "derived_features.csv"
    results_path = output_dir / "comparison_metrics_long.csv"
    summary_path = output_dir / "comparison_metrics_summary.csv"
    markdown_path = output_dir / "comparison_metrics_summary.md"
    metadata_path = output_dir / "comparison_metadata.json"

    source_df.to_csv(source_path, index=False)
    feature_df.to_csv(features_path, index=False)
    results_df.to_csv(results_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    markdown_text = _to_markdown_table(summary_df)
    markdown_path.write_text(markdown_text, encoding="utf-8")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return results_path, summary_path, markdown_path


def main() -> None:
    source_df = generate_mock_source_df(n_rows=1600, random_state=RANDOM_STATE)
    features_df, metadata = build_feature_frame(source_df)
    results_df = run_comparison(features_df)
    summary_df = build_summary_table(results_df)

    results_path, summary_path, markdown_path = save_outputs(
        source_df=source_df,
        feature_df=features_df,
        results_df=results_df,
        summary_df=summary_df,
        metadata=metadata,
        output_dir=OUTPUT_DIR,
    )

    print("=== Metadata ===")
    print(json.dumps(metadata, indent=2))
    print("\n=== Comparison Table ===")
    print(_to_markdown_table(summary_df))
    print("\n=== Saved Outputs ===")
    print(f"Long metrics CSV: {results_path}")
    print(f"Summary CSV: {summary_path}")
    print(f"Summary Markdown: {markdown_path}")


if __name__ == "__main__":
    main()
