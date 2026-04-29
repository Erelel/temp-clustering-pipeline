from datetime import datetime
from pathlib import Path

SKEWNESS_THRESHOLD = 1.0

PIPELINE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PIPELINE_DIR.parent
DEFAULT_RESULT_DIR = PROJECT_ROOT / "result"
RUN_DATE_TAG = datetime.now().strftime("%m%d")
DEFAULT_IMAGE_DIR = DEFAULT_RESULT_DIR / f"{RUN_DATE_TAG}_dbscan_image"
DEFAULT_CSV_DIR = DEFAULT_RESULT_DIR / f"{RUN_DATE_TAG}_dbscan_csv"
DEFAULT_MAIN_CSV = PROJECT_ROOT / "mendeley_v5.csv"

MINMAX_FEATURE_RANGE = (0.0, 1.0)

DEFAULT_EPS = 0.12
DEFAULT_MIN_SAMPLES = 10
DEFAULT_EPS_GRID = [0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25]
DEFAULT_MIN_SAMPLES_GRID = [5, 8, 10, 12, 15]

REQUIRED_SOURCE_COLUMNS = [
    "foreground_app_duration_sum",
    "foreground_app_switch_per_hour",
    "concentration_ratio",
]

DERIVED_FEATURE_COLUMNS = ["focus_intensity", "switch_frequency"]


def resolve_project_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path
