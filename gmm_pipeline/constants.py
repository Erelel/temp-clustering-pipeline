from datetime import datetime
from pathlib import Path

RANDOM_STATE = 42
SKEWNESS_THRESHOLD = 1.0

PIPELINE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PIPELINE_DIR.parent
DEFAULT_RESULT_DIR = PROJECT_ROOT / "result"
RUN_DATE_TAG = datetime.now().strftime("%m%d")
DEFAULT_IMAGE_DIR = DEFAULT_RESULT_DIR / f"{RUN_DATE_TAG}_gmm_image"
DEFAULT_CSV_DIR = DEFAULT_RESULT_DIR / f"{RUN_DATE_TAG}_gmm_csv"
DEFAULT_MAIN_CSV = PROJECT_ROOT / "mendeley_v5.csv"

MINMAX_FEATURE_RANGE = (0.0, 1.0)

DEFAULT_N_COMPONENTS = 4
DEFAULT_COVARIANCE_TYPE = "full"
DEFAULT_COVARIANCE_TYPES = ["full", "diag", "tied", "spherical"]

REQUIRED_SOURCE_COLUMNS = [
    "foreground_app_duration_sum",
    "foreground_app_switch_per_hour",
    "concentration_ratio",
]

DERIVED_FEATURE_COLUMNS = ["focus_intensity", "switch_frequency"]


def resolve_project_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path
