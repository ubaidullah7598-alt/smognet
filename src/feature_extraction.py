"""Feature extraction metadata helpers."""

from pathlib import Path
import pickle


ROOT = Path(__file__).resolve().parents[1]
FEATURE_COLUMNS = ROOT / "models" / "feature_columns.pkl"


def get_feature_columns():
    if not FEATURE_COLUMNS.exists():
        return []
    with FEATURE_COLUMNS.open("rb") as f:
        return list(pickle.load(f))
