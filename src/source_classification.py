"""Source classification summary helpers."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CLASSIFIED_PATH = ROOT / "outputs" / "spikes_classified.csv"


def get_source_classification_counts():
    if not CLASSIFIED_PATH.exists():
        return []
    df = pd.read_csv(CLASSIFIED_PATH, low_memory=False)
    if "source_class" not in df.columns:
        return []
    if "is_spike" in df.columns:
        df = df[df["is_spike"].astype(str).str.lower().isin(["true", "1", "yes"])]
    counts = df["source_class"].fillna("Unknown").value_counts().reset_index()
    counts.columns = ["source_class", "count"]
    return counts.to_dict(orient="records")
