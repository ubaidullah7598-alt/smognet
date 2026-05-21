"""Anomaly detection summary helpers for the web dashboard."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SPIKES_PATH = ROOT / "outputs" / "spikes_detected.csv"


def get_spike_detection_summary():
    if not SPIKES_PATH.exists():
        return {"rows": 0, "spikes": 0}
    df = pd.read_csv(SPIKES_PATH, low_memory=False)
    if "is_spike" not in df.columns:
        return {"rows": int(len(df)), "spikes": 0}
    spikes = df["is_spike"].astype(str).str.lower().isin(["true", "1", "yes"]).sum()
    return {"rows": int(len(df)), "spikes": int(spikes)}
