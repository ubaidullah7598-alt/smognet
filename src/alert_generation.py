"""Public alert loading helpers for the Flask web UI."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ALERTS_PATH = ROOT / "outputs" / "alerts_generated.csv"


def _risk_from_level(level):
    try:
        value = int(level)
    except Exception:
        return "Moderate"
    if value >= 5:
        return "Severe"
    if value >= 3:
        return "High"
    if value >= 2:
        return "Moderate"
    return "Low"


def load_public_alerts(limit=60):
    if not ALERTS_PATH.exists():
        return []
    df = pd.read_csv(ALERTS_PATH, parse_dates=["datetime"], low_memory=False)
    if df.empty:
        return []
    df = df.sort_values("datetime", ascending=False).head(limit)
    alerts = []
    for _, row in df.iterrows():
        risk_level = _risk_from_level(row.get("alert_level", 3))
        alerts.append(
            {
                "city": row.get("city", "Unknown"),
                "datetime": row.get("datetime").strftime("%Y-%m-%d %H:%M:%S") if pd.notna(row.get("datetime")) else "Unknown",
                "risk_level": risk_level,
                "probable_source": row.get("source_class", "Unknown"),
                "severity": row.get("spike_severity", risk_level),
                "message": row.get("alert_text", ""),
                "details": row.get("alert_details", ""),
                "recommended_actions": row.get("alert_recommendation", ""),
            }
        )
    return alerts
