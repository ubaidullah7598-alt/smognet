"""Manual real-time prediction for the Flask SmogNet web app."""

from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from joblib import load


ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
POLLUTANTS = ["PM2.5", "PM10", "NO", "NO2", "SO2", "NH3", "CO", "O3"]
DEFAULT_FEATURE_COLUMNS = [
    "PM2.5",
    "PM10",
    "NO",
    "NO2",
    "SO2",
    "NH3",
    "CO",
    "O3",
    "hour",
    "day",
    "month",
    "season",
    "weekday",
    "is_weekend",
    "PM10_PM25_ratio",
    "NO_NO2_ratio",
    "NH3_CO_ratio",
    "total_pollution_index",
]
SOURCE_LABELS = ["Crop Burning", "Vehicular Emissions", "Industrial Emissions", "Dust", "Mixed Sources"]


def _season_code(month):
    if month in (12, 1, 2):
        return 0
    if month in (3, 4, 5):
        return 1
    if month in (6, 7, 8):
        return 2
    return 3


def _load_pickle(path, default=None):
    if not path.exists():
        return default
    with path.open("rb") as f:
        return pickle.load(f)


def _safe_load_joblib(path):
    if not path.exists():
        return None
    try:
        return load(path)
    except Exception:
        return None


def _baseline_dict_from_csv(path):
    if not path.exists():
        return None
    df = pd.read_csv(path)
    required = {"city", "season", "pollutant", "mean", "std"}
    if not required.issubset(df.columns):
        return None

    baselines = {}
    for _, row in df.iterrows():
        city = str(row["city"]).strip().title()
        season = int(row["season"])
        pollutant = str(row["pollutant"]).strip()
        baselines.setdefault(city, {}).setdefault(season, {})[pollutant] = {
            "mean": float(row["mean"]),
            "std": float(row["std"]) if float(row["std"]) > 0 else 1.0,
            "p90": float(row.get("p90", row["mean"])),
            "p95": float(row.get("p95", row["mean"])),
            "p99": float(row.get("p99", row["mean"])),
        }
    return baselines


def _load_artifacts():
    baselines = _baseline_dict_from_csv(MODELS / "baseline_city_season.csv")
    if baselines is None:
        baselines = _load_pickle(MODELS / "city_season_baselines.pkl")
    if baselines is None:
        baselines = _load_pickle(MODELS / "baselines.pkl")
    if baselines is None:
        raise FileNotFoundError("No baseline model found. Run the full pipeline first.")

    return {
        "baselines": baselines,
        "feature_columns": _load_pickle(MODELS / "feature_columns.pkl", DEFAULT_FEATURE_COLUMNS),
        "scaler": _safe_load_joblib(MODELS / "scaler.pkl"),
        "pca": _safe_load_joblib(MODELS / "pca.pkl"),
        "isolation_forest": _safe_load_joblib(MODELS / "isolation_forest.pkl"),
        "source_classifier": _safe_load_joblib(MODELS / "source_classifier.pkl"),
    }


def _aggregate_pollutant_stats(baselines, pollutant, city=None):
    values = {"mean": [], "std": [], "p90": [], "p95": [], "p99": []}
    city_items = [(city, baselines.get(city, {}))] if city in baselines else baselines.items()
    for _, city_data in city_items:
        for season_data in city_data.values():
            stat = season_data.get(pollutant, {})
            for key in values:
                if key in stat:
                    values[key].append(float(stat[key]))

    mean = float(np.mean(values["mean"])) if values["mean"] else 0.0
    std = float(np.mean(values["std"])) if values["std"] else 1.0
    return {
        "mean": mean,
        "std": std if std > 0 else 1.0,
        "p90": float(np.mean(values["p90"])) if values["p90"] else mean + 1.3 * std,
        "p95": float(np.mean(values["p95"])) if values["p95"] else mean + 1.7 * std,
        "p99": float(np.mean(values["p99"])) if values["p99"] else mean + 2.4 * std,
    }


def _baseline_for_row(df, baselines):
    city = df.loc[0, "city"]
    season = int(df.loc[0, "season"])
    base = baselines.get(city, {}).get(season)
    if base is not None:
        return base, False
    fallback = {pollutant: _aggregate_pollutant_stats(baselines, pollutant, city=city) for pollutant in POLLUTANTS}
    return fallback, True


def _standardize_and_clean(df, baselines):
    df.columns = [str(c).strip() for c in df.columns]
    df["city"] = df["city"].astype(str).str.strip().str.title()
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    if df["datetime"].isna().any():
        raise ValueError("DateTime could not be parsed. Try a format like 2024-11-15 18:00:00.")

    for col in POLLUTANTS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df.loc[df[col] < 0, col] = np.nan

    temp = df.copy()
    temp["season"] = _season_code(int(temp.loc[0, "datetime"].month))
    baseline, _ = _baseline_for_row(temp, baselines)
    for col in POLLUTANTS:
        fill_value = baseline.get(col, {}).get("mean", _aggregate_pollutant_stats(baselines, col)["mean"])
        df[col] = df[col].fillna(float(fill_value))
    return df


def _engineer_features(df):
    dt = df.loc[0, "datetime"]
    df["hour"] = dt.hour
    df["day"] = dt.day
    df["month"] = dt.month
    df["season"] = _season_code(dt.month)
    df["weekday"] = dt.weekday()
    df["is_weekend"] = int(dt.weekday() >= 5)
    df["PM10_PM25_ratio"] = df["PM10"] / (df["PM2.5"] + 0.001)
    df["NO_NO2_ratio"] = df["NO"] / (df["NO2"] + 0.001)
    df["NH3_CO_ratio"] = df["NH3"] / (df["CO"] + 0.001)
    df["total_pollution_index"] = (
        df["PM2.5"] * 0.35
        + df["PM10"] * 0.20
        + df["NO2"] * 0.15
        + df["SO2"] * 0.10
        + df["CO"] * 10 * 0.10
        + df["O3"] * 0.10
    )
    return df


def _extract_features(df, feature_columns, scaler=None, pca=None):
    X = df.reindex(columns=feature_columns, fill_value=0.0).fillna(0.0)
    transformed = scaler.transform(X) if scaler is not None else X.to_numpy(dtype=float)
    if pca is not None:
        transformed = pca.transform(transformed)
    return X, transformed


def _pollutant_analysis(df, baselines):
    baseline, used_fallback = _baseline_for_row(df, baselines)
    z_scores = {}
    baseline_values = {}
    high_pollutants = []
    reasons = []

    for pollutant in POLLUTANTS:
        value = float(df.loc[0, pollutant])
        stats = baseline.get(pollutant, {})
        mean = float(stats.get("mean", 0.0))
        std = float(stats.get("std", 1.0)) or 1.0
        p90 = float(stats.get("p90", mean + 1.3 * std))
        p95 = float(stats.get("p95", mean + 1.7 * std))
        z = (value - mean) / (std + 1e-9)
        z_scores[pollutant] = z
        baseline_values[pollutant] = mean

        if value > p95 and z > 1.5:
            high_pollutants.append(pollutant)
            reasons.append(f"{pollutant} is much higher than the learned city-season baseline.")
        elif value > p90 and z > 1.0:
            reasons.append(f"{pollutant} is moderately above the learned city-season baseline.")

    if used_fallback:
        reasons.append("A fallback baseline was used because this city-season pair was not present in training.")
    return z_scores, baseline_values, high_pollutants, reasons


def _risk_level(score, status):
    if status == "Normal" or score < 1.5:
        return "Low"
    if score < 3.0:
        return "Moderate"
    if score < 5.0:
        return "High"
    return "Severe"


def _recommended_actions(risk_level, sources):
    if risk_level == "Low":
        return [
            "Continue normal activities while checking local air quality updates.",
            "Sensitive people should monitor symptoms during outdoor activity.",
        ]
    actions = ["Avoid outdoor activity.", "Wear a mask if going outside.", "Keep windows closed."]
    if risk_level in ("High", "Severe"):
        actions.append("Use an air purifier if available.")
    if "Vehicular Emissions" in sources:
        actions.append("Avoid busy roads and traffic-heavy areas.")
    if "Dust" in sources or "Dust Storm" in sources:
        actions.append("Cover your nose and mouth during dusty conditions.")
    if "Industrial Emissions" in sources:
        actions.append("Stay away from suspected industrial emission areas.")
    return list(dict.fromkeys(actions))


def _normalize_contributions(scores):
    positive = {k: max(float(v), 0.0) for k, v in scores.items() if max(float(v), 0.0) > 0}
    total = sum(positive.values())
    if total <= 0:
        return {}
    return {k: int(round(v / total * 100)) for k, v in positive.items()}


def _hybrid_source_scores(df, z_scores):
    pm_ratio = float(df.loc[0, "PM10_PM25_ratio"])
    no_no2_ratio = float(df.loc[0, "NO_NO2_ratio"])
    nh3_co_ratio = float(df.loc[0, "NH3_CO_ratio"])
    scores = {"Crop Burning": 0.0, "Vehicular Emissions": 0.0, "Industrial Emissions": 0.0, "Dust": 0.0}
    reasons = []

    nh3_high = z_scores.get("NH3", 0.0) > 1.0
    co_high = z_scores.get("CO", 0.0) > 1.0
    no_high = z_scores.get("NO", 0.0) > 1.0
    no2_high = z_scores.get("NO2", 0.0) > 1.0
    so2_high = z_scores.get("SO2", 0.0) > 1.0
    pm10_high = z_scores.get("PM10", 0.0) > 1.0

    if nh3_high and co_high:
        scores["Crop Burning"] = 45 + min((z_scores["NH3"] + z_scores["CO"]) * 5, 25)
        reasons.append("NH3 and CO are elevated together, which suggests crop or biomass burning.")
    elif nh3_high or co_high:
        scores["Crop Burning"] = 20

    if no_high and no2_high:
        scores["Vehicular Emissions"] = 40 + min((z_scores["NO"] + z_scores["NO2"]) * 5, 25)
        reasons.append("NO and NO2 are both elevated, which suggests vehicular emissions.")
    elif no_high or no2_high:
        scores["Vehicular Emissions"] = 18

    if so2_high:
        scores["Industrial Emissions"] = 35 + min(z_scores["SO2"] * 8, 30)
        reasons.append("SO2 is elevated, which can indicate industrial emissions.")

    if pm_ratio > 2.5 and pm10_high:
        scores["Dust"] = 35 + min((pm_ratio - 2.5) * 10, 30)
        reasons.append("PM10 is much greater than PM2.5, which may indicate dust contribution.")

    if no_no2_ratio > 2.5 and no_high:
        reasons.append("The NO/NO2 ratio is high, which can occur near fresh combustion sources.")
    if nh3_co_ratio > 10 and nh3_high:
        reasons.append("The NH3/CO ratio is high, adding evidence for ammonia-rich pollution.")
    return scores, reasons


def _model_source_scores(source_classifier, X_transformed):
    if source_classifier is None:
        return {}
    try:
        if hasattr(source_classifier, "predict_proba"):
            probabilities = source_classifier.predict_proba(X_transformed)[0]
            classes = getattr(source_classifier, "classes_", SOURCE_LABELS[: len(probabilities)])
            return {str(label): float(prob) * 100 for label, prob in zip(classes, probabilities)}
        prediction = source_classifier.predict(X_transformed)[0]
        return {str(prediction): 100.0}
    except Exception:
        return {}


def _detect_status(X_transformed, artifacts, high_pollutants, z_scores):
    score = max([max(z, 0.0) for z in z_scores.values()] + [0.0])
    model_used = False
    model_spike = False
    model_score = None
    model = artifacts["isolation_forest"]

    if model is not None:
        try:
            pred = int(model.predict(X_transformed)[0])
            model_spike = pred == -1
            model_used = True
            if hasattr(model, "decision_function"):
                model_score = abs(float(model.decision_function(X_transformed)[0]))
        except Exception:
            model_used = False

    status = "Spike Detected" if high_pollutants or model_spike else "Normal"
    if model_score is not None:
        score = max(score, model_score)
    return status, round(float(score), 4), model_used


def _build_public_alert(city, risk_level, status, sources, high_pollutants, recommended_actions):
    affected = "children, elderly people, outdoor workers, and respiratory or heart patients"
    if status == "Normal":
        return (
            f"Air quality in {city} is currently at a low risk level based on the learned baseline. "
            "No unusual pollution source pattern is detected in this reading. "
            f"{affected.capitalize()} should still monitor symptoms and follow local air quality updates."
        )
    pollutant_text = ", ".join(high_pollutants[:4]) if high_pollutants else "unusual pollutant levels"
    source_text = ", ".join(sources) if sources else "mixed or unclear sources"
    actions_text = ", ".join(action.lower().rstrip(".") for action in recommended_actions[:3])
    return (
        f"Air quality in {city} is currently at a {risk_level.lower()} risk level due to unusual {pollutant_text} levels. "
        f"The pattern may be linked to {source_text}. "
        f"{affected.capitalize()} should reduce exposure and avoid unnecessary outdoor activity. "
        f"Use protective actions such as {actions_text}, and follow official air quality updates."
    )


def predict_realtime_input(city, datetime_value, pm25, pm10, no, no2, so2, nh3, co, o3):
    """Predict one manual pollution reading and return a web-safe result dict."""
    artifacts = _load_artifacts()
    df = pd.DataFrame(
        [
            {
                "city": city,
                "datetime": datetime_value,
                "PM2.5": pm25,
                "PM10": pm10,
                "NO": no,
                "NO2": no2,
                "SO2": so2,
                "NH3": nh3,
                "CO": co,
                "O3": o3,
            }
        ]
    )
    df = _standardize_and_clean(df, artifacts["baselines"])
    df = _engineer_features(df)
    _, X_transformed = _extract_features(df, artifacts["feature_columns"], artifacts["scaler"], artifacts["pca"])
    z_scores, baseline_values, high_pollutants, reasons = _pollutant_analysis(df, artifacts["baselines"])
    status, anomaly_score, model_used = _detect_status(X_transformed, artifacts, high_pollutants, z_scores)

    hybrid_scores, source_reasons = _hybrid_source_scores(df, z_scores)
    source_scores = hybrid_scores.copy()
    for label, value in _model_source_scores(artifacts["source_classifier"], X_transformed).items():
        source_scores[label] = max(source_scores.get(label, 0.0), float(value))

    source_contributions = _normalize_contributions(source_scores)
    probable_sources = [k for k, v in source_contributions.items() if v >= 15 and k != "Mixed Sources"]
    if status == "Normal":
        probable_sources = []
        source_contributions = {}

    reasons.extend(source_reasons)
    if model_used:
        reasons.append("The saved IsolationForest model was used as an additional anomaly signal.")
    if not reasons:
        reasons.append("The reading is close to the learned city-season baseline across major pollutants.")

    risk_level = _risk_level(anomaly_score, status)
    recommended_actions = _recommended_actions(risk_level, probable_sources)
    public_alert = _build_public_alert(df.loc[0, "city"], risk_level, status, probable_sources, high_pollutants, recommended_actions)

    result = {
        "city": df.loc[0, "city"],
        "datetime": df.loc[0, "datetime"].strftime("%Y-%m-%d %H:%M:%S"),
        "status": status,
        "risk_level": risk_level,
        "anomaly_score": anomaly_score,
        "probable_sources": probable_sources if probable_sources else ["None"],
        "source_contributions": source_contributions,
        "reasons": list(dict.fromkeys(reasons)),
        "recommended_actions": recommended_actions,
        "public_alert": public_alert,
        "current_values": {p: float(df.loc[0, p]) for p in POLLUTANTS},
        "baseline_values": baseline_values,
        "ratios": {
            "PM10/PM2.5": round(float(df.loc[0, "PM10_PM25_ratio"]), 3),
            "NO/NO2": round(float(df.loc[0, "NO_NO2_ratio"]), 3),
            "NH3/CO": round(float(df.loc[0, "NH3_CO_ratio"]), 3),
        },
        "z_scores": {k: round(float(v), 3) for k, v in z_scores.items()},
        "model_used": model_used,
    }
    result["probable_source"] = ", ".join(result["probable_sources"])
    result["reason"] = " ".join(result["reasons"])
    return result
