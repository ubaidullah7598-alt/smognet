"""City coordinate and Leaflet-ready map data helpers."""

import pandas as pd


CITY_COORDINATES = {
    "Lahore": {"lat": 31.5204, "lon": 74.3587},
    "Karachi": {"lat": 24.8607, "lon": 67.0011},
    "Islamabad": {"lat": 33.6844, "lon": 73.0479},
    "Rawalpindi": {"lat": 33.5651, "lon": 73.0169},
    "Faisalabad": {"lat": 31.4504, "lon": 73.1350},
    "Multan": {"lat": 30.1575, "lon": 71.5249},
    "Peshawar": {"lat": 34.0151, "lon": 71.5249},
    "Quetta": {"lat": 30.1798, "lon": 66.9750},
    "Hyderabad": {"lat": 25.3960, "lon": 68.3578},
    "Gujranwala": {"lat": 32.1877, "lon": 74.1945},
    "Sialkot": {"lat": 32.4945, "lon": 74.5229},
    "Bahawalpur": {"lat": 29.3956, "lon": 71.6836},
    "Sukkur": {"lat": 27.7052, "lon": 68.8574},
    "Mardan": {"lat": 34.1986, "lon": 72.0404},
}

PAKISTAN_CENTER = {"lat": 30.3753, "lon": 69.3451}
POLLUTANTS = ["PM2.5", "PM10", "CO", "NO2"]


def _normalize_city(city):
    return str(city or "").strip().title()


def get_city_coordinates(city):
    return CITY_COORDINATES.get(_normalize_city(city), PAKISTAN_CENTER)


def get_marker_color(status, risk_level):
    status_text = str(status or "").lower()
    risk_text = str(risk_level or "").lower()
    if "spike" in status_text or risk_text in {"high", "severe", "extreme"}:
        return "#dc2626"
    if risk_text == "moderate":
        return "#f59e0b"
    return "#16a34a"


def create_city_prediction_map_data(city, prediction_result):
    coords = get_city_coordinates(city)
    values = prediction_result.get("current_values", {}) if prediction_result else {}
    sources = prediction_result.get("probable_sources", ["None"]) if prediction_result else ["None"]
    source_text = ", ".join(sources) if isinstance(sources, list) else str(sources)
    status = prediction_result.get("status", "Unknown") if prediction_result else "Unknown"
    risk_level = prediction_result.get("risk_level", "Unknown") if prediction_result else "Unknown"
    return {
        "city": _normalize_city(city),
        "lat": coords["lat"],
        "lon": coords["lon"],
        "status": status,
        "risk_level": risk_level,
        "color": get_marker_color(status, risk_level),
        "pm25": round(float(values.get("PM2.5", 0.0)), 2),
        "pm10": round(float(values.get("PM10", 0.0)), 2),
        "probable_source": source_text,
        "alert": prediction_result.get("public_alert", "No alert available.") if prediction_result else "No alert available.",
    }


def _pollution_status(pm25):
    if pm25 >= 250:
        return "Severe"
    if pm25 >= 150:
        return "High"
    if pm25 >= 75:
        return "Moderate"
    return "Normal"


def create_dataset_city_pollution_map_data(dataset):
    if dataset is None or dataset.empty or "city" not in dataset.columns:
        return {"center": PAKISTAN_CENTER, "markers": []}

    pollutant_cols = [col for col in POLLUTANTS if col in dataset.columns]
    if not pollutant_cols:
        return {"center": PAKISTAN_CENTER, "markers": []}

    data = dataset.copy()
    data["city"] = data["city"].astype(str).str.strip().str.title()
    grouped = data.groupby("city")[pollutant_cols].mean(numeric_only=True).reset_index()

    markers = []
    for _, row in grouped.iterrows():
        city = row["city"]
        coords = get_city_coordinates(city)
        pm25 = float(row.get("PM2.5", 0.0) or 0.0)
        level = _pollution_status(pm25)
        markers.append(
            {
                "city": city,
                "lat": coords["lat"],
                "lon": coords["lon"],
                "status": level,
                "risk_level": level,
                "color": get_marker_color(level, level),
                "pm25": round(pm25, 2),
                "pm10": round(float(row.get("PM10", 0.0) or 0.0), 2),
                "co": round(float(row.get("CO", 0.0) or 0.0), 2),
                "no2": round(float(row.get("NO2", 0.0) or 0.0), 2),
            }
        )
    return {"center": PAKISTAN_CENTER, "markers": markers}


def dataset_map_dataframe(dataset):
    markers = create_dataset_city_pollution_map_data(dataset)["markers"]
    return pd.DataFrame(markers)
