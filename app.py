"""Flask web application for SmogNet AI."""

from flask import Flask, jsonify, render_template, request
import pandas as pd
import plotly.express as px

from src.alert_generation import load_public_alerts
from src.anomaly_detection import get_spike_detection_summary
from src.dataset_analysis import build_dataset_charts, get_dataset_overview, get_dataset_payload, load_dataset
from src.feature_engineering import describe_feature_engineering
from src.feature_extraction import get_feature_columns
from src.map_visualization import CITY_COORDINATES, create_city_prediction_map_data, create_dataset_city_pollution_map_data
from src.model_evaluation import evaluate_models
from src.realtime_predictor import predict_realtime_input
from src.source_classification import get_source_classification_counts


app = Flask(__name__)
app.config["SECRET_KEY"] = "smognet-web-local-dev"

LAST_PREDICTION = None


def _as_float(form, key):
    return float(form.get(key, 0.0) or 0.0)


def _prediction_charts(result):
    current = result.get("current_values", {})
    baseline = result.get("baseline_values", {})
    pollutant_df = pd.DataFrame({"Pollutant": list(current.keys()), "Value": list(current.values())})
    pollutant_fig = px.bar(pollutant_df, x="Pollutant", y="Value", color="Value", color_continuous_scale="Turbo", title="Current Pollutant Values")

    rows = []
    for pollutant, value in current.items():
        rows.append({"Pollutant": pollutant, "Type": "Current", "Value": value})
        rows.append({"Pollutant": pollutant, "Type": "Baseline", "Value": baseline.get(pollutant, 0.0)})
    baseline_fig = px.bar(pd.DataFrame(rows), x="Pollutant", y="Value", color="Type", barmode="group", title="Current vs Baseline")

    contributions = result.get("source_contributions") or {"No dominant source": 100}
    source_fig = px.pie(
        pd.DataFrame({"Source": list(contributions.keys()), "Contribution": list(contributions.values())}),
        values="Contribution",
        names="Source",
        hole=0.45,
        title="Source Contribution",
    )
    return {
        "pollutants": pollutant_fig.to_json(),
        "baseline": baseline_fig.to_json(),
        "sources": source_fig.to_json(),
    }


def _read_prediction_payload(source):
    city = (source.get("city") or "Lahore").strip()
    return {
        "city": city,
        "datetime_value": source.get("datetime") or source.get("datetime_value") or "2024-11-15 18:00:00",
        "pm25": _as_float(source, "pm25"),
        "pm10": _as_float(source, "pm10"),
        "no": _as_float(source, "no"),
        "no2": _as_float(source, "no2"),
        "so2": _as_float(source, "so2"),
        "nh3": _as_float(source, "nh3"),
        "co": _as_float(source, "co"),
        "o3": _as_float(source, "o3"),
    }


def _run_prediction(payload):
    result = predict_realtime_input(
        payload["city"],
        payload["datetime_value"],
        payload["pm25"],
        payload["pm10"],
        payload["no"],
        payload["no2"],
        payload["so2"],
        payload["nh3"],
        payload["co"],
        payload["o3"],
    )
    return {
        "result": result,
        "charts": _prediction_charts(result),
        "map_data": create_city_prediction_map_data(result["city"], result),
    }


@app.get("/")
def index():
    spike_summary = get_spike_detection_summary()
    return render_template(
        "index.html",
        spike_summary=spike_summary,
        feature_columns=get_feature_columns(),
        engineering_notes=describe_feature_engineering(),
    )


@app.get("/dashboard")
def dashboard():
    dataset = load_dataset()
    return render_template(
        "dashboard.html",
        summary=get_dataset_overview(dataset),
        alerts=load_public_alerts(limit=3),
        source_counts=get_source_classification_counts()[:6],
        spike_summary=get_spike_detection_summary(),
    )


@app.get("/prediction")
def prediction():
    return render_template("prediction.html", cities=list(CITY_COORDINATES.keys()), prediction=None)


@app.post("/predict")
def predict():
    global LAST_PREDICTION
    try:
        payload = _read_prediction_payload(request.form)
        prediction_payload = _run_prediction(payload)
        LAST_PREDICTION = prediction_payload
        return render_template("prediction.html", cities=list(CITY_COORDINATES.keys()), prediction=prediction_payload)
    except Exception as exc:
        return render_template("prediction.html", cities=list(CITY_COORDINATES.keys()), prediction=None, error=str(exc)), 400


@app.get("/analytics")
def analytics():
    dataset = load_dataset()
    summary = get_dataset_overview(dataset)
    charts = build_dataset_charts(dataset)
    map_data = create_dataset_city_pollution_map_data(dataset)
    return render_template("analytics.html", summary=summary, charts=charts, map_data=map_data)


@app.get("/evaluation")
def evaluation():
    return render_template("evaluation.html", evaluation=evaluate_models())


@app.get("/map")
def city_map():
    dataset = load_dataset()
    dataset_map = create_dataset_city_pollution_map_data(dataset)
    active_prediction = LAST_PREDICTION or _run_prediction(
        {
            "city": "Lahore",
            "datetime_value": "2024-11-15 18:00:00",
            "pm25": 250.0,
            "pm10": 360.0,
            "no": 80.0,
            "no2": 120.0,
            "so2": 40.0,
            "nh3": 55.0,
            "co": 6.0,
            "o3": 90.0,
        }
    )
    return render_template("dashboard.html", summary=get_dataset_overview(dataset), alerts=load_public_alerts(limit=3), source_counts=get_source_classification_counts()[:6], spike_summary=get_spike_detection_summary(), focus_map=True, prediction=active_prediction, dataset_map=dataset_map)


@app.get("/alerts")
def alerts():
    return render_template("alerts.html", alerts=load_public_alerts(limit=80))


@app.get("/api/dataset-summary")
def api_dataset_summary():
    return jsonify(get_dataset_overview(load_dataset()))


@app.get("/api/charts")
def api_charts():
    return jsonify(build_dataset_charts(load_dataset()))


@app.get("/api/model-evaluation")
def api_model_evaluation():
    return jsonify(evaluate_models())


@app.post("/api/predict")
def api_predict():
    global LAST_PREDICTION
    try:
        source = request.get_json(silent=True) or request.form
        payload = _read_prediction_payload(source)
        prediction_payload = _run_prediction(payload)
        LAST_PREDICTION = prediction_payload
        return jsonify(prediction_payload)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.get("/api/city-map-data")
def api_city_map_data():
    city = request.args.get("city", "Lahore")
    if LAST_PREDICTION and LAST_PREDICTION["result"]["city"].lower() == city.lower():
        return jsonify(LAST_PREDICTION["map_data"])
    result = predict_realtime_input(city, "2024-11-15 18:00:00", 250, 360, 80, 120, 40, 55, 6, 90)
    return jsonify(create_city_prediction_map_data(result["city"], result))


@app.get("/api/dataset-map-data")
def api_dataset_map_data():
    return jsonify(create_dataset_city_pollution_map_data(load_dataset()))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)
