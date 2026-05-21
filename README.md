# SmogNet Web

SmogNet Web is a Flask, Bootstrap, JavaScript, Plotly, and Leaflet version of the SmogNet air quality intelligence dashboard.

## Features

- Real-time city prediction using the existing SmogNet ML pipeline
- Preprocessing, feature engineering, and feature extraction modules kept separate from Flask routes
- Spike/anomaly detection and source classification outputs
- Public health alert generation and alert history cards
- Dataset analyzer with summary tables and Plotly graphs
- City and Pakistan-wide pollution maps using Leaflet and OpenStreetMap
- XGBoost and Random Forest evaluation using saved `X_test.csv` and `y_test.csv`
- Real accuracy, precision, recall, F1-score, confusion matrix, ROC curve when available, classification report, and feature importance
- Responsive Bootstrap 5 UI with dark/light theme toggle

## Setup

```bash
cd d:/hackaton/Training/smognet_web
pip install -r requirements.txt
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

## Folder Structure

```text
smognet_web/
├── app.py
├── requirements.txt
├── README.md
├── src/
├── models/
├── data/
├── outputs/
├── templates/
└── static/
```

## ML Pipeline

The Flask app does not place ML logic in templates. Routes call functions from `src/`.

The real-time predictor loads saved baseline/model artifacts from `models/`, cleans the manual input, engineers calendar and pollutant-ratio features, extracts model-ready features, runs anomaly logic, classifies probable sources, and returns reasons, source contributions, recommended actions, and a public alert.

Dataset analytics load `data/pakistan_air_quality.csv` and generated outputs from `outputs/`. Model evaluation loads saved XGBoost and Random Forest models plus `X_test.csv` and `y_test.csv`; if required artifacts are missing, the UI shows a clear message instead of fake metrics.

## Screenshot Placeholders

- `static/assets/home.png`
- `static/assets/prediction.png`
- `static/assets/analytics.png`
- `static/assets/evaluation.png`
- `static/assets/maps.png`
