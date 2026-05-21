"""Real model evaluation for saved SmogNet classifiers."""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from joblib import load
from sklearn.metrics import accuracy_score, auc, classification_report, confusion_matrix, precision_recall_fscore_support, roc_curve
from sklearn.preprocessing import label_binarize


ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"


def _load_label_encoder():
    path = MODELS / "label_encoder.pkl"
    if not path.exists():
        return None
    try:
        return load(path)
    except Exception:
        return None


def _find_models():
    candidates = {
        "Random Forest": ["random_forest.pkl", "rf_classifier.pkl"],
        "XGBoost": ["xgboost_model.pkl", "xgboost.pkl", "xgb_classifier.pkl"],
    }
    found = {}
    for name, filenames in candidates.items():
        for filename in filenames:
            path = MODELS / filename
            if path.exists():
                found[name] = path
                break
    return found


def _load_test_data():
    x_path = OUTPUTS / "X_test.csv"
    y_path = OUTPUTS / "y_test.csv"
    if not x_path.exists() or not y_path.exists():
        return None, None, "Real evaluation cannot be calculated because X_test.csv or y_test.csv is missing."
    X_test = pd.read_csv(x_path)
    y_df = pd.read_csv(y_path)
    if y_df.empty:
        return None, None, "Real evaluation cannot be calculated because y_test labels are missing."
    return X_test, y_df[y_df.columns[0]], None


def _display_labels(values, label_encoder=None):
    series = pd.Series(values)
    if label_encoder is None:
        return series.astype(str)
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all():
        codes = numeric.astype(int).to_numpy()
        valid = (codes >= 0) & (codes < len(label_encoder.classes_))
        if valid.all():
            return pd.Series(label_encoder.inverse_transform(codes), index=series.index).astype(str)
    return series.astype(str)


def _confusion_matrix_json(model_name, y_true, y_pred):
    labels = sorted(set(pd.Series(y_true).astype(str)).union(set(pd.Series(y_pred).astype(str))))
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    fig = px.imshow(matrix, x=labels, y=labels, text_auto=True, color_continuous_scale="Blues", title=f"{model_name} Confusion Matrix")
    fig.update_layout(xaxis_title="Predicted", yaxis_title="Actual")
    return fig.to_json()


def _classification_report_json(report_dict, model_name):
    report_df = pd.DataFrame(report_dict).transpose().reset_index().rename(columns={"index": "class"})
    numeric_cols = [col for col in report_df.columns if col != "class"]
    report_df[numeric_cols] = report_df[numeric_cols].apply(pd.to_numeric, errors="coerce").round(4)
    metric_rows = report_df[~report_df["class"].isin(["accuracy", "macro avg", "weighted avg"])]
    fig_json = None
    if not metric_rows.empty:
        fig = px.imshow(metric_rows.set_index("class")[["precision", "recall", "f1-score"]], text_auto=".3f", color_continuous_scale="Viridis", title=f"{model_name} Classification Report")
        fig_json = fig.to_json()
    return report_df.where(pd.notna(report_df), None).to_dict(orient="records"), fig_json


def _feature_importance_json(model, feature_columns, model_name):
    if not hasattr(model, "feature_importances_"):
        return None
    importances = np.asarray(model.feature_importances_, dtype=float)
    columns = feature_columns[: len(importances)]
    df = pd.DataFrame({"Feature": columns, "Importance": importances}).sort_values("Importance", ascending=False).head(20)
    fig = px.bar(df, x="Importance", y="Feature", orientation="h", title=f"{model_name} Feature Importance")
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    return fig.to_json()


def _roc_json(model, X_test, y_test, model_name):
    if not hasattr(model, "predict_proba"):
        return None, "ROC curve is not available because this model does not support predict_proba."
    try:
        probabilities = model.predict_proba(X_test)
    except Exception as exc:
        return None, f"ROC curve could not be calculated: {exc}"

    y_numeric = pd.to_numeric(pd.Series(y_test), errors="coerce")
    if not y_numeric.notna().all():
        return None, "ROC curve is not available because numeric encoded test labels were not found."
    y_numeric = y_numeric.astype(int).to_numpy()
    classes = np.unique(y_numeric)
    if len(classes) < 2:
        return None, "ROC curve is not available because the test labels contain fewer than two classes."

    fig = go.Figure()
    if len(classes) == 2:
        positive_index = 1 if probabilities.shape[1] > 1 else 0
        fpr, tpr, _ = roc_curve(y_numeric, probabilities[:, positive_index], pos_label=classes[-1])
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"AUC={auc(fpr, tpr):.3f}"))
    else:
        y_bin = label_binarize(y_numeric, classes=classes)
        for idx, cls in enumerate(classes):
            if idx >= probabilities.shape[1]:
                continue
            fpr, tpr, _ = roc_curve(y_bin[:, idx], probabilities[:, idx])
            fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"Class {cls} AUC={auc(fpr, tpr):.3f}"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(dash="dash", color="gray")))
    fig.update_layout(title=f"{model_name} ROC Curve", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
    return fig.to_json(), None


def evaluate_models():
    models = _find_models()
    X_test, y_test, warning = _load_test_data()
    label_encoder = _load_label_encoder()
    payload = {"models": {}, "warnings": []}

    for expected in ["Random Forest", "XGBoost"]:
        if expected not in models:
            payload["warnings"].append(f"{expected} model file was not found in models/.")

    if warning:
        payload["warnings"].append(warning)
        return payload

    for model_name, path in models.items():
        try:
            model = load(path)
            expected_features = getattr(model, "feature_names_in_", None)
            if expected_features is not None:
                missing = [col for col in expected_features if col not in X_test.columns]
                if missing:
                    payload["warnings"].append(f"{model_name}: missing test feature columns: {', '.join(missing)}")
                    continue
                X_eval = X_test[list(expected_features)]
                feature_columns = list(expected_features)
            else:
                n_features = getattr(model, "n_features_in_", None)
                if n_features is not None and X_test.shape[1] != n_features:
                    if X_test.shape[1] > n_features:
                        X_eval = X_test.iloc[:, :n_features]
                    else:
                        payload["warnings"].append(f"{model_name}: model expects {n_features} features but test data has {X_test.shape[1]}.")
                        continue
                else:
                    X_eval = X_test
                feature_columns = list(X_eval.columns)

            y_pred = model.predict(X_eval)
            y_true_display = _display_labels(y_test, label_encoder)
            y_pred_display = _display_labels(y_pred, label_encoder)
            precision, recall, f1, _ = precision_recall_fscore_support(y_true_display, y_pred_display, average="weighted", zero_division=0)
            report_dict = classification_report(y_true_display, y_pred_display, zero_division=0, output_dict=True)
            report_rows, report_fig = _classification_report_json(report_dict, model_name)
            roc_fig, roc_message = _roc_json(model, X_eval, y_test, model_name)

            payload["models"][model_name] = {
                "model_file": path.name,
                "accuracy": float(accuracy_score(y_true_display, y_pred_display)),
                "precision": float(precision),
                "recall": float(recall),
                "f1_score": float(f1),
                "confusion_matrix": _confusion_matrix_json(model_name, y_true_display, y_pred_display),
                "classification_report": report_rows,
                "classification_report_chart": report_fig,
                "roc_curve": roc_fig,
                "roc_message": roc_message,
                "feature_importance": _feature_importance_json(model, feature_columns, model_name),
            }
        except Exception as exc:
            payload["warnings"].append(f"{model_name} could not be evaluated: {exc}")
    return payload
