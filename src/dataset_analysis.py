"""Dataset analysis helpers that return JSON-safe tables and Plotly specs."""

from pathlib import Path

import pandas as pd
import plotly.express as px


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "pakistan_air_quality.csv"
OUTPUTS = ROOT / "outputs"
POLLUTANTS = ["PM2.5", "PM10", "NO", "NO2", "SO2", "NH3", "CO", "O3"]


def load_dataset():
    if not DATA_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(DATA_PATH, parse_dates=["datetime"], low_memory=False)


def _load_output(name, parse_dates=True):
    path = OUTPUTS / name
    if not path.exists():
        return pd.DataFrame()
    dates = ["datetime"] if parse_dates else None
    return pd.read_csv(path, parse_dates=dates, low_memory=False)


def _to_records(df, limit=None):
    if df is None or df.empty:
        return []
    frame = df.head(limit) if limit else df
    return frame.where(pd.notna(frame), None).to_dict(orient="records")


def _figure_json(fig):
    return fig.to_json()


def _season_name(month):
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Spring"
    if month in (6, 7, 8):
        return "Summer"
    if month in (9, 10, 11):
        return "Autumn"
    return "Unknown"


def get_dataset_overview(df):
    if df.empty:
        return {
            "shape": [0, 0],
            "columns": [],
            "missing_values": [],
            "duplicate_rows": 0,
            "city_count": 0,
            "date_range": "Not available",
            "pollutant_summary": [],
        }

    dates = pd.to_datetime(df["datetime"], errors="coerce").dropna() if "datetime" in df.columns else pd.Series(dtype="datetime64[ns]")
    date_range = "Not available" if dates.empty else f"{dates.min():%Y-%m-%d %H:%M:%S} to {dates.max():%Y-%m-%d %H:%M:%S}"
    pollutant_cols = [col for col in POLLUTANTS if col in df.columns]
    missing = df.isna().sum().reset_index()
    missing.columns = ["column", "missing_values"]
    summary = df[pollutant_cols].describe().T.reset_index().rename(columns={"index": "pollutant"}) if pollutant_cols else pd.DataFrame()

    return {
        "shape": [int(df.shape[0]), int(df.shape[1])],
        "columns": list(df.columns),
        "missing_values": _to_records(missing),
        "duplicate_rows": int(df.duplicated().sum()),
        "city_count": int(df["city"].nunique()) if "city" in df.columns else 0,
        "date_range": date_range,
        "pollutant_summary": _to_records(summary),
    }


def build_dataset_charts(df):
    if df.empty:
        return {}

    charts = {}
    pollutant_cols = [col for col in POLLUTANTS if col in df.columns]

    melted = df[pollutant_cols].melt(var_name="Pollutant", value_name="Value").dropna()
    charts["pollutant_distributions"] = _figure_json(
        px.histogram(melted, x="Value", color="Pollutant", facet_col="Pollutant", facet_col_wrap=4, nbins=45, title="Pollutant Distributions")
    )

    data = df.copy()
    data["datetime"] = pd.to_datetime(data["datetime"], errors="coerce")
    data = data.dropna(subset=["datetime"]).sort_values("datetime")
    trend = data.set_index("datetime")[pollutant_cols].resample("D").mean().reset_index()
    trend_melted = trend.melt(id_vars="datetime", var_name="Pollutant", value_name="Average Value").dropna()
    charts["pollutant_trend"] = _figure_json(px.line(trend_melted, x="datetime", y="Average Value", color="Pollutant", title="Pollutant Trend Over Time"))

    city_avg = df.groupby("city")[pollutant_cols].mean(numeric_only=True).reset_index()
    city_avg["Average Pollution"] = city_avg[pollutant_cols].mean(axis=1)
    charts["city_average_pollution"] = _figure_json(
        px.bar(city_avg.sort_values("Average Pollution", ascending=False), x="city", y="Average Pollution", color="Average Pollution", title="City-wise Average Pollution")
    )

    corr = df[pollutant_cols].corr(numeric_only=True)
    charts["correlation_heatmap"] = _figure_json(px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Pollutant Correlation Heatmap"))

    charts["pm_scatter"] = _figure_json(px.scatter(df, x="PM2.5", y="PM10", color="city", opacity=0.55, title="PM2.5 vs PM10"))

    data["month"] = data["datetime"].dt.month
    monthly = data.groupby("month")[pollutant_cols].mean(numeric_only=True).reset_index()
    monthly_melted = monthly.melt(id_vars="month", var_name="Pollutant", value_name="Average Value").dropna()
    charts["monthly_pattern"] = _figure_json(px.line(monthly_melted, x="month", y="Average Value", color="Pollutant", markers=True, title="Monthly Pollution Pattern"))

    data["season"] = data["month"].map(_season_name)
    seasonal = data.groupby("season")[pollutant_cols].mean(numeric_only=True).reindex(["Winter", "Spring", "Summer", "Autumn"]).reset_index()
    seasonal_melted = seasonal.melt(id_vars="season", var_name="Pollutant", value_name="Average Value").dropna()
    charts["seasonal_pattern"] = _figure_json(px.bar(seasonal_melted, x="season", y="Average Value", color="Pollutant", barmode="group", title="Seasonal Pollution Pattern"))

    spikes = _load_output("spikes_detected.csv")
    if not spikes.empty and "datetime" in spikes.columns and "is_spike" in spikes.columns:
        spikes["is_spike"] = spikes["is_spike"].astype(str).str.lower().isin(["true", "1", "yes"])
        timeline = spikes.groupby(pd.Grouper(key="datetime", freq="D"))["is_spike"].sum().reset_index()
        timeline.rename(columns={"is_spike": "Spike Count"}, inplace=True)
        charts["anomaly_timeline"] = _figure_json(px.line(timeline, x="datetime", y="Spike Count", markers=True, title="Anomaly Timeline"))

    classified = _load_output("spikes_classified.csv")
    if not classified.empty and "source_class" in classified.columns:
        if "is_spike" in classified.columns:
            classified = classified[classified["is_spike"].astype(str).str.lower().isin(["true", "1", "yes"])]
        counts = classified["source_class"].fillna("Unknown").value_counts().reset_index()
        counts.columns = ["Source Class", "Count"]
        charts["source_counts"] = _figure_json(px.bar(counts, x="Source Class", y="Count", color="Source Class", title="Source Classification Count"))

    return charts


def get_dataset_payload():
    df = load_dataset()
    return {"summary": get_dataset_overview(df), "charts": build_dataset_charts(df)}
