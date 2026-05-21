"""Feature engineering entry points for SmogNet web integrations."""


def describe_feature_engineering():
    return [
        "Calendar features: hour, day, month, weekday, weekend, and season.",
        "Pollutant ratios: PM10/PM2.5, NO/NO2, and NH3/CO.",
        "Composite pollution index weighted by particulate and gas pollutants.",
    ]
