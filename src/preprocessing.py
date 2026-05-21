"""Preprocessing module placeholder for the web app.

The production preprocessing pipeline remains in the original SmogNet project.
This web module keeps the layer explicit so Flask routes can stay modular.
"""

from .dataset_analysis import load_dataset


def load_raw_air_quality_dataset():
    return load_dataset()
