"""The OLT's ML traffic classifier: the Random Forest from the paper's case study."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

FEATURES = ["packet_size_bytes", "packets_per_sec", "traffic_rate_mbps"]
TARGET = "traffic_type"
DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "pon_synthetic_dataset_50000_overlap.csv"


@lru_cache(maxsize=1)
def load_and_train(data_path: str = str(DATA_PATH)):
    """Train the Random Forest exactly as in the notebook (70/30 stratified split, seed 42).

    Returns (model, test_df). Simulated flows are drawn only from test_df, so the
    classifier never sees a flow it was trained on.
    """
    data = pd.read_csv(data_path)
    train_df, test_df = train_test_split(
        data, test_size=0.30, stratify=data[TARGET], random_state=42)
    model = RandomForestClassifier(
        n_estimators=120, max_depth=6, min_samples_split=20, min_samples_leaf=10,
        max_features="sqrt", random_state=42, n_jobs=-1)
    model.fit(train_df[FEATURES], train_df[TARGET])
    return model, test_df.reset_index(drop=True)
