"""
preprocessor.py
---------------
Cleans and encodes the raw network traffic DataFrame
so it is ready for feature extraction and ML training.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
import os


def preprocess_data(df: pd.DataFrame):
    """
    Preprocess raw network traffic data.

    Steps:
    1. Encode categorical columns (protocol, flag) → integers
    2. Separate label column and encode it
    3. Scale numeric features to [0, 1]
    4. Save cleaned data to CSV

    Parameters
    ----------
    df : pd.DataFrame
        Raw traffic data from data_generator.

    Returns
    -------
    clean_df : pd.DataFrame
        Fully numeric and scaled DataFrame (label column kept).
    label_encoder : LabelEncoder
        Fitted encoder for decoding predicted labels later.
    """
    df = df.copy()

    # ── 1. Encode categorical columns ────────────────────────────
    protocol_encoder = LabelEncoder()
    flag_encoder     = LabelEncoder()

    df["protocol"] = protocol_encoder.fit_transform(df["protocol"])
    df["flag"]     = flag_encoder.fit_transform(df["flag"])

    # ── 2. Encode labels ──────────────────────────────────────────
    label_encoder = LabelEncoder()
    df["label_enc"] = label_encoder.fit_transform(df["label"])

    # Print class mapping
    print("      Label mapping:")
    for idx, cls in enumerate(label_encoder.classes_):
        print(f"        {idx} → {cls}")

    # ── 3. Scale numeric features ─────────────────────────────────
    feature_cols = [c for c in df.columns if c not in ("label", "label_enc")]
    scaler = MinMaxScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols])

    # ── 4. Save ───────────────────────────────────────────────────
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/processed_traffic.csv", index=False)

    return df, label_encoder
