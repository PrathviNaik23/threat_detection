"""
feature_extractor.py
--------------------
Extracts the feature matrix X and target vector y
from the preprocessed DataFrame.
"""

import numpy as np
import pandas as pd


# These are the columns used as input features for the ML model
FEATURE_COLUMNS = [
    "duration",
    "protocol",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "num_root",
    "num_shells",
    "num_access_files",
    "count",
    "srv_count",
    "error_rate",
    "srv_error_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "packet_size_avg",
]


def extract_features(df: pd.DataFrame):
    """
    Extract feature matrix X and label vector y.

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed traffic DataFrame (from preprocessor.py).

    Returns
    -------
    X : np.ndarray  shape (n_samples, n_features)
    y : np.ndarray  shape (n_samples,)  — encoded integer labels
    """
    X = df[FEATURE_COLUMNS].values.astype(np.float32)
    y = df["label_enc"].values.astype(int)

    print(f"      Features used ({len(FEATURE_COLUMNS)}): {', '.join(FEATURE_COLUMNS)}")

    return X, y
