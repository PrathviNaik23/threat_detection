"""
detector.py
-----------
Simulates real-time network packet inspection.
Generates new live traffic packets, runs them through
the trained model, and triggers alerts accordingly.
"""

import numpy as np
import time
from modules.data_generator import (
    _make_normal, _make_dos, _make_port_scan,
    _make_brute_force, _make_sql_injection, _make_xss,
)
from modules.preprocessor import preprocess_data
from modules.feature_extractor import FEATURE_COLUMNS
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


# Probabilities for each traffic type during live simulation
LIVE_TRAFFIC_DIST = {
    "normal":        0.55,
    "dos_attack":    0.12,
    "port_scan":     0.12,
    "brute_force":   0.08,
    "sql_injection": 0.07,
    "xss_attack":    0.06,
}

GENERATORS = {
    "normal":        _make_normal,
    "dos_attack":    _make_dos,
    "port_scan":     _make_port_scan,
    "brute_force":   _make_brute_force,
    "sql_injection": _make_sql_injection,
    "xss_attack":    _make_xss,
}

PROTO_MAP = {"FTP": 0, "HTTP": 1, "HTTPS": 2, "ICMP": 3, "SSH": 4, "TCP": 5, "UDP": 6}
FLAG_MAP  = {"ACK": 0, "FIN": 1, "PSH": 2, "RST": 3, "SYN": 4, "SYN-ACK": 5}


def _packet_to_features(record: dict) -> np.ndarray:
    """Convert a raw packet dict into a scaled feature vector."""
    proto = PROTO_MAP.get(record.get("protocol", "TCP"), 5)
    flag  = FLAG_MAP.get(record.get("flag", "ACK"), 0)

    vec = np.array([
        record.get("duration", 0),
        proto,
        flag,
        record.get("src_bytes", 0),
        record.get("dst_bytes", 0),
        record.get("land", 0),
        record.get("wrong_fragment", 0),
        record.get("urgent", 0),
        record.get("num_failed_logins", 0),
        record.get("logged_in", 0),
        record.get("num_compromised", 0),
        record.get("num_root", 0),
        record.get("num_shells", 0),
        record.get("num_access_files", 0),
        record.get("count", 0),
        record.get("srv_count", 0),
        record.get("error_rate", 0),
        record.get("srv_error_rate", 0),
        record.get("same_srv_rate", 0),
        record.get("diff_srv_rate", 0),
        record.get("packet_size_avg", 0),
    ], dtype=np.float32)

    # Simple min-max scale using approximate max values
    MAX_VALS = np.array([
        10.0, 6.0, 5.0, 8000.0, 20000.0, 1.0, 3.0, 1.0,
        50.0, 1.0, 10.0, 5.0, 2.0, 10.0, 512.0, 512.0,
        1.0, 1.0, 1.0, 1.0, 1500.0
    ], dtype=np.float32)

    vec = np.clip(vec / (MAX_VALS + 1e-8), 0, 1)
    return vec.reshape(1, -1)


class ThreatDetector:
    """
    Real-time threat detector that inspects incoming packets
    one by one using the trained ML model.
    """

    def __init__(self, model, alert_system, label_encoder):
        self.model         = model
        self.alert_system  = alert_system
        self.label_encoder = label_encoder

    def run(self, n_live_packets=30) -> list:
        """
        Simulate real-time packet inspection.

        Parameters
        ----------
        n_live_packets : int
            Number of packets to inspect.

        Returns
        -------
        results : list of dicts with per-packet detection results
        """
        types  = list(LIVE_TRAFFIC_DIST.keys())
        probs  = list(LIVE_TRAFFIC_DIST.values())
        results = []

        print(f"      Inspecting {n_live_packets} live packets...\n")

        for i in range(1, n_live_packets + 1):
            # Pick a traffic type based on distribution
            traffic_type = np.random.choice(types, p=probs)
            record       = GENERATORS[traffic_type](1)[0]

            # Convert to feature vector
            x_vec = _packet_to_features(record)

            # Predict
            pred_enc    = self.model.predict(x_vec)[0]
            pred_label  = self.label_encoder.classes_[pred_enc]

            # Confidence
            probas = self.model.predict_proba(x_vec)
            confidence = float(np.max(probas)) if probas is not None else 1.0

            # Trigger alert
            self.alert_system.trigger(pred_label, confidence, i)

            results.append({
                "packet_id":    i,
                "true_label":   traffic_type,
                "pred_label":   pred_label,
                "confidence":   confidence,
                "is_threat":    pred_label != "normal",
                "correct":      traffic_type == pred_label,
            })

            time.sleep(0.05)  # simulate real-time delay

        self.alert_system.summary()
        return results
