"""
data_generator.py
-----------------
Simulates network traffic data including both normal traffic
and various types of cyber attacks for training the ML model.
"""

import numpy as np
import pandas as pd
import random

# Threat categories
THREAT_TYPES = [
    "normal",
    "dos_attack",          # Denial of Service
    "port_scan",           # Port Scanning
    "brute_force",         # Brute Force Login
    "sql_injection",       # SQL Injection
    "xss_attack",          # Cross-Site Scripting
]

PROTOCOLS = ["TCP", "UDP", "ICMP", "HTTP", "HTTPS", "FTP", "SSH"]
FLAGS = ["SYN", "ACK", "FIN", "RST", "SYN-ACK", "PSH"]


def _make_normal(n):
    """Generate normal network traffic records."""
    records = []
    for _ in range(n):
        records.append({
            "duration":          round(random.uniform(0.01, 5.0), 3),
            "protocol":          random.choice(["TCP", "UDP", "HTTP", "HTTPS"]),
            "flag":              random.choice(["ACK", "SYN-ACK", "FIN"]),
            "src_bytes":         random.randint(100, 5000),
            "dst_bytes":         random.randint(100, 8000),
            "land":              0,
            "wrong_fragment":    0,
            "urgent":            0,
            "num_failed_logins": 0,
            "logged_in":         random.choice([0, 1]),
            "num_compromised":   0,
            "num_root":          0,
            "num_shells":        0,
            "num_access_files":  random.randint(0, 3),
            "count":             random.randint(1, 50),
            "srv_count":         random.randint(1, 50),
            "error_rate":        round(random.uniform(0.0, 0.05), 3),
            "srv_error_rate":    round(random.uniform(0.0, 0.05), 3),
            "same_srv_rate":     round(random.uniform(0.7, 1.0), 3),
            "diff_srv_rate":     round(random.uniform(0.0, 0.1), 3),
            "packet_size_avg":   random.randint(64, 1500),
            "label":             "normal",
        })
    return records


def _make_dos(n):
    """Generate DoS attack traffic - high volume, short duration."""
    records = []
    for _ in range(n):
        records.append({
            "duration":          round(random.uniform(0.0, 0.1), 3),
            "protocol":          random.choice(["TCP", "ICMP", "UDP"]),
            "flag":              random.choice(["SYN", "RST"]),
            "src_bytes":        random.randint(0, 500),
            "dst_bytes":         0,
            "land":              random.choice([0, 1]),
            "wrong_fragment":    random.randint(0, 3),
            "urgent":            0,
            "num_failed_logins": 0,
            "logged_in":         0,
            "num_compromised":   0,
            "num_root":          0,
            "num_shells":        0,
            "num_access_files":  0,
            "count":             random.randint(200, 512),
            "srv_count":         random.randint(200, 512),
            "error_rate":        round(random.uniform(0.6, 1.0), 3),
            "srv_error_rate":    round(random.uniform(0.6, 1.0), 3),
            "same_srv_rate":     round(random.uniform(0.9, 1.0), 3),
            "diff_srv_rate":     round(random.uniform(0.0, 0.1), 3),
            "packet_size_avg":   random.randint(40, 100),
            "label":             "dos_attack",
        })
    return records


def _make_port_scan(n):
    """Generate port scanning traffic - many connections to different ports."""
    records = []
    for _ in range(n):
        records.append({
            "duration":          round(random.uniform(0.0, 0.5), 3),
            "protocol":          "TCP",
            "flag":              random.choice(["SYN", "RST"]),
            "src_bytes":         random.randint(0, 100),
            "dst_bytes":         0,
            "land":              0,
            "wrong_fragment":    0,
            "urgent":            0,
            "num_failed_logins": 0,
            "logged_in":         0,
            "num_compromised":   0,
            "num_root":          0,
            "num_shells":        0,
            "num_access_files":  0,
            "count":             random.randint(1, 20),
            "srv_count":         random.randint(1, 5),
            "error_rate":        round(random.uniform(0.4, 0.9), 3),
            "srv_error_rate":    round(random.uniform(0.4, 0.9), 3),
            "same_srv_rate":     round(random.uniform(0.0, 0.2), 3),
            "diff_srv_rate":     round(random.uniform(0.7, 1.0), 3),
            "packet_size_avg":   random.randint(40, 80),
            "label":             "port_scan",
        })
    return records


def _make_brute_force(n):
    """Generate brute force login attack traffic."""
    records = []
    for _ in range(n):
        records.append({
            "duration":          round(random.uniform(0.1, 2.0), 3),
            "protocol":          random.choice(["SSH", "FTP", "HTTP"]),
            "flag":              "SYN-ACK",
            "src_bytes":         random.randint(200, 1000),
            "dst_bytes":         random.randint(100, 500),
            "land":              0,
            "wrong_fragment":    0,
            "urgent":            0,
            "num_failed_logins": random.randint(5, 50),
            "logged_in":         0,
            "num_compromised":   0,
            "num_root":          0,
            "num_shells":        0,
            "num_access_files":  0,
            "count":             random.randint(50, 200),
            "srv_count":         random.randint(50, 200),
            "error_rate":        round(random.uniform(0.5, 0.95), 3),
            "srv_error_rate":    round(random.uniform(0.5, 0.95), 3),
            "same_srv_rate":     round(random.uniform(0.8, 1.0), 3),
            "diff_srv_rate":     round(random.uniform(0.0, 0.1), 3),
            "packet_size_avg":   random.randint(100, 400),
            "label":             "brute_force",
        })
    return records


def _make_sql_injection(n):
    """Generate SQL injection attack traffic."""
    records = []
    for _ in range(n):
        records.append({
            "duration":          round(random.uniform(0.5, 10.0), 3),
            "protocol":          "HTTP",
            "flag":              "ACK",
            "src_bytes":         random.randint(500, 5000),
            "dst_bytes":         random.randint(1000, 20000),
            "land":              0,
            "wrong_fragment":    0,
            "urgent":            0,
            "num_failed_logins": random.randint(0, 3),
            "logged_in":         1,
            "num_compromised":   random.randint(1, 10),
            "num_root":          random.randint(0, 5),
            "num_shells":        random.randint(0, 2),
            "num_access_files":  random.randint(1, 10),
            "count":             random.randint(1, 30),
            "srv_count":         random.randint(1, 30),
            "error_rate":        round(random.uniform(0.1, 0.4), 3),
            "srv_error_rate":    round(random.uniform(0.1, 0.4), 3),
            "same_srv_rate":     round(random.uniform(0.5, 1.0), 3),
            "diff_srv_rate":     round(random.uniform(0.0, 0.3), 3),
            "packet_size_avg":   random.randint(300, 1400),
            "label":             "sql_injection",
        })
    return records


def _make_xss(n):
    """Generate XSS attack traffic."""
    records = []
    for _ in range(n):
        records.append({
            "duration":          round(random.uniform(0.2, 5.0), 3),
            "protocol":          random.choice(["HTTP", "HTTPS"]),
            "flag":              "ACK",
            "src_bytes":         random.randint(300, 3000),
            "dst_bytes":         random.randint(500, 10000),
            "land":              0,
            "wrong_fragment":    0,
            "urgent":            0,
            "num_failed_logins": 0,
            "logged_in":         random.choice([0, 1]),
            "num_compromised":   random.randint(0, 5),
            "num_root":          0,
            "num_shells":        0,
            "num_access_files":  random.randint(0, 5),
            "count":             random.randint(5, 60),
            "srv_count":         random.randint(5, 60),
            "error_rate":        round(random.uniform(0.05, 0.3), 3),
            "srv_error_rate":    round(random.uniform(0.05, 0.3), 3),
            "same_srv_rate":     round(random.uniform(0.5, 1.0), 3),
            "diff_srv_rate":     round(random.uniform(0.0, 0.2), 3),
            "packet_size_avg":   random.randint(200, 1000),
            "label":             "xss_attack",
        })
    return records


def generate_network_traffic(n_samples=2000):
    """
    Generate a balanced simulated network traffic dataset.

    Parameters
    ----------
    n_samples : int
        Total number of records to generate.

    Returns
    -------
    pd.DataFrame
        DataFrame with network traffic features and labels.
    """
    per_class = n_samples // len(THREAT_TYPES)

    all_records = (
        _make_normal(per_class) +
        _make_dos(per_class) +
        _make_port_scan(per_class) +
        _make_brute_force(per_class) +
        _make_sql_injection(per_class) +
        _make_xss(per_class)
    )

    df = pd.DataFrame(all_records)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Save raw data
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/network_traffic.csv", index=False)

    return df


import os
