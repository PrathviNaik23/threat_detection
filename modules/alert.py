"""
alert.py
--------
Alert system that logs and displays threat notifications
when a cyber attack is detected in network traffic.
"""

import os
import datetime

SEVERITY = {
    "normal":        ("INFO",     "✅", "No threat detected"),
    "dos_attack":    ("CRITICAL", "🔴", "Denial of Service Attack Detected!"),
    "port_scan":     ("HIGH",     "🟠", "Port Scanning Activity Detected!"),
    "brute_force":   ("HIGH",     "🟠", "Brute Force Login Attack Detected!"),
    "sql_injection": ("CRITICAL", "🔴", "SQL Injection Attack Detected!"),
    "xss_attack":    ("HIGH",     "🟠", "Cross-Site Scripting (XSS) Attack Detected!"),
}


class AlertSystem:
    """
    Manages threat alerts.

    - Displays color-coded console alerts
    - Logs all alerts to logs/alerts.log
    """

    def __init__(self, log_path="logs/alerts.log"):
        self.log_path    = log_path
        self.alert_count = 0
        os.makedirs("logs", exist_ok=True)
        # Clear log at start of each run
        open(self.log_path, "w").close()

    def trigger(self, threat_label: str, confidence: float, packet_id: int):
        """
        Trigger an alert for a detected threat.

        Parameters
        ----------
        threat_label : str   — predicted class name
        confidence   : float — model confidence (0-1)
        packet_id    : int   — packet sequence number
        """
        level, icon, message = SEVERITY.get(
            threat_label,
            ("UNKNOWN", "❓", "Unknown threat type")
        )

        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Console output
        if threat_label == "normal":
            print(f"      [{timestamp}] Packet #{packet_id:03d} | {icon} NORMAL traffic (confidence: {confidence:.1%})")
        else:
            self.alert_count += 1
            print(f"      [{timestamp}] Packet #{packet_id:03d} | {icon} [{level}] {message}")
            print(f"                          Threat: {threat_label.upper()} | Confidence: {confidence:.1%}")

        # Log to file
        log_entry = (
            f"[{timestamp}] Packet #{packet_id:03d} | "
            f"Level: {level} | Threat: {threat_label} | "
            f"Confidence: {confidence:.1%} | {message}\n"
        )
        with open(self.log_path, "a") as f:
            f.write(log_entry)

    def summary(self):
        """Print a summary of all alerts raised."""
        print(f"\n      Total alerts raised: {self.alert_count}")
        print(f"      Full alert log: {self.log_path}")
