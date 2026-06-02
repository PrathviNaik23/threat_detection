"""
reporter.py
-----------
Generates a full text-based detection report after the
system has finished processing the live packet stream.
"""

import os
import datetime
import numpy as np


def generate_report(model, results: list) -> str:
    """
    Generate a detailed detection report and save it.

    Parameters
    ----------
    model   : CyberThreatModel  — trained model with metrics
    results : list of dicts     — per-packet detection results

    Returns
    -------
    str : path to saved report file
    """
    timestamp   = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    report_name = f"reports/threat_report_{timestamp}.txt"
    os.makedirs("reports", exist_ok=True)

    total      = len(results)
    threats    = [r for r in results if r["is_threat"]]
    normals    = [r for r in results if not r["is_threat"]]
    correct    = [r for r in results if r["correct"]]
    live_acc   = len(correct) / total * 100 if total > 0 else 0

    # Count by threat type
    from collections import Counter
    threat_counts = Counter(r["pred_label"] for r in threats)

    lines = [
        "=" * 65,
        "       AI BASED CYBER THREAT DETECTION SYSTEM",
        "       Detection Report",
        "=" * 65,
        f"  Generated   : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"  Best Model  : {model.best_name}",
        f"  Train/Test Accuracy : {model.accuracy * 100:.2f}%",
        "",
        "-" * 65,
        "  LIVE TRAFFIC INSPECTION SUMMARY",
        "-" * 65,
        f"  Total Packets Inspected : {total}",
        f"  Normal Traffic          : {len(normals)}  ({len(normals)/total*100:.1f}%)",
        f"  Threats Detected        : {len(threats)}  ({len(threats)/total*100:.1f}%)",
        f"  Live Detection Accuracy : {live_acc:.1f}%",
        "",
        "-" * 65,
        "  THREAT BREAKDOWN",
        "-" * 65,
    ]

    if threat_counts:
        for threat_type, count in sorted(threat_counts.items(), key=lambda x: -x[1]):
            lines.append(f"  {threat_type:<25} : {count} packet(s)")
    else:
        lines.append("  No threats detected in this session.")

    lines += [
        "",
        "-" * 65,
        "  PACKET-BY-PACKET DETECTION LOG",
        "-" * 65,
        f"  {'#':<5} {'True Label':<18} {'Predicted':<18} {'Confidence':<12} {'Result'}",
        f"  {'-'*5} {'-'*18} {'-'*18} {'-'*12} {'-'*10}",
    ]

    for r in results:
        result_str = "✔ Correct" if r["correct"] else "✘ Wrong"
        lines.append(
            f"  {r['packet_id']:<5} "
            f"{r['true_label']:<18} "
            f"{r['pred_label']:<18} "
            f"{r['confidence']:<12.1%} "
            f"{result_str}"
        )

    lines += [
        "",
        "-" * 65,
        "  MODEL PERFORMANCE (on held-out test set)",
        "-" * 65,
        model.report,
        "",
        "  CONFUSION MATRIX:",
        str(model.conf_matrix),
        "",
        "=" * 65,
        "  END OF REPORT",
        "=" * 65,
    ]

    report_text = "\n".join(lines)

    with open(report_name, "w", encoding="utf-8") as f:
        f.write(report_text)

    # Also print summary to console
    print("\n  ── Detection Summary ──────────────────────────────────")
    print(f"  Packets : {total} | Threats found : {len(threats)} | Accuracy : {live_acc:.1f}%")
    print("  ──────────────────────────────────────────────────────")

    return report_name
