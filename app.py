"""
app.py — AI Cyber Threat Detection Web Application
Run: python app.py  →  open http://127.0.0.1:5000
"""

from flask import Flask, render_template, request, jsonify
import numpy as np
import pickle, os, datetime, random
from modules.data_generator import generate_network_traffic
from modules.preprocessor   import preprocess_data
from modules.feature_extractor import extract_features, FEATURE_COLUMNS
from modules.model          import CyberThreatModel

app = Flask(__name__)

# ── Global state ─────────────────────────────────────────────────
model         = None
label_encoder = None
is_trained    = False
threat_log    = []   # list of detection dicts for dashboard
stats         = {"total": 0, "threats": 0, "normal": 0, "by_type": {}}

SEVERITY = {
    "normal":        ("INFO",     "success",  "Normal Traffic"),
    "dos_attack":    ("CRITICAL", "danger",   "DoS Attack"),
    "port_scan":     ("HIGH",     "warning",  "Port Scan"),
    "brute_force":   ("HIGH",     "warning",  "Brute Force"),
    "sql_injection": ("CRITICAL", "danger",   "SQL Injection"),
    "xss_attack":    ("HIGH",     "warning",  "XSS Attack"),
}

PROTO_MAP = {"FTP":0,"HTTP":1,"HTTPS":2,"ICMP":3,"SSH":4,"TCP":5,"UDP":6}
FLAG_MAP  = {"ACK":0,"FIN":1,"PSH":2,"RST":3,"SYN":4,"SYN-ACK":5}

# ── Routes ────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")

# ── API: Train model ──────────────────────────────────────────────
@app.route("/api/train", methods=["POST"])
def train():
    global model, label_encoder, is_trained
    try:
        n = int(request.json.get("n_samples", 2000))
        raw          = generate_network_traffic(n_samples=n)
        clean, le    = preprocess_data(raw)
        X, y         = extract_features(clean)
        model        = CyberThreatModel()
        model.train(X, y)
        label_encoder = le
        is_trained    = True
        return jsonify({
            "success":  True,
            "message":  f"Model trained on {n} samples",
            "accuracy": f"{model.accuracy*100:.2f}%",
            "best_model": model.best_name,
            "report":   model.report,
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

# ── API: Detect single packet (manual form) ───────────────────────
@app.route("/api/detect", methods=["POST"])
def detect():
    global threat_log, stats
    if not is_trained:
        return jsonify({"success": False, "error": "Model not trained yet. Please train first."}), 400
    try:
        data = request.json
        vec = np.array([
            float(data.get("duration",        0)),
            float(PROTO_MAP.get(data.get("protocol","TCP"), 5)),
            float(FLAG_MAP.get(data.get("flag","ACK"), 0)),
            float(data.get("src_bytes",       0)),
            float(data.get("dst_bytes",       0)),
            float(data.get("land",            0)),
            float(data.get("wrong_fragment",  0)),
            float(data.get("urgent",          0)),
            float(data.get("num_failed_logins",0)),
            float(data.get("logged_in",       0)),
            float(data.get("num_compromised", 0)),
            float(data.get("num_root",        0)),
            float(data.get("num_shells",      0)),
            float(data.get("num_access_files",0)),
            float(data.get("count",           1)),
            float(data.get("srv_count",       1)),
            float(data.get("error_rate",      0)),
            float(data.get("srv_error_rate",  0)),
            float(data.get("same_srv_rate",   1)),
            float(data.get("diff_srv_rate",   0)),
            float(data.get("packet_size_avg", 500)),
        ], dtype=np.float32)

        MAX_VALS = np.array([10,6,5,8000,20000,1,3,1,50,1,10,5,2,10,512,512,1,1,1,1,1500], dtype=np.float32)
        vec_scaled = np.clip(vec / (MAX_VALS + 1e-8), 0, 1).reshape(1, -1)

        pred_enc   = model.predict(vec_scaled)[0]
        pred_label = label_encoder.classes_[pred_enc]
        probas     = model.predict_proba(vec_scaled)
        confidence = float(np.max(probas)) if probas is not None else 1.0

        level, badge, display = SEVERITY.get(pred_label, ("UNKNOWN","secondary","Unknown"))
        is_threat = pred_label != "normal"

        entry = {
            "id":          len(threat_log) + 1,
            "timestamp":   datetime.datetime.now().strftime("%H:%M:%S"),
            "label":       pred_label,
            "display":     display,
            "level":       level,
            "badge":       badge,
            "confidence":  f"{confidence:.1%}",
            "is_threat":   is_threat,
            "src_bytes":   int(data.get("src_bytes", 0)),
            "dst_bytes":   int(data.get("dst_bytes", 0)),
            "protocol":    data.get("protocol", "TCP"),
        }
        threat_log.insert(0, entry)
        if len(threat_log) > 50:
            threat_log.pop()

        stats["total"]   += 1
        if is_threat:
            stats["threats"] += 1
            stats["by_type"][pred_label] = stats["by_type"].get(pred_label, 0) + 1
        else:
            stats["normal"] += 1

        return jsonify({"success": True, "result": entry, "stats": stats})

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

# ── API: Auto-simulate live packets ───────────────────────────────
@app.route("/api/simulate", methods=["POST"])
def simulate():
    global threat_log, stats
    if not is_trained:
        return jsonify({"success": False, "error": "Model not trained yet."}), 400
    try:
        n = int(request.json.get("n", 10))
        from modules.data_generator import (
            _make_normal, _make_dos, _make_port_scan,
            _make_brute_force, _make_sql_injection, _make_xss
        )
        GENS = {
            "normal": _make_normal, "dos_attack": _make_dos,
            "port_scan": _make_port_scan, "brute_force": _make_brute_force,
            "sql_injection": _make_sql_injection, "xss_attack": _make_xss,
        }
        DIST_TYPES = ["normal","normal","normal","normal","normal",
                      "dos_attack","port_scan","brute_force","sql_injection","xss_attack"]
        results = []
        MAX_VALS = np.array([10,6,5,8000,20000,1,3,1,50,1,10,5,2,10,512,512,1,1,1,1,1500], dtype=np.float32)

        for _ in range(n):
            t      = random.choice(DIST_TYPES)
            record = GENS[t](1)[0]
            vec = np.array([
                record.get("duration",0), PROTO_MAP.get(record.get("protocol","TCP"),5),
                FLAG_MAP.get(record.get("flag","ACK"),0),
                record.get("src_bytes",0), record.get("dst_bytes",0),
                record.get("land",0), record.get("wrong_fragment",0), record.get("urgent",0),
                record.get("num_failed_logins",0), record.get("logged_in",0),
                record.get("num_compromised",0), record.get("num_root",0),
                record.get("num_shells",0), record.get("num_access_files",0),
                record.get("count",1), record.get("srv_count",1),
                record.get("error_rate",0), record.get("srv_error_rate",0),
                record.get("same_srv_rate",1), record.get("diff_srv_rate",0),
                record.get("packet_size_avg",500),
            ], dtype=np.float32)
            vec_scaled = np.clip(vec / (MAX_VALS + 1e-8), 0, 1).reshape(1,-1)
            pred_enc   = model.predict(vec_scaled)[0]
            pred_label = label_encoder.classes_[pred_enc]
            probas     = model.predict_proba(vec_scaled)
            confidence = float(np.max(probas)) if probas is not None else 1.0
            level, badge, display = SEVERITY.get(pred_label, ("UNKNOWN","secondary","Unknown"))
            is_threat  = pred_label != "normal"

            entry = {
                "id":         len(threat_log) + 1,
                "timestamp":  datetime.datetime.now().strftime("%H:%M:%S"),
                "label":      pred_label, "display": display,
                "level":      level, "badge": badge,
                "confidence": f"{confidence:.1%}",
                "is_threat":  is_threat,
                "src_bytes":  record.get("src_bytes",0),
                "dst_bytes":  record.get("dst_bytes",0),
                "protocol":   record.get("protocol","TCP"),
            }
            threat_log.insert(0, entry)
            stats["total"] += 1
            if is_threat:
                stats["threats"] += 1
                stats["by_type"][pred_label] = stats["by_type"].get(pred_label,0)+1
            else:
                stats["normal"] += 1
            results.append(entry)

        if len(threat_log) > 50:
            threat_log = threat_log[:50]

        return jsonify({"success": True, "results": results, "stats": stats})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

# ── API: Get log and stats ─────────────────────────────────────────
@app.route("/api/log")
def get_log():
    return jsonify({"log": threat_log[:20], "stats": stats})

@app.route("/api/reset", methods=["POST"])
def reset():
    global threat_log, stats
    threat_log = []
    stats = {"total": 0, "threats": 0, "normal": 0, "by_type": {}}
    return jsonify({"success": True})

if __name__ == "__main__":
    app.run(debug=True, port=5000)
