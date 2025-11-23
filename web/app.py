"""
app.py - DDoS Detection Backend (Reduced thresholds for OLD traffic generator)
Accepts telemetry POSTs at /api/ingest from the victim service (port 8000)
Serves dashboard data at /api/stats and supports /api/reset and /api/model-info.

Usage: python app.py
"""

from flask import Flask, render_template, jsonify, request
from flask_cors import CORS
import joblib
import json
import numpy as np
from datetime import datetime
from collections import deque
import typing as t
import os
import logging

# ---- Logging ----
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("detector")

app = Flask(__name__, template_folder="templates")
CORS(app)

# ---- In-memory state ----
traffic_history: deque = deque(maxlen=200)
detection_history: deque = deque(maxlen=200)
attack_log: t.List[dict] = []
current_stats = {
    "packets_per_sec": 0.0,
    "bytes_per_sec": 0.0,
    "unique_src_ips": 0,
    "status": "Normal",
    "confidence": 0.0,
    "alerts": 0
}

# ---- Load ML models (optional) ----
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models", "saved_models")
rf_model = None
iso_model = None
scaler = None
feature_names: t.List[str] = []
metadata = {"ensemble_accuracy": 0.0}
USE_ML = False

def try_load_models(model_dir: str = MODEL_DIR):
    global rf_model, iso_model, scaler, feature_names, metadata, USE_ML
    try:
        rf_model = joblib.load(os.path.join(model_dir, "random_forest_model.pkl"))
        iso_model = joblib.load(os.path.join(model_dir, "isolation_forest_model.pkl"))
        scaler = joblib.load(os.path.join(model_dir, "scaler.pkl"))

        with open(os.path.join(model_dir, "feature_names.json"), "r") as f:
            feature_names = json.load(f)
        with open(os.path.join(model_dir, "metadata.json"), "r") as f:
            metadata = json.load(f)

        USE_ML = True
        log.info("[✓] ML models loaded.")
    except Exception as e:
        log.warning(f"[!] Could not load ML models: {e}")
        log.info("[!] Running in REDUCED SIMULATION MODE (no ML).")
        USE_ML = False

try_load_models()

# ---- Utility helpers ----
def to_native(x):
    if isinstance(x, (np.floating, np.float32, np.float64)):
        return float(x)
    if isinstance(x, (np.integer, np.int32, np.int64)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x

def safe_get(features, key, default=0.0):
    v = features.get(key, default)
    try:
        if isinstance(v, str):
            return float(v) if "." in v else int(v)
        if isinstance(v, (int, float, np.integer, np.floating)):
            return to_native(v)
    except:
        pass
    return default

def features_all_zero(features, keys):
    for k in keys:
        v = safe_get(features, k, 0)
        try:
            if float(v) != 0.0:
                return False
        except:
            return False
    return True

# ---- Detection Logic (Reduced Thresholds) ----
def detect_attack(features: dict):
    """
    Returns: (is_attack(bool), confidence(float), attack_type(str))
    This version is tuned for your OLD traffic generator.
    """

    important = ["packets_per_sec", "bytes_per_sec", "unique_src_ips", "syn_count"]
    if features_all_zero(features, important):
        return False, 0.0, "Normal"

    # --------------------------
    #  NO ML → REDUCED HEURISTICS
    # --------------------------
   
    if not USE_ML:
        pps = float(safe_get(features, "packets_per_sec", 0.0))
        syn = int(safe_get(features, "syn_count", 0))
        bytes_ps = float(safe_get(features, "bytes_per_sec", 0.0))

        # Reduced thresholds to match old generator output
        if syn > 50:
            return True, 85.0, "SYN Flood"
        if pps > 50:
            return True, 75.0, "HTTP Flood"
        if bytes_ps > 10000:
            return True, 60.0, "DDoS Attack"

        return False, 0.0, "Normal"

    # --------------------------
    # ML PATH (unchanged)
    # --------------------------
    try:
        vec = [float(safe_get(features, fn, 0.0)) for fn in feature_names]
        arr = np.array(vec).reshape(1, -1)

        if np.allclose(arr, 0.0, atol=1e-9):
            return False, 0.0, "Normal"

        arr_s = scaler.transform(arr)

        rf_pred = int(rf_model.predict(arr_s)[0])
        rf_conf = float(rf_model.predict_proba(arr_s)[0][1]) * 100.0

        iso_pred = int(iso_model.predict(arr_s)[0])
        iso_flag = 1 if iso_pred == -1 else 0

        is_attack = (rf_pred + iso_flag) >= 1

        # Attack typing heuristic
        syn = int(safe_get(features, "syn_count", 0))
        pps = float(safe_get(features, "packets_per_sec", 0.0))
        bytes_ps = float(safe_get(features, "bytes_per_sec", 0.0))

        if is_attack:
            if syn > 200:
                atype = "SYN Flood"
            elif pps > 300:
                atype = "HTTP Flood"
            elif bytes_ps > 300000:
                atype = "UDP Flood"
            else:
                atype = "DDoS Attack"
        else:
            atype = "Normal"

        return is_attack, rf_conf, atype

    except Exception as e:
        log.exception("[!] ML error → fallback heuristic")
        return False, 0.0, "Unknown"


# ---- Routes ----
@app.route("/")
def index():
    return render_template("dashboard.html", metadata=metadata)

@app.route("/api/ingest", methods=["POST"])
def ingest():
    try:
        features = request.get_json(force=True)
        if not isinstance(features, dict):
            return jsonify({"error": "invalid JSON"}), 400

        clean = {k: to_native(v) for k, v in features.items()}
        log.info("[INGEST] %s", clean)

        if features_all_zero(clean, ["packets_per_sec", "bytes_per_sec", "unique_src_ips", "syn_count"]):
            detection_history.append({
                "timestamp": datetime.now().strftime("%H:%M:%S"),
                "is_attack": False,
                "type": "Normal",
                "confidence": "0.0%",
                "packets_per_sec": 0
            })
            traffic_history.append(0.0)
            current_stats.update({
                "packets_per_sec": 0.0,
                "bytes_per_sec": 0.0,
                "unique_src_ips": 0,
                "status": "Normal",
                "confidence": 0.0
            })
            return jsonify({"received": True}), 200

        is_attack, conf, atype = detect_attack(clean)

        # Update stats
        current_stats["packets_per_sec"] = float(safe_get(clean, "packets_per_sec"))
        current_stats["bytes_per_sec"] = float(safe_get(clean, "bytes_per_sec"))
        current_stats["unique_src_ips"] = int(safe_get(clean, "unique_src_ips"))
        current_stats["status"] = atype
        current_stats["confidence"] = conf

        record = {
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "is_attack": is_attack,
            "type": atype,
            "confidence": f"{conf:.1f}%",
            "packets_per_sec": int(current_stats["packets_per_sec"])
        }

        detection_history.append(record)
        traffic_history.append(current_stats["packets_per_sec"])

        # Alert only on transition
        if len(detection_history) > 1:
            prev = detection_history[-2].get("is_attack", False)
        else:
            prev = False

        if is_attack and not prev:
            current_stats["alerts"] += 1
            attack_log.append(record)
            log.warning("[DETECT] %s attack (%.1f%%)", atype, conf)

        return jsonify({"received": True}), 200

    except Exception as e:
        log.exception("Ingest error")
        return jsonify({"error": str(e)}), 500


@app.route("/api/stats", methods=["GET"])
def stats():
    return jsonify({
        "current": current_stats,
        "traffic_history": list(traffic_history),
        "detection_history": list(detection_history)[-50:],
        "attack_log": list(attack_log)[-20:],
        "model_accuracy": metadata.get("ensemble_accuracy", 0.0) * 100.0,
        "ml_enabled": USE_ML
    })


@app.route("/api/reset", methods=["POST"])
def reset():
    traffic_history.clear()
    detection_history.clear()
    attack_log.clear()
    current_stats.update({
        "packets_per_sec": 0.0,
        "bytes_per_sec": 0.0,
        "unique_src_ips": 0,
        "status": "Normal",
        "confidence": 0.0,
        "alerts": 0
    })
    log.info("[RESET] Stats cleared")
    return jsonify({"reset": True})


@app.route("/api/model-info", methods=["GET"])
def model_info():
    return jsonify({
        "ml_enabled": USE_ML,
        "feature_names": feature_names if USE_ML else [],
        "feature_count": len(feature_names),
        "metadata": metadata
    })


# ---- Run ----
if __name__ == "__main__":
    log.info("Detector running at http://0.0.0.0:5000")
    log.info("ML Enabled: %s", USE_ML)
    app.run(host="0.0.0.0", port=5000, debug=True)
