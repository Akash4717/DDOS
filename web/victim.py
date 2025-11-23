"""
victim.py — REAL WEBCAM VERSION
--------------------------------
This version uses your laptop webcam through OpenCV (cv2.VideoCapture)
and applies disruption (freeze, delay, frame drop) during HTTP attack load.

IMPORTANT:
- Webcam access requires OS permission.
- This is SAFE because you are running locally.
"""

from flask import Flask, Response, request, send_from_directory
from collections import defaultdict, deque
import threading
import time
import requests
import math
import os
import logging
import random
import cv2

# ---------- CONFIG ----------
DETECTOR_URL = "http://localhost:5000"
AGG_INTERVAL = 2.0
MAX_HISTORY = 200

LISTEN_HOST = "0.0.0.0"
LISTEN_PORT = 8000
# ----------------------------

app = Flask(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# Thread-safe counters
lock = threading.Lock()
packet_timestamps = deque(maxlen=MAX_HISTORY)
packet_sizes = deque(maxlen=MAX_HISTORY)
src_ip_counts = defaultdict(int)

# Camera disruption globals
camera_loss_rate = 0.0      # probability to drop frame
camera_freeze = False       # freeze last frame
camera_delay = 0.0          # delay per frame
last_frame = None           # hold last successful frame

# REAL WEBCAM CAPTURE
cap = cv2.VideoCapture(0)       # webcam index 0
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 400)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 300)


# --------------------------------------------------------
#  CAMERA STREAM (REAL WEBCAM)
# --------------------------------------------------------
def camera_stream():
    global last_frame

    if not cap.isOpened():
        raise Exception("❌ Webcam could not be opened")

    while True:

        # Simulated frame drop
        if random.random() < camera_loss_rate:
            time.sleep(0.04)
            continue

        # Freeze logic
        if camera_freeze:
            frame = last_frame
        else:
            ret, frame = cap.read()
            if not ret:
                continue
            last_frame = frame

        # Add disruption delay
        if camera_delay > 0:
            time.sleep(camera_delay)

        # Encode to JPEG
        ret, jpg = cv2.imencode('.jpg', frame)
        if not ret:
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" +
            jpg.tobytes() +
            b"\r\n"
        )


@app.route("/camera/stream")
def camera_feed():
    return Response(
        camera_stream(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


# --------------------------------------------------------
#  AGGREGATION THREAD
# --------------------------------------------------------
def _current_stats_and_reset():
    global packet_timestamps, packet_sizes, src_ip_counts

    with lock:
        packets = len(packet_sizes)
        byte_sum = sum(packet_sizes)
        src_copy = dict(src_ip_counts)

        packet_timestamps.clear()
        packet_sizes.clear()
        src_ip_counts.clear()

    return packets, byte_sum, src_copy


def entropy(counts):
    total = sum(counts.values())
    if total == 0: return 0
    ent = 0
    for v in counts.values():
        p = v / total
        ent -= p * math.log(p, 2)
    return ent


def aggregator_loop():
    global camera_loss_rate, camera_delay, camera_freeze

    while True:
        time.sleep(AGG_INTERVAL)

        packets, byte_sum, src = _current_stats_and_reset()
        pps = packets / AGG_INTERVAL

        # Disruption logic (same thresholds)
        if pps < 5:
            camera_loss_rate = 0.0
            camera_delay = 0.0
            camera_freeze = False

        elif pps < 20:
            camera_loss_rate = 0.05
            camera_delay = 0.05
            camera_freeze = True

        elif pps < 40:
            camera_loss_rate = 0.15
            camera_delay = 0.10
            camera_freeze = True

        else:  # Heavy attack
            camera_loss_rate = 0.25
            camera_delay = 0.25
            camera_freeze = True

        logging.info(
            f"[CAMERA] PPS={pps:.1f}  loss={camera_loss_rate}  delay={camera_delay}  freeze={camera_freeze}"
        )

        # Send to detector (unchanged)
        data = {
            "packets_per_sec": pps,
            "bytes_per_sec": byte_sum / AGG_INTERVAL,
            "unique_src_ips": len(src),
            "unique_dst_ports": 1,
            "avg_packet_size": (byte_sum / packets) if packets else 0,
            "packet_size_variance": 0,
            "flow_duration": AGG_INTERVAL,
            "syn_count": 0,
            "rst_count": 0,
            "ack_count": 0,
            "connection_rate": pps,
            "src_ip_entropy": entropy(src)
        }

        try:
            requests.post(f"{DETECTOR_URL}/api/ingest", json=data, timeout=2)
        except:
            pass


threading.Thread(target=aggregator_loop, daemon=True).start()


# --------------------------------------------------------
#  NORMAL ROUTES
# --------------------------------------------------------
@app.route("/")
def index():
    return send_from_directory(".", "victim.html")


@app.route("/<path:p>", methods=["GET", "POST", "HEAD", "OPTIONS"])
@app.route("/", methods=["GET", "POST", "HEAD", "OPTIONS"])
def catch_all(p=None):
    remote = request.remote_addr or "unknown"
    size = int(request.headers.get("Content-Length", 0))

    with lock:
        packet_timestamps.append(time.time())
        packet_sizes.append(size)
        src_ip_counts[remote] += 1

    return ("OK", 200)


# --------------------------------------------------------
#  SERVER START
# --------------------------------------------------------
if __name__ == "__main__":
    logging.info(f"Victim running at http://{LISTEN_HOST}:{LISTEN_PORT}")
    logging.info("Camera stream available at /camera/stream")
    app.run(host=LISTEN_HOST, port=LISTEN_PORT, debug=False, threaded=True)
