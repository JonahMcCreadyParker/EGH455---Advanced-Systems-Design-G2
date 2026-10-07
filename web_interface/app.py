from flask import Flask, Response, render_template, jsonify

from sensors.enviro import EnviroSensors

from display.enviro_display import EnviroDisplay

from sensors.database import (
    initialise_database,
    save_reading,
    get_latest_reading,
    get_history
)

import threading
import time
import requests
import os
from datetime import datetime

TAIP_BASE_URL = "http://127.0.0.1:5001"


app = Flask(__name__)

# Last-seen ArUco target cache. Each marker remains here after it leaves
# the camera view so the web UI can show its most recent detection.
target_lock = threading.Lock()
last_seen_targets = {}
TARGET_CAPTURE_DIR = os.path.join(app.static_folder, "target_captures")
os.makedirs(TARGET_CAPTURE_DIR, exist_ok=True)


def capture_taip_frame():
    """Read one JPEG frame from the TAIP MJPEG stream."""
    try:
        response = requests.get(
            f"{TAIP_BASE_URL}/video_feed",
            stream=True,
            timeout=2.0
        )
        response.raise_for_status()

        data = bytearray()
        for chunk in response.iter_content(chunk_size=4096):
            if not chunk:
                continue
            data.extend(chunk)
            start = data.find(b"\xff\xd8")
            end = data.find(b"\xff\xd9", start + 2 if start >= 0 else 0)
            if start >= 0 and end >= 0:
                return bytes(data[start:end + 2])
            if len(data) > 4_000_000:
                break
    except requests.RequestException as error:
        print(f"TAIP target capture error: {error}")

    return None


def remember_targets(markers):
    """Update the persistent last-seen record for all currently visible markers."""
    if not markers:
        return

    now = time.time()

    # One frame can be reused for every marker visible in this detection cycle.
    # Limit image writes to once per second to avoid repeatedly opening the MJPEG stream.
    with target_lock:
        needs_frame = any(
            now - last_seen_targets.get(str(marker.get("marker_id")), {}).get("last_capture", 0) >= 1.0
            for marker in markers
        )

    frame = capture_taip_frame() if needs_frame else None

    with target_lock:
        for marker in markers:
            marker_id = marker.get("marker_id")
            if marker_id is None:
                continue

            key = str(marker_id)
            previous = last_seen_targets.get(key, {})
            image_url = previous.get("image")
            last_capture = previous.get("last_capture", 0)

            if frame is not None and now - last_capture >= 1.0:
                filename = f"aruco_{key}.jpg"
                filepath = os.path.join(TARGET_CAPTURE_DIR, filename)
                with open(filepath, "wb") as image_file:
                    image_file.write(frame)
                image_url = f"/static/target_captures/{filename}"
                last_capture = now

            last_seen_targets[key] = {
                "marker_id": marker_id,
                "x_m": marker.get("x_m"),
                "y_m": marker.get("y_m"),
                "z_m": marker.get("z_m"),
                "last_seen": now,
                "last_seen_iso": datetime.fromtimestamp(now).isoformat(timespec="seconds"),
                "image": image_url,
                "last_capture": last_capture
            }


# =========================================================
# HARDWARE / SIMULATORS
# =========================================================

sensors = EnviroSensors()

display = EnviroDisplay()

# =========================================================
# DATABASE
# =========================================================

initialise_database()


# =========================================================
# SENSOR BACKGROUND TASK
# =========================================================

def sensor_task():

    while True:

        try:

            reading = sensors.get_readings()

            save_reading(reading)

            display.update_sensor_data(reading)

        except Exception as error:

            print(
                f"Sensor error: {error}"
            )

        time.sleep(1)


sensor_thread = threading.Thread(
    target=sensor_task,
    daemon=True
)

sensor_thread.start()


# =========================================================
# WEB PAGE
# =========================================================

@app.route("/")
def index():

    return render_template(
        "index.html"
    )


# =========================================================
# SENSOR API - LATEST
# =========================================================

@app.route("/api/sensors")
def sensor_data():

    reading = get_latest_reading()

    if reading is None:

        return jsonify({
            "error": "No sensor data available"
        }), 503

    return jsonify(reading)


# =========================================================
# SENSOR API - HISTORY
# =========================================================

@app.route("/api/sensors/history")
def sensor_history():

    history = get_history(
        limit=60
    )

    return jsonify(history)


# =========================================================
# ARUCO API 
# =========================================================


@app.route("/api/aruco")
def aruco_data():

    try:

        response = requests.get(
            f"{TAIP_BASE_URL}/api/taip",
            timeout=1.0
        )

        response.raise_for_status()

        taip = response.json()

        markers = taip.get(
            "aruco",
            {}
        ).get(
            "markers",
            []
        )

        remember_targets(markers)

        return jsonify(markers)

    except requests.RequestException as error:

        print(
            f"TAIP ArUco error: {error}"
        )

        return jsonify([]), 503


@app.route("/api/targets")
def target_history():
    """Return the most recent detection retained for every ArUco marker seen."""
    with target_lock:
        targets = [dict(target) for target in last_seen_targets.values()]

    for target in targets:
        target.pop("last_capture", None)

    targets.sort(
        key=lambda target: target.get("last_seen", 0),
        reverse=True
    )

    return jsonify(targets)

@app.route("/api/taip")
def taip_data():

    try:

        response = requests.get(
            f"{TAIP_BASE_URL}/api/taip",
            timeout=1.0
        )

        response.raise_for_status()

        return jsonify(
            response.json()
        )

    except requests.RequestException as error:

        print(
            f"TAIP API error: {error}"
        )

        return jsonify({
            "error": "TAIP unavailable"
        }), 503

@app.route("/api/taip/health")
def taip_health():

    try:

        response = requests.get(
            f"{TAIP_BASE_URL}/api/health",
            timeout=1.0
        )

        response.raise_for_status()

        return jsonify(
            response.json()
        )

    except requests.RequestException:

        return jsonify({
            "service": "TAIP",
            "status": "offline",
            "camera_active": False
        }), 503

# =========================================================
# CAMERA
# =========================================================

@app.route("/video_feed")
def video_feed():

    try:

        response = requests.get(
            f"{TAIP_BASE_URL}/video_feed",
            stream=True,
            timeout=5
        )

        response.raise_for_status()

        return Response(
            response.iter_content(
                chunk_size=4096
            ),
            content_type=(
                response.headers.get(
                    "Content-Type",
                    "multipart/x-mixed-replace; boundary=frame"
                )
            )
        )

    except requests.RequestException as error:

        print(
            f"TAIP video error: {error}"
        )

        return (
            "TAIP video unavailable",
            503
        )


# =========================================================
# DISPLAY
# =========================================================

@app.route(
    "/api/display/<view>",
    methods=["POST"]
)
def set_display(view):

    valid_views = [
        "position",
        "temperature",
        "pressure",
        "humidity",
        "light",
        "logs",
        "gas"
    ]

    if view not in valid_views:

        return jsonify({
            "error": "Invalid display view"
        }), 400

    display.set_view(
        view
    )

    return jsonify({
        "view": view
    })


# =========================================================
# START
# =========================================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True,
        use_reloader=False
    )