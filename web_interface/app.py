from flask import Flask, Response, render_template, jsonify, request, send_from_directory, abort

import sqlite3

from sensors.enviro import EnviroSensors

from display.enviro_display import EnviroDisplay

from sensors.database import (
    initialise_database as initialise_sensor_database,
    save_reading,
    get_latest_reading,
    get_history
)

import threading
import time
import requests
import os
import cv2
import numpy as np
from datetime import datetime
from collections import deque
from statistics import median

from history.history_logger import (
    initialise_database as initialise_history_database,
    log_sensor_data,
    get_recent_sensor_data,
    get_sensor_history_between,
    get_sensor_at_timestamp
)

from history.video_recorder import (
    initialise_video_database,
    start_video_recorder
)

TAIP_BASE_URL = "http://127.0.0.1:5001"

aruco_confirmation = {}

ARUCO_CONFIRM_COUNT = 3
ARUCO_MAX_DISTANCE_M = 5.0

TARGET_CAPTURE_INTERVAL = 1.0
TARGET_MIN_SHARPNESS = 80.0

HISTORY_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "history"
)

HISTORICAL_DATABASE = os.path.join(
    HISTORY_DIR,
    "historical.db"
)

HISTORICAL_VIDEO_DIR = os.path.join(
    HISTORY_DIR,
    "video"
)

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


def get_frame_sharpness(jpeg_bytes):
    """Return a Laplacian-variance sharpness score for JPEG bytes."""
    if not jpeg_bytes:
        return 0.0

    try:
        image_array = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        image = cv2.imdecode(image_array, cv2.IMREAD_GRAYSCALE)
        if image is None:
            return 0.0
        return float(cv2.Laplacian(image, cv2.CV_64F).var())
    except Exception as error:
        print(f"Unable to calculate frame sharpness: {error}")
        return 0.0


def remember_targets(data):
    """
    Retain last-seen ArUco, valve and gauge detections. Metadata updates
    whenever a target is visible. Saved images update at most once per
    TARGET_CAPTURE_INTERVAL, but blurry replacement frames are rejected.
    """
    if not data:
        return

    now = time.time()
    raw_markers = data.get("aruco", {}).get("markers", [])
    valve = data.get("valve", {})
    gauge = data.get("gauge", {})
    valve_visible = bool(valve.get("currently_visible", False))
    gauge_visible = bool(gauge.get("currently_visible", False))

    # Confirm ArUco detections and reject implausible pose estimates.
    confirmed_markers = []
    currently_seen_ids = set()

    for marker in raw_markers:
        marker_id = marker.get("marker_id")
        if marker_id is None:
            continue

        try:
            x = float(marker.get("x_m"))
            y = float(marker.get("y_m"))
            z = float(marker.get("z_m"))
        except (TypeError, ValueError):
            continue

        if z <= 0 or z > ARUCO_MAX_DISTANCE_M:
            print(
                f"Ignoring suspicious ArUco {marker_id}: "
                f"X={x:.3f}, Y={y:.3f}, Z={z:.3f}"
            )
            continue

        confirmation_key = str(marker_id)
        currently_seen_ids.add(confirmation_key)
        aruco_confirmation[confirmation_key] = (
            aruco_confirmation.get(confirmation_key, 0) + 1
        )

        if aruco_confirmation[confirmation_key] >= ARUCO_CONFIRM_COUNT:
            confirmed_markers.append(marker)

    for key in list(aruco_confirmation):
        if key not in currently_seen_ids:
            aruco_confirmation[key] = 0

    # Decide whether any visible target is due for a new capture.
    needs_frame = False
    with target_lock:
        for marker in confirmed_markers:
            key = f"aruco_{marker.get('marker_id')}"
            previous = last_seen_targets.get(key, {})
            if now - previous.get("last_capture", 0) >= TARGET_CAPTURE_INTERVAL:
                needs_frame = True
                break

        if valve_visible:
            previous = last_seen_targets.get("valve", {})
            if now - previous.get("last_capture", 0) >= TARGET_CAPTURE_INTERVAL:
                needs_frame = True

        if gauge_visible:
            previous = last_seen_targets.get("gauge", {})
            if now - previous.get("last_capture", 0) >= TARGET_CAPTURE_INTERVAL:
                needs_frame = True

    frame = capture_taip_frame() if needs_frame else None
    frame_sharpness = get_frame_sharpness(frame) if frame is not None else 0.0

    if frame is not None:
        print(f"Target frame sharpness: {frame_sharpness:.1f}")

    def save_capture_if_good(key, filename, previous):
        image_url = previous.get("image")
        last_capture = previous.get("last_capture", 0)
        image_sharpness = previous.get("image_sharpness", 0.0)
        capture_due = now - last_capture >= TARGET_CAPTURE_INTERVAL

        if frame is not None and capture_due:
            if frame_sharpness >= TARGET_MIN_SHARPNESS:
                filepath = os.path.join(TARGET_CAPTURE_DIR, filename)
                with open(filepath, "wb") as image_file:
                    image_file.write(frame)
                image_url = f"/static/target_captures/{filename}"
                last_capture = now
                image_sharpness = frame_sharpness
                print(
                    f"Updated {key} capture "
                    f"(sharpness {frame_sharpness:.1f})"
                )
            else:
                # Mark the attempt time so a blurry frame does not cause the
                # MJPEG stream to be reopened on every browser poll.
                last_capture = now
                print(
                    f"Skipped blurry {key} frame "
                    f"(sharpness {frame_sharpness:.1f})"
                )

        return image_url, last_capture, image_sharpness

    with target_lock:
        # ArUco markers
        for marker in confirmed_markers:
            marker_id = marker.get("marker_id")
            if marker_id is None:
                continue

            key = f"aruco_{marker_id}"
            previous = last_seen_targets.get(key, {})
            image_url, last_capture, image_sharpness = save_capture_if_good(
                key, f"aruco_{marker_id}.jpg", previous
            )

            last_seen_targets[key] = {
                "type": "aruco",
                "marker_id": marker_id,
                "x_m": marker.get("x_m"),
                "y_m": marker.get("y_m"),
                "z_m": marker.get("z_m"),
                "last_seen": now,
                "last_seen_iso": datetime.fromtimestamp(now).isoformat(
                    timespec="seconds"
                ),
                "image": image_url,
                "last_capture": last_capture,
                "image_sharpness": image_sharpness
            }

        # Valve
        if valve_visible:
            previous = last_seen_targets.get("valve", {})
            image_url, last_capture, image_sharpness = save_capture_if_good(
                "valve", "valve.jpg", previous
            )
            last_seen_targets["valve"] = {
                "type": "valve",
                "name": "Valve",
                "state": valve.get("state"),
                "confidence": valve.get("confidence"),
                "last_seen": now,
                "last_seen_iso": valve.get("last_seen_timestamp")
                or datetime.fromtimestamp(now).isoformat(timespec="seconds"),
                "image": image_url,
                "last_capture": last_capture,
                "image_sharpness": image_sharpness
            }

        # Pressure gauge
        if gauge_visible:
            previous = last_seen_targets.get("gauge", {})
            image_url, last_capture, image_sharpness = save_capture_if_good(
                "gauge", "gauge.jpg", previous
            )
            last_seen_targets["gauge"] = {
                "type": "gauge",
                "name": "Pressure Gauge",
                "pressure_bar": gauge.get("pressure_bar"),
                "confidence": gauge.get("confidence"),
                "last_seen": now,
                "last_seen_iso": gauge.get("last_seen_timestamp")
                or datetime.fromtimestamp(now).isoformat(timespec="seconds"),
                "image": image_url,
                "last_capture": last_capture,
                "image_sharpness": image_sharpness
            }


# =========================================================
# HARDWARE / SIMULATORS
# =========================================================

sensors = EnviroSensors()

display = EnviroDisplay()

# =========================================================
# DATABASE
# =========================================================

initialise_sensor_database()
initialise_history_database()


# =========================================================
# SENSOR BACKGROUND TASK
# =========================================================

def sensor_task():

    recent_readings = deque(
        maxlen=5
    )

    while True:

        try:

            reading = sensors.get_readings()


            # =============================================
            # BUILD INITIAL BASELINE
            # =============================================

            if len(recent_readings) < 5:

                recent_readings.append(
                    reading
                )

                print(
                    "Sensor baseline:",
                    len(recent_readings),
                    "/5"
                )

                time.sleep(1)

                continue


            # =============================================
            # CALCULATE RECENT MEDIANS
            # =============================================

            temp_median = median(
                r["temperature"]
                for r in recent_readings
            )

            humidity_median = median(
                r["humidity"]
                for r in recent_readings
            )

            pressure_median = median(
                r["pressure"]
                for r in recent_readings
            )

            # =============================================
            # DETECT TRANSIENT
            # =============================================

            invalid_reading = (

                abs(
                    reading["temperature"]
                    - temp_median
                ) > 3.0

                or

                abs(
                    reading["humidity"]
                    - humidity_median
                ) > 10.0

                or

                abs(
                    reading["pressure"]
                    - pressure_median
                ) > 10.0

            )


            if invalid_reading:

                print(
                    "Rejected sensor transient:",
                    reading
                )

                time.sleep(1)

                continue


            # =============================================
            # ACCEPT READING
            # =============================================

            recent_readings.append(
                reading
            )

            save_reading(
                reading
            )

            display.update_sensor_data(
                reading
            )

            log_sensor_data(
                reading
            )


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
# SENSOR API - GAS CALIBRATION
# =========================================================

@app.route("/api/sensors/calibrate", methods=["POST"])
def calibrate_gas():

    started, message = sensors.start_calibration(
        seconds=60
    )

    if not started:

        return jsonify({
            "error": message
        }), 409

    return jsonify({
        "message": message
    })


# =========================================================
# ARUCO API
# =========================================================

@app.route("/api/aruco")
def aruco_data():
    try:
        response = requests.get(
            f"{TAIP_BASE_URL}/api/taip",
            timeout=2
        )

        response.raise_for_status()

        data = response.json()

        # Update persistent target history
        remember_targets(data)

        raw_markers = (
            data
            .get("aruco", {})
            .get("markers", [])
        )

        filtered_markers = []

        for marker in raw_markers:

            marker_id = marker.get("marker_id")

            if marker_id is None:
                continue

            x = marker.get("x_m")
            y = marker.get("y_m")
            z = marker.get("z_m")

            # Must contain valid position data
            if x is None or y is None or z is None:
                continue

            try:
                x = float(x)
                y = float(y)
                z = float(z)

            except (TypeError, ValueError):
                continue

            # Reject impossible / suspicious positions
            if z <= 0 or z > ARUCO_MAX_DISTANCE_M:

                print(
                    f"Filtering live ArUco {marker_id}: "
                    f"X={x:.3f}, "
                    f"Y={y:.3f}, "
                    f"Z={z:.3f}"
                )

                continue

            # Marker must also have passed the confirmation
            # logic used by remember_targets().
            confirmation_key = str(marker_id)

            if (
                aruco_confirmation.get(
                    confirmation_key,
                    0
                )
                < ARUCO_CONFIRM_COUNT
            ):
                continue

            # Valid confirmed marker
            filtered_markers.append(marker)

        return jsonify(filtered_markers)

    except Exception as e:

        print(
            f"ArUco API error: {e}"
        )

        return jsonify([])

@app.route("/api/targets")
def target_history():
    """Return the most recent detection retained for every ArUco marker seen."""
    with target_lock:
        targets = [dict(target) for target in last_seen_targets.values()]

    for target in targets:
        target.pop("last_capture", None)
        target.pop("image_sharpness", None)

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

@app.route("/api/taip/motion")
def taip_motion():

    try:

        response = requests.get(
            f"{TAIP_BASE_URL}/api/motion",
            timeout=1.0
        )

        response.raise_for_status()

        return jsonify(
            response.json()
        )

    except requests.RequestException:

        return jsonify({
            "service": "Motion Status",
            "status": "offline - not available",
            # "camera_active": False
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
        "gas",
        "gas_reducing",
        "gas_nh3"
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
# HISTORICAL SENSOR API - TIME RANGE
# =========================================================

@app.route("/api/history/sensors")
def historical_sensors():

    start = request.args.get("start")
    end = request.args.get("end")

    if not start or not end:

        return jsonify({
            "error": "start and end timestamps are required"
        }), 400

    try:

        data = get_sensor_history_between(
            start,
            end
        )

        return jsonify(data)

    except Exception as error:

        print(
            f"Historical sensor API error: {error}"
        )

        return jsonify({
            "error": "Unable to retrieve historical sensor data"
        }), 500


# =========================================================
# HISTORICAL SENSOR API - CLOSEST READING
# =========================================================

@app.route("/api/history/sensors/at")
def historical_sensor_at():

    timestamp = request.args.get(
        "timestamp"
    )

    if not timestamp:

        return jsonify({
            "error": "timestamp is required"
        }), 400

    try:

        reading = get_sensor_at_timestamp(
            timestamp
        )

        if reading is None:

            return jsonify({
                "error": "No historical sensor data available"
            }), 404

        return jsonify(reading)

    except Exception as error:

        print(
            f"Historical sensor timestamp API error: {error}"
        )

        return jsonify({
            "error": "Unable to retrieve historical sensor data"
        }), 500

# =========================================================
# HISTORICAL VIDEO LIST
# =========================================================

@app.route("/api/history/videos")
def historical_videos():

    try:

        connection = sqlite3.connect(
            HISTORICAL_DATABASE
        )

        connection.row_factory = sqlite3.Row

        cursor = connection.cursor()

        cursor.execute(
            """
            SELECT
                id,
                filename,
                start_timestamp,
                end_timestamp,
                duration
            FROM video_history
            WHERE end_timestamp IS NOT NULL
            ORDER BY start_timestamp DESC
            """
        )

        rows = cursor.fetchall()

        connection.close()

        videos = []

        for row in rows:

            video = dict(row)

            video["url"] = (
                f"/history/video/"
                f"{video['filename']}"
            )

            videos.append(video)

        return jsonify(videos)

    except Exception as error:

        print(
            f"Historical video API error: "
            f"{error}"
        )

        return jsonify([])


# =========================================================
# SERVE HISTORICAL VIDEO
# =========================================================

@app.route(
    "/history/video/<path:filename>"
)
def historical_video_file(filename):

    return send_from_directory(
        HISTORICAL_VIDEO_DIR,
        filename
    )
@app.before_request
def block_mobile_devices():

    user_agent = request.headers.get(
        "User-Agent",
        ""
    ).lower()

    mobile_devices = [
        "iphone",
        "ipad",
        "ipod",
        "android",
        "mobile"
    ]

    if any(
        device in user_agent
        for device in mobile_devices
    ):
        abort(403)


# =========================================================
# START
# =========================================================

if __name__ == "__main__":
    initialise_sensor_database()
    initialise_history_database()
    start_video_recorder()

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True,
        use_reloader=False
    )