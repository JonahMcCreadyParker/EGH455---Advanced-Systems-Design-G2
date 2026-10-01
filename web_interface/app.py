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

TAIP_BASE_URL = "http://127.0.0.1:5001"


app = Flask(__name__)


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

        return jsonify(
            taip.get(
                "aruco",
                {}
            ).get(
                "markers",
                []
            )
        )

    except requests.RequestException as error:

        print(
            f"TAIP ArUco error: {error}"
        )

        return jsonify([]), 503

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