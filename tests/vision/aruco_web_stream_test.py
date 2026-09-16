import cv2
import numpy as np
import time
import threading

from flask import Flask, Response, jsonify

from src.camera.oak_camera import OakCamera
from src.aruco.aruco_detector import ArucoDetector
from src.aruco.pose_estimator import ArucoPoseEstimator
from src.aruco.aruco_result import ArucoResult
from src.logging_utils.aruco_logger import ArucoLogger


# --------------------------------------------------
# Configuration
# --------------------------------------------------

ARUCO_DICTIONARY = "DICT_4X4_50"

# Project marker size:
# 200 mm x 200 mm = 0.200 m
MARKER_SIZE_M = 0.200

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 15

JPEG_QUALITY = 80

# Log each marker at most once per second.
LOG_INTERVAL_SECONDS = 1.0

LOG_FILE_PATH = "logs/aruco_detections.csv"

# A marker is considered currently visible if it has
# been detected within this amount of time.
VISIBILITY_TIMEOUT_SECONDS = 0.5


# --------------------------------------------------
# Flask application
# --------------------------------------------------

app = Flask(__name__)


# --------------------------------------------------
# OAK-D Lite camera
# --------------------------------------------------

camera = OakCamera(
    width=CAMERA_WIDTH,
    height=CAMERA_HEIGHT,
    fps=CAMERA_FPS
)


# --------------------------------------------------
# Camera calibration
# --------------------------------------------------

camera_matrix, distortion_coefficients = (
    camera.get_rgb_calibration()
)

camera_matrix = np.array(
    camera_matrix,
    dtype=np.float64
)

distortion_coefficients = np.array(
    distortion_coefficients,
    dtype=np.float64
)


# --------------------------------------------------
# ArUco detector
# --------------------------------------------------

aruco_detector = ArucoDetector(
    dictionary_name=ARUCO_DICTIONARY
)


# --------------------------------------------------
# ArUco pose estimator
# --------------------------------------------------

pose_estimator = ArucoPoseEstimator(
    camera_matrix=camera_matrix,
    distortion_coefficients=distortion_coefficients,
    marker_size_m=MARKER_SIZE_M
)


# --------------------------------------------------
# ArUco logger
# --------------------------------------------------

aruco_logger = ArucoLogger(
    file_path=LOG_FILE_PATH
)


# --------------------------------------------------
# Shared application state
# --------------------------------------------------

# Stores independently tracked information for
# every marker ID that has been detected.
#
# Example:
#
# tracked_markers = {
#     0: {
#         "result": ArucoResult(...),
#         "last_seen": 12345.67
#     },
#
#     1: {
#         "result": ArucoResult(...),
#         "last_seen": 12345.71
#     }
# }
#
tracked_markers = {}

# Protects tracked_markers because Flask may process
# multiple requests concurrently.
tracked_markers_lock = threading.Lock()

# Tracks the last CSV logging time separately
# for each marker ID.
last_log_times = {}


# --------------------------------------------------
# MJPEG frame generator
# --------------------------------------------------

def generate_frames():
    """
    Continuously:
        1. Acquire RGB frame
        2. Detect all visible ArUco markers
        3. Estimate pose for each marker
        4. Update each marker's independent state
        5. Log each marker periodically
        6. Draw marker overlays
        7. Stream annotated image
    """

    while True:

        # ------------------------------------------
        # Acquire RGB frame
        # ------------------------------------------

        frame = camera.get_frame()


        # ------------------------------------------
        # Detect ArUco markers
        # ------------------------------------------

        corners, ids, rejected = (
            aruco_detector.detect(frame)
        )


        # ------------------------------------------
        # Draw detected marker boundaries
        # ------------------------------------------

        annotated_frame = aruco_detector.annotate(
            frame,
            corners,
            ids
        )


        # ------------------------------------------
        # Pose estimation
        # ------------------------------------------

        if ids is not None and len(corners) > 0:

            poses = pose_estimator.estimate_pose(
                corners
            )

            current_monotonic_time = time.monotonic()

            for i, marker_id in enumerate(
                ids.flatten()
            ):

                marker_id = int(marker_id)

                pose = poses[i]

                if pose is None:
                    continue

                rvec = pose["rvec"]
                tvec = pose["tvec"]


                # ----------------------------------
                # Extract translation
                # ----------------------------------

                x = float(tvec[0][0])
                y = float(tvec[1][0])
                z = float(tvec[2][0])


                # ----------------------------------
                # Create structured result
                # ----------------------------------

                result = ArucoResult.create(
                    marker_id=marker_id,
                    x_m=x,
                    y_m=y,
                    z_m=z
                )


                # ----------------------------------
                # Update marker-specific state
                # ----------------------------------

                with tracked_markers_lock:

                    tracked_markers[
                        marker_id
                    ] = {
                        "result": result,
                        "last_seen":
                            current_monotonic_time
                    }


                # ----------------------------------
                # Periodic CSV logging
                # ----------------------------------

                last_log_time = last_log_times.get(
                    marker_id,
                    0.0
                )

                if (
                    current_monotonic_time
                    - last_log_time
                    >= LOG_INTERVAL_SECONDS
                ):

                    aruco_logger.log(result)

                    last_log_times[
                        marker_id
                    ] = current_monotonic_time


                # ----------------------------------
                # Marker centre in image
                # ----------------------------------

                marker_corners = np.array(
                    corners[i],
                    dtype=np.float32
                ).reshape(4, 2)

                centre_x = int(
                    marker_corners[:, 0].mean()
                )

                centre_y = int(
                    marker_corners[:, 1].mean()
                )


                # ----------------------------------
                # Draw coordinate axes
                # ----------------------------------

                cv2.drawFrameAxes(
                    annotated_frame,
                    pose_estimator.camera_matrix,
                    pose_estimator.distortion_coefficients,
                    rvec,
                    tvec,
                    MARKER_SIZE_M * 0.5
                )


                # ----------------------------------
                # Draw text overlay
                # ----------------------------------

                text_x = centre_x + 10
                text_y = centre_y

                cv2.putText(
                    annotated_frame,
                    f"ID: {result.marker_id}",
                    (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    annotated_frame,
                    f"X: {result.x_m:+.3f} m",
                    (text_x, text_y + 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    annotated_frame,
                    f"Y: {result.y_m:+.3f} m",
                    (text_x, text_y + 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    annotated_frame,
                    f"Z: {result.z_m:+.3f} m",
                    (text_x, text_y + 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    2
                )


        # ------------------------------------------
        # Marker count
        # ------------------------------------------

        marker_count = (
            0 if ids is None else len(ids)
        )

        cv2.putText(
            annotated_frame,
            f"Markers detected: {marker_count}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )


        # ------------------------------------------
        # JPEG encoding
        # ------------------------------------------

        success, buffer = cv2.imencode(
            ".jpg",
            annotated_frame,
            [
                cv2.IMWRITE_JPEG_QUALITY,
                JPEG_QUALITY
            ]
        )

        if not success:
            continue

        frame_bytes = buffer.tobytes()


        # ------------------------------------------
        # MJPEG output
        # ------------------------------------------

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + frame_bytes
            + b"\r\n"
        )


# --------------------------------------------------
# Main webpage
# --------------------------------------------------

@app.route("/")
def index():

    return f"""
    <!DOCTYPE html>

    <html>

        <head>
            <title>
                OAK-D Lite ArUco Detection
            </title>
        </head>

        <body>

            <h1>
                OAK-D Lite ArUco Detection
            </h1>

            <p>
                Dictionary:
                {ARUCO_DICTIONARY}
                <br>

                Marker size:
                {MARKER_SIZE_M * 1000:.0f} mm
                <br>

                Logging interval:
                {LOG_INTERVAL_SECONDS:.1f} s
                <br>

                Visibility timeout:
                {VISIBILITY_TIMEOUT_SECONDS:.1f} s
            </p>

            <p>
                Tracked ArUco JSON:
                <a href="/api/aruco/markers">
                    /api/aruco/markers
                </a>
            </p>

            <img
                src="/video_feed"
                width="{CAMERA_WIDTH}"
                height="{CAMERA_HEIGHT}"
            >

        </body>

    </html>
    """


# --------------------------------------------------
# Video endpoint
# --------------------------------------------------

@app.route("/video_feed")
def video_feed():

    return Response(
        generate_frames(),
        mimetype=(
            "multipart/x-mixed-replace; "
            "boundary=frame"
        )
    )


# --------------------------------------------------
# All tracked ArUco markers JSON endpoint
# --------------------------------------------------

@app.route("/api/aruco/markers")
def aruco_markers():
    """
    Return the most recent information for every
    ArUco marker ID detected since program startup.

    Each marker is independently assigned:
        - latest position
        - latest timestamp
        - age
        - visibility state
    """

    current_time = time.monotonic()

    markers = []

    with tracked_markers_lock:

        for marker_id in sorted(
            tracked_markers.keys()
        ):

            marker_state = tracked_markers[
                marker_id
            ]

            result = marker_state["result"]

            last_seen = marker_state[
                "last_seen"
            ]


            # --------------------------------------
            # Detection age
            # --------------------------------------

            age_seconds = (
                current_time - last_seen
            )


            # --------------------------------------
            # Visibility state
            # --------------------------------------

            currently_visible = (
                age_seconds
                <= VISIBILITY_TIMEOUT_SECONDS
            )


            # --------------------------------------
            # Build marker JSON object
            # --------------------------------------

            marker_data = (
                result.to_dict()
            )

            marker_data[
                "currently_visible"
            ] = currently_visible

            marker_data[
                "age_seconds"
            ] = round(
                age_seconds,
                3
            )

            markers.append(
                marker_data
            )


    # ----------------------------------------------
    # Summary information
    # ----------------------------------------------

    visible_count = sum(
        1
        for marker in markers
        if marker["currently_visible"]
    )

    return jsonify({
        "detected": len(markers) > 0,
        "tracked_marker_count": len(markers),
        "currently_visible_count":
            visible_count,
        "markers": markers
    })


# --------------------------------------------------
# Individual marker JSON endpoint
# --------------------------------------------------

@app.route("/api/aruco/markers/<int:marker_id>")
def aruco_marker(marker_id):
    """
    Return information for one specific marker ID.
    """

    current_time = time.monotonic()

    with tracked_markers_lock:

        marker_state = tracked_markers.get(
            marker_id
        )

        if marker_state is None:

            return jsonify({
                "found": False,
                "marker_id": marker_id,
                "message": (
                    f"Marker ID {marker_id} "
                    "has not been detected."
                )
            }), 404


        result = marker_state["result"]

        age_seconds = (
            current_time
            - marker_state["last_seen"]
        )

        currently_visible = (
            age_seconds
            <= VISIBILITY_TIMEOUT_SECONDS
        )

        marker_data = result.to_dict()

        marker_data[
            "currently_visible"
        ] = currently_visible

        marker_data[
            "age_seconds"
        ] = round(
            age_seconds,
            3
        )


    return jsonify({
        "found": True,
        "data": marker_data
    })


# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":

    try:

        print("\nOAK-D Lite initialized.")

        print(
            f"ArUco dictionary: "
            f"{ARUCO_DICTIONARY}"
        )

        print(
            f"Marker size: "
            f"{MARKER_SIZE_M:.3f} m"
        )

        print(
            f"Logging to: "
            f"{LOG_FILE_PATH}"
        )

        print(
            f"Logging interval: "
            f"{LOG_INTERVAL_SECONDS:.1f} s"
        )

        print(
            f"Visibility timeout: "
            f"{VISIBILITY_TIMEOUT_SECONDS:.1f} s"
        )

        print("\nStarting ArUco stream...")

        print(
            "Video: "
            "http://127.0.0.1:5000"
        )

        print(
            "All markers JSON: "
            "http://127.0.0.1:5000"
            "/api/aruco/markers"
        )

        print(
            "Individual marker example: "
            "http://127.0.0.1:5000"
            "/api/aruco/markers/0"
        )

        print("Press Ctrl+C to stop.\n")

        app.run(
            host="127.0.0.1",
            port=5000,
            debug=False,
            threaded=True,
            use_reloader=False
        )

    finally:

        print("\nClosing OAK-D Lite...")

        camera.close()

        print("Camera closed.")