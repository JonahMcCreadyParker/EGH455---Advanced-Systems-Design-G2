from pathlib import Path
import threading
import time

import cv2
import numpy as np
from flask import Flask, Response, jsonify

from src.camera.oak_vision_pipeline import OakVisionPipeline

from src.aruco.aruco_detector import ArucoDetector
from src.aruco.pose_estimator import ArucoPoseEstimator
from src.aruco.aruco_result import ArucoResult

from src.yolo.yolo_config import YoloConfig


# =========================================================
# Paths
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = (
    PROJECT_ROOT
    / "models"
    / "valve_yolov8n"
)

BLOB_PATH = (
    MODEL_DIR
    / "best_openvino_2022.1_6shave.blob"
)

CONFIG_PATH = (
    MODEL_DIR
    / "best.json"
)


# =========================================================
# Camera configuration
# =========================================================

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 15

JPEG_QUALITY = 80


# =========================================================
# ArUco configuration
# =========================================================

ARUCO_DICTIONARY = "DICT_4X4_50"

MARKER_SIZE_M = 0.200

VISIBILITY_TIMEOUT_SECONDS = 0.5


# =========================================================
# Flask configuration
# =========================================================

FLASK_HOST = "127.0.0.1"
FLASK_PORT = 5000


# =========================================================
# YOLO configuration
# =========================================================

yolo_config = YoloConfig(
    CONFIG_PATH
)

if not BLOB_PATH.exists():

    raise FileNotFoundError(
        f"YOLO blob file not found:\n{BLOB_PATH}"
    )


# =========================================================
# Shared state
# =========================================================

state_lock = threading.Lock()

latest_jpeg = None

latest_yolo_results = []

tracked_markers = {}

latest_fps = 0.0

stop_event = threading.Event()


# =========================================================
# Flask
# =========================================================

app = Flask(__name__)


# =========================================================
# YOLO annotation
# =========================================================

def annotate_yolo(
    frame,
    yolo_results,
    vision_pipeline
):

    frame_height, frame_width = (
        frame.shape[:2]
    )

    for result in yolo_results:

        (
            xmin,
            ymin,
            xmax,
            ymax
        ) = (
            vision_pipeline
            .yolo_bbox_to_frame_pixels(
                result,
                frame_width,
                frame_height
            )
        )

        cv2.rectangle(
            frame,
            (xmin, ymin),
            (xmax, ymax),
            (255, 255, 255),
            2
        )

        label_text = (
            f"{result.class_name} "
            f"{result.confidence:.2f}"
        )

        cv2.putText(
            frame,
            label_text,
            (
                xmin,
                max(
                    20,
                    ymin - 10
                )
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )


# =========================================================
# ArUco processing
# =========================================================

def process_aruco(
    frame,
    aruco_detector,
    pose_estimator
):

    corners, ids, _ = (
        aruco_detector.detect(
            frame
        )
    )

    results = []

    if ids is None or len(ids) == 0:

        return results

    annotated = (
        aruco_detector.annotate(
            frame,
            corners,
            ids
        )
    )

    if annotated is not None:

        frame[:] = annotated

    poses = (
        pose_estimator.estimate_pose(
            corners
        )
    )

    marker_ids = (
        ids.flatten()
    )

    for (
        marker_id,
        marker_corners,
        pose
    ) in zip(
        marker_ids,
        corners,
        poses
    ):

        if pose is None:
            continue

        marker_id = int(
            marker_id
        )

        rvec = pose["rvec"]
        tvec = pose["tvec"]

        x_m = float(
            tvec[0][0]
        )

        y_m = float(
            tvec[1][0]
        )

        z_m = float(
            tvec[2][0]
        )

        result = ArucoResult.create(
            marker_id=marker_id,
            x_m=x_m,
            y_m=y_m,
            z_m=z_m
        )

        results.append(
            result
        )

        # ---------------------------------------------
        # Draw coordinate axes
        # ---------------------------------------------

        cv2.drawFrameAxes(
            frame,
            pose_estimator.camera_matrix,
            pose_estimator.distortion_coefficients,
            rvec,
            tvec,
            MARKER_SIZE_M * 0.5
        )

        # ---------------------------------------------
        # Marker position for text
        # ---------------------------------------------

        marker_points = np.array(
            marker_corners,
            dtype=np.float32
        ).reshape(
            4,
            2
        )

        text_x = int(
            marker_points[0][0]
        )

        text_y = max(
            80,
            int(
                marker_points[0][1]
            )
        )

        pose_text = (
            f"ID {marker_id} | "
            f"X {x_m:.2f} "
            f"Y {y_m:.2f} "
            f"Z {z_m:.2f} m"
        )

        cv2.putText(
            frame,
            pose_text,
            (
                text_x,
                text_y - 10
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            2
        )

    return results


# =========================================================
# ArUco tracking
# =========================================================

def update_tracked_markers(
    aruco_results,
    current_time
):

    for result in aruco_results:

        tracked_markers[
            result.marker_id
        ] = {
            "result": result,
            "last_seen": current_time
        }


def get_aruco_state():

    current_time = (
        time.monotonic()
    )

    markers = []

    visible_count = 0

    for marker_id in sorted(
        tracked_markers.keys()
    ):

        marker_state = (
            tracked_markers[
                marker_id
            ]
        )

        result = (
            marker_state["result"]
        )

        age_seconds = max(
            0.0,
            current_time
            - marker_state["last_seen"]
        )

        currently_visible = (
            age_seconds
            <= VISIBILITY_TIMEOUT_SECONDS
        )

        if currently_visible:
            visible_count += 1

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

    return {
        "detected":
            len(markers) > 0,

        "tracked_marker_count":
            len(markers),

        "currently_visible_count":
            visible_count,

        "markers":
            markers
    }


# =========================================================
# Status overlay
# =========================================================

def annotate_status(
    frame,
    fps,
    yolo_count,
    aruco_count
):

    cv2.putText(
        frame,
        f"TAIP FPS: {fps:.1f}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"YOLO detections: {yolo_count}",
        (10, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"ArUco markers: {aruco_count}",
        (10, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )


# =========================================================
# Background processing
# =========================================================

def processing_loop():

    global latest_jpeg
    global latest_yolo_results
    global latest_fps

    aruco_detector = ArucoDetector(
        ARUCO_DICTIONARY
    )

    print()
    print(
        "Starting combined TAIP perception pipeline"
    )

    print(
        "------------------------------------------"
    )

    print(
        f"Camera frame: "
        f"{CAMERA_WIDTH} x {CAMERA_HEIGHT}"
    )

    print(
        f"YOLO input:   "
        f"{yolo_config.input_width} x "
        f"{yolo_config.input_height}"
    )

    print(
        f"YOLO labels:  "
        f"{yolo_config.labels}"
    )

    print(
        f"ArUco dict:   "
        f"{ARUCO_DICTIONARY}"
    )

    print(
        f"Marker size:  "
        f"{MARKER_SIZE_M:.3f} m"
    )

    print(
        "------------------------------------------"
    )

    print()

    try:

        with OakVisionPipeline(
            blob_path=BLOB_PATH,
            yolo_config=yolo_config,
            camera_width=CAMERA_WIDTH,
            camera_height=CAMERA_HEIGHT,
            camera_fps=CAMERA_FPS
        ) as vision:

            print(
                "OAK-D Lite connected."
            )

            print(
                "YOLO model loaded onto Myriad X."
            )

            (
                camera_matrix,
                distortion_coefficients
            ) = vision.get_rgb_calibration()

            pose_estimator = (
                ArucoPoseEstimator(
                    camera_matrix=
                        camera_matrix,

                    distortion_coefficients=
                        distortion_coefficients,

                    marker_size_m=
                        MARKER_SIZE_M
                )
            )

            print(
                "RGB calibration loaded."
            )

            print(
                "ArUco pose estimator ready."
            )

            print()

            frame_counter = 0

            start_time = (
                time.monotonic()
            )

            while not stop_event.is_set():

                # -----------------------------------------
                # Receive synchronised frame + YOLO result
                # -----------------------------------------

                (
                    frame,
                    yolo_results,
                    sequence_number
                ) = (
                    vision
                    .get_frame_and_detections()
                )

                current_time = (
                    time.monotonic()
                )

                # -----------------------------------------
                # ArUco
                # -----------------------------------------

                aruco_results = (
                    process_aruco(
                        frame,
                        aruco_detector,
                        pose_estimator
                    )
                )

                with state_lock:

                    update_tracked_markers(
                        aruco_results,
                        current_time
                    )

                # -----------------------------------------
                # YOLO annotation
                # -----------------------------------------

                annotate_yolo(
                    frame,
                    yolo_results,
                    vision
                )

                # -----------------------------------------
                # FPS
                # -----------------------------------------

                frame_counter += 1

                elapsed = (
                    current_time
                    - start_time
                )

                if elapsed > 0:

                    fps = (
                        frame_counter
                        / elapsed
                    )

                else:

                    fps = 0.0

                # -----------------------------------------
                # General overlay
                # -----------------------------------------

                annotate_status(
                    frame,
                    fps,
                    len(yolo_results),
                    len(aruco_results)
                )

                # -----------------------------------------
                # JPEG
                # -----------------------------------------

                success, encoded_frame = (
                    cv2.imencode(
                        ".jpg",
                        frame,
                        [
                            cv2.IMWRITE_JPEG_QUALITY,
                            JPEG_QUALITY
                        ]
                    )
                )

                if not success:
                    continue

                jpeg_bytes = (
                    encoded_frame.tobytes()
                )

                # -----------------------------------------
                # Shared state
                # -----------------------------------------

                with state_lock:

                    latest_jpeg = (
                        jpeg_bytes
                    )

                    latest_yolo_results = (
                        yolo_results
                    )

                    latest_fps = (
                        fps
                    )

    except Exception as error:

        print()
        print(
            "Combined processing thread failed:"
        )

        print(
            repr(error)
        )

        raise


# =========================================================
# Web page
# =========================================================

@app.route("/")
def index():

    return """
    <!DOCTYPE html>

    <html>

    <head>
        <title>TAIP Combined Detection</title>
    </head>

    <body>

        <h1>
            TAIP Combined Perception Test
        </h1>

        <p>
            YOLO inference:
            OAK-D Lite Myriad X
        </p>

        <p>
            ArUco detection and pose:
            Raspberry Pi 5
        </p>

        <img
            src="/video_feed"
            style="max-width: 100%;"
        >

        <p>
            <a href="/api/taip">
                Combined TAIP JSON
            </a>
        </p>

        <p>
            <a href="/api/yolo/detections">
                YOLO JSON
            </a>
        </p>

        <p>
            <a href="/api/aruco/markers">
                ArUco JSON
            </a>
        </p>

    </body>

    </html>
    """


# =========================================================
# MJPEG stream
# =========================================================

def generate_mjpeg():

    while True:

        with state_lock:
            jpeg = latest_jpeg

        if jpeg is None:

            time.sleep(
                0.01
            )

            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + jpeg
            + b"\r\n"
        )

        time.sleep(
            0.005
        )


@app.route("/video_feed")
def video_feed():

    return Response(
        generate_mjpeg(),
        mimetype=(
            "multipart/x-mixed-replace; "
            "boundary=frame"
        )
    )


# =========================================================
# YOLO API
# =========================================================

@app.route(
    "/api/yolo/detections"
)
def api_yolo_detections():

    with state_lock:

        results = [
            result.to_dict()
            for result
            in latest_yolo_results
        ]

    return jsonify(
        {
            "detected":
                len(results) > 0,

            "detection_count":
                len(results),

            "detections":
                results
        }
    )


# =========================================================
# ArUco API
# =========================================================

@app.route(
    "/api/aruco/markers"
)
def api_aruco_markers():

    with state_lock:

        state = (
            get_aruco_state()
        )

    return jsonify(
        state
    )


# =========================================================
# Combined TAIP API
# =========================================================

@app.route(
    "/api/taip"
)
def api_taip():

    with state_lock:

        yolo_results = [
            result.to_dict()
            for result
            in latest_yolo_results
        ]

        aruco_state = (
            get_aruco_state()
        )

        fps = latest_fps

    return jsonify(
        {
            "fps":
                round(
                    fps,
                    2
                ),

            "yolo": {
                "detected":
                    len(
                        yolo_results
                    ) > 0,

                "detection_count":
                    len(
                        yolo_results
                    ),

                "detections":
                    yolo_results
            },

            "aruco":
                aruco_state
        }
    )


# =========================================================
# Main
# =========================================================

if __name__ == "__main__":

    processing_thread = (
        threading.Thread(
            target=processing_loop,
            daemon=True
        )
    )

    processing_thread.start()

    try:

        app.run(
            host=FLASK_HOST,
            port=FLASK_PORT,
            debug=False,
            threaded=True,
            use_reloader=False
        )

    except KeyboardInterrupt:

        print()
        print(
            "Stopping combined TAIP test..."
        )

    finally:

        stop_event.set()