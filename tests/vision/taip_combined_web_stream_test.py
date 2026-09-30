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

from src.detection.valve_state_tracker import ValveStateTracker
from src.detection.detection_manager import DetectionManager

from src.logging_utils.valve_event_logger import ValveEventLogger

from src.gauge.gauge_calibration import GaugeCalibration
from src.gauge.gauge_reading_tracker import GaugeReadingTracker

from src.interface.taip_web_payload import TaipWebPayload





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

VALVE_LOG_FILE_PATH = (
    PROJECT_ROOT
    / "logs"
    / "valve_events.csv"
)

VALVE_LOG_INTERVAL_SECONDS = 1.0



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

# Physical marker size:
# 200 mm x 200 mm
MARKER_SIZE_M = 0.200

VISIBILITY_TIMEOUT_SECONDS = 0.5


# =========================================================
# Valve state configuration
# =========================================================

VALVE_HISTORY_SIZE = 5

VALVE_MIN_CONFIRMATIONS = 3

VALVE_VISIBILITY_TIMEOUT_SECONDS = 0.5

VALVE_EVIDENCE_RESET_SECONDS = 1.0

VALVE_MIN_CONFIDENCE = 0.50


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
# Gauge configuration
# =========================================================

GAUGE_REQUIRED_CONSECUTIVE_FRAMES = 3

GAUGE_VISIBILITY_TIMEOUT_SECONDS = 0.5

GAUGE_CENTRE_MIN_CONFIDENCE = 0.30

GAUGE_TIP_MIN_CONFIDENCE = 0.20

GAUGE_MIN_NEEDLE_LENGTH_NORM = None

GAUGE_MAX_NEEDLE_LENGTH_NORM = None

# ---------------------------------------------------------
# Geometric plausibility limits
#
# Leave disabled until representative real measurements
# have been collected.
# ---------------------------------------------------------

GAUGE_MIN_NEEDLE_LENGTH_NORM = None

GAUGE_MAX_NEEDLE_LENGTH_NORM = None


# ---------------------------------------------------------
# Gauge calibration
#
# IMPORTANT:
# We have NOT yet measured the physical gauge's angle-to-
# pressure relationship, so pressure conversion is not
# enabled yet.
#
# Once measured, this becomes:
#
# gauge_calibration = GaugeCalibration(
#     start_angle_deg=...,
#     end_angle_deg=...,
#     min_pressure_bar=...,
#     max_pressure_bar=...,
#     direction="cw"  # or "ccw"
# )
# ---------------------------------------------------------

gauge_calibration = GaugeCalibration(
    calibration_points=[
        (174.0, 2.0),
        (158.0, 3.0),
        (115.0, 4.0)
    ]
)


# =========================================================
# Valve state tracker
# =========================================================

valve_tracker = ValveStateTracker(
    open_class="valve_open",
    closed_class="valve_closed",

    history_size=VALVE_HISTORY_SIZE,

    min_confirmations=(
        VALVE_MIN_CONFIRMATIONS
    ),

    min_confidence=(
        VALVE_MIN_CONFIDENCE
    ),

    visibility_timeout=(
        VALVE_VISIBILITY_TIMEOUT_SECONDS
    ),

    evidence_reset_timeout=(
        VALVE_EVIDENCE_RESET_SECONDS
    )
)


gauge_tracker = GaugeReadingTracker(
    centre_class="centre",
    tip_class="tip",

    required_consecutive_frames=(
        GAUGE_REQUIRED_CONSECUTIVE_FRAMES
    ),

    centre_min_confidence=(
        GAUGE_CENTRE_MIN_CONFIDENCE
    ),

    tip_min_confidence=(
        GAUGE_TIP_MIN_CONFIDENCE
    ),

    visibility_timeout=(
        GAUGE_VISIBILITY_TIMEOUT_SECONDS
    ),

    calibration=(
        gauge_calibration
    ),

    min_needle_length_norm=(
        GAUGE_MIN_NEEDLE_LENGTH_NORM
    ),

    max_needle_length_norm=(
        GAUGE_MAX_NEEDLE_LENGTH_NORM
    )
)


# =========================================================
# Detection manager
# =========================================================

detection_manager = DetectionManager(
    valve_tracker=valve_tracker,

    gauge_tracker=gauge_tracker,

    aruco_visibility_timeout=(
        VISIBILITY_TIMEOUT_SECONDS
    )
)

valve_event_logger = ValveEventLogger(
    file_path=VALVE_LOG_FILE_PATH,

    observation_interval_seconds=(
        VALVE_LOG_INTERVAL_SECONDS
    )
)




# =========================================================
# Shared web state
# =========================================================

state_lock = threading.Lock()

latest_jpeg = None

latest_fps = 0.0

stop_event = threading.Event()


# =========================================================
# Flask application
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
    """
    Draw raw YOLO detections onto the original 640x480
    camera frame.

    The YOLO model receives a 640x640 letterboxed image,
    so its normalized bounding boxes must first be mapped
    back onto the original camera-frame coordinates.
    """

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

        # -------------------------------------------------
        # Bounding box
        # -------------------------------------------------

        cv2.rectangle(
            frame,
            (xmin, ymin),
            (xmax, ymax),
            (255, 255, 255),
            2
        )

        # -------------------------------------------------
        # Class + confidence
        # -------------------------------------------------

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
    """
    Detect ArUco markers, estimate their relative pose and
    annotate the frame.

    Returns:
        list[ArucoResult]
    """

    corners, ids, _ = (
        aruco_detector.detect(
            frame
        )
    )

    results = []

    # -----------------------------------------------------
    # No markers found
    # -----------------------------------------------------

    if ids is None or len(ids) == 0:

        return results

    # -----------------------------------------------------
    # Draw standard ArUco boundaries / IDs
    # -----------------------------------------------------

    annotated = (
        aruco_detector.annotate(
            frame,
            corners,
            ids
        )
    )

    if annotated is not None:

        frame[:] = annotated

    # -----------------------------------------------------
    # Estimate marker poses
    # -----------------------------------------------------

    poses = (
        pose_estimator.estimate_pose(
            corners
        )
    )

    marker_ids = (
        ids.flatten()
    )

    # -----------------------------------------------------
    # Process each detected marker
    # -----------------------------------------------------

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

        # -------------------------------------------------
        # Structured ArUco result
        # -------------------------------------------------

        result = ArucoResult.create(
            marker_id=marker_id,
            x_m=x_m,
            y_m=y_m,
            z_m=z_m
        )

        results.append(
            result
        )

        # -------------------------------------------------
        # Draw marker pose axes
        # -------------------------------------------------

        cv2.drawFrameAxes(
            frame,
            pose_estimator.camera_matrix,
            pose_estimator.distortion_coefficients,
            rvec,
            tvec,
            MARKER_SIZE_M * 0.5
        )

        # -------------------------------------------------
        # Determine location for text
        # -------------------------------------------------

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

        # -------------------------------------------------
        # Pose text
        # -------------------------------------------------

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
# Overall status overlay
# =========================================================

def annotate_status(
    frame,
    fps,
    yolo_count,
    aruco_count,
    valve_state,
    gauge_state
):
    """
    Draw general TAIP status information onto the frame.

    Raw YOLO results are shown separately through the
    bounding boxes. This function displays the higher-level
    confirmed valve state produced by ValveStateTracker.
    """

    # -----------------------------------------------------
    # FPS
    # -----------------------------------------------------

    cv2.putText(
        frame,
        f"TAIP FPS: {fps:.1f}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    # -----------------------------------------------------
    # Raw YOLO detection count
    # -----------------------------------------------------

    cv2.putText(
        frame,
        (
            f"YOLO detections: "
            f"{yolo_count}"
        ),
        (10, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    # -----------------------------------------------------
    # ArUco marker count
    # -----------------------------------------------------

    cv2.putText(
        frame,
        (
            f"ArUco markers: "
            f"{aruco_count}"
        ),
        (10, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    # -----------------------------------------------------
    # Stable valve state
    # -----------------------------------------------------

    if valve_state["state_confirmed"]:

        valve_text = (
            f"Valve: "
            f"{valve_state['state'].upper()} "
            f"("
            f"{valve_state['support_count']}/"
            f"{valve_state['required_confirmations']}"
            f")"
        )

        # If the valve is not currently visible, make that
        # explicit while preserving the last confirmed state.

        if not valve_state["currently_visible"]:

            valve_text += " - not visible"

    elif valve_state["currently_visible"]:

        valve_text = (
            "Valve: DETECTED - confirming..."
        )

    else:

        valve_text = (
            "Valve: not visible"
        )

    cv2.putText(
        frame,
        valve_text,
        (10, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )


# =========================================================
# Background perception processing
# =========================================================

def processing_loop():

    global latest_jpeg
    global latest_fps

    # -----------------------------------------------------
    # Create ArUco detector
    # -----------------------------------------------------

    aruco_detector = ArucoDetector(
        ARUCO_DICTIONARY
    )

    # -----------------------------------------------------
    # Startup information
    # -----------------------------------------------------

    print()

    print(
        "Starting combined TAIP perception pipeline"
    )

    print(
        "------------------------------------------"
    )

    print(
        f"Camera frame: "
        f"{CAMERA_WIDTH} x "
        f"{CAMERA_HEIGHT}"
    )

    print(
        f"Camera FPS:   "
        f"{CAMERA_FPS}"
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
        f"YOLO conf:    "
        f"{yolo_config.confidence_threshold}"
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
        f"Valve history: "
        f"{VALVE_HISTORY_SIZE}"
    )

    print(
        f"Valve confirm: "
        f"{VALVE_MIN_CONFIRMATIONS}"
    )

    print(
        "------------------------------------------"
    )

    print()

    try:

        # -------------------------------------------------
        # Start reusable OAK vision pipeline
        # -------------------------------------------------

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

            # ---------------------------------------------
            # Camera calibration
            # ---------------------------------------------

            (
                camera_matrix,
                distortion_coefficients
            ) = vision.get_rgb_calibration()

            # ---------------------------------------------
            # ArUco pose estimator
            # ---------------------------------------------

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

            print(
                "Detection manager ready."
            )

            print()

            # ---------------------------------------------
            # FPS timing
            # ---------------------------------------------

            frame_counter = 0

            start_time = (
                time.monotonic()
            )

            # =============================================
            # Main processing loop
            # =============================================

            while not stop_event.is_set():

                # -----------------------------------------
                # Receive synchronised RGB + YOLO result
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
                # ArUco processing on Raspberry Pi
                # -----------------------------------------

                aruco_results = (
                    process_aruco(
                        frame,
                        aruco_detector,
                        pose_estimator
                    )
                )

                # -----------------------------------------
                # Update central perception state
                #
                # This handles:
                #   - latest YOLO results
                #   - valve temporal confirmation
                #   - ArUco tracking
                #   - visibility state
                # -----------------------------------------

                detection_manager.update(
                    yolo_results=
                        yolo_results,

                    aruco_results=
                        aruco_results,

                    current_time=
                        current_time
                )

                # -----------------------------------------
                # Obtain stable valve state
                # -----------------------------------------

                valve_state = (
                    detection_manager
                    .get_valve_state(
                        current_time
                    )
                )


                gauge_state = (
                    detection_manager
                    .get_gauge_state(
                        current_time
                    )
                )

                
                # -----------------------------------------
                # Event-oriented valve logging
                # -----------------------------------------

                valve_event_logger.update(
                    valve_state=valve_state,
                    current_time=current_time
                )


                # -----------------------------------------
                # Draw raw YOLO detections
                # -----------------------------------------

                annotate_yolo(
                    frame,
                    yolo_results,
                    vision
                )

                # -----------------------------------------
                # FPS calculation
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
                # General TAIP status
                # -----------------------------------------

                annotate_status(
                    frame=frame,
                    fps=fps,

                    yolo_count=
                        len(yolo_results),

                    aruco_count=
                        len(aruco_results),

                    valve_state=
                        valve_state,

                    gauge_state=
                        gauge_state
                )



                # -----------------------------------------------------
                # Gauge status
                # -----------------------------------------------------

                if gauge_state["gauge_confirmed"]:

                    if gauge_state["reading_valid"]:

                        gauge_text = (
                            f"Gauge: "
                            f"{gauge_state['pressure_bar']:.2f} bar "
                            f"| "
                            f"{gauge_state['needle_angle_deg']:.1f} deg"
                        )

                    else:

                        gauge_text = (
                            f"Gauge angle: "
                            f"{gauge_state['needle_angle_deg']:.1f} deg "
                            f"- calibration required"
                        )

                elif gauge_state["currently_visible"]:

                    gauge_text = (
                        f"Gauge: DETECTED - confirming "
                        f"("
                        f"{gauge_state['consecutive_valid_frames']}/"
                        f"{gauge_state['required_consecutive_frames']}"
                        f")"
                    )

                else:

                    gauge_text = (
                        "Gauge: not visible"
                    )

                cv2.putText(
                    frame,
                    gauge_text,
                    (10, 125),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2
                )



                # -----------------------------------------
                # Encode browser frame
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
                # Publish web state
                # -----------------------------------------

                with state_lock:

                    latest_jpeg = (
                        jpeg_bytes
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
# Main webpage
# =========================================================

@app.route("/")
def index():

    return """
    <!DOCTYPE html>

    <html>

    <head>

        <title>
            TAIP Combined Detection
        </title>

        <meta
            name="viewport"
            content="width=device-width, initial-scale=1"
        >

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

        <p>
            Valve state:
            temporally confirmed from YOLO detections
        </p>

        <img
            src="/video_feed"
            style="max-width: 100%;"
        >

        <h2>
            JSON Interfaces
        </h2>

        <p>
            <a href="/api/taip">
                Combined TAIP JSON
            </a>
        </p>

        <p>
            <a href="/api/valve">
                Confirmed Valve State
            </a>
        </p>

        <p>
            <a href="/api/gauge">
                Gauge Reading State
            </a>
        </p>

        <p>
            <a href="/api/yolo/detections">
                Raw YOLO Detections
            </a>
        </p>

        <p>
            <a href="/api/aruco/markers">
                ArUco Marker State
            </a>
        </p>

    </body>

    </html>
    """


# =========================================================
# MJPEG stream generator
# =========================================================

def generate_mjpeg():

    while True:

        with state_lock:

            jpeg = (
                latest_jpeg
            )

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

        # Prevent Flask from repeatedly sending the same
        # image as fast as the thread can execute.

        time.sleep(
            0.005
        )


# =========================================================
# Video endpoint
# =========================================================

@app.route(
    "/video_feed"
)
def video_feed():

    return Response(
        generate_mjpeg(),

        mimetype=(
            "multipart/x-mixed-replace; "
            "boundary=frame"
        )
    )


# =========================================================
# Raw YOLO API
# =========================================================

@app.route(
    "/api/yolo/detections"
)
def api_yolo_detections():

    return jsonify(
        detection_manager
        .get_yolo_state()
    )


# =========================================================
# Valve API
# =========================================================

@app.route(
    "/api/valve"
)
def api_valve():

    return jsonify(
        detection_manager
        .get_valve_state()
    )


@app.route(
    "/api/gauge"
)
def api_gauge():

    return jsonify(
        detection_manager
        .get_gauge_state()
    )

# =========================================================
# ArUco API
# =========================================================

@app.route(
    "/api/aruco/markers"
)
def api_aruco_markers():

    return jsonify(
        detection_manager
        .get_aruco_state()
    )


# =========================================================
# Combined TAIP API
# =========================================================

@app.route(
    "/api/taip"
)
def api_taip():

    with state_lock:

        fps = latest_fps

    internal_state = (
        detection_manager
        .get_state()
    )

    web_payload = (
        TaipWebPayload.create(
            detection_state=
                internal_state,

            fps=fps
        )
    )

    return jsonify(
        web_payload
    )



@app.route(
    "/api/health"
)
def api_health():

    with state_lock:

        has_frame = (
            latest_jpeg
            is not None
        )

        fps = (
            latest_fps
        )

    return jsonify(
        {
            "service":
                "TAIP",

            "status":
                (
                    "ok"
                    if has_frame
                    else "starting"
                ),

            "camera_active":
                has_frame,

            "fps":
                round(
                    float(fps),
                    2
                )
        }
    )


# =========================================================
# Main
# =========================================================

if __name__ == "__main__":

    # -----------------------------------------------------
    # Start perception processing independently of Flask
    # -----------------------------------------------------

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