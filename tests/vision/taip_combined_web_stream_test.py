from pathlib import Path
import threading
import time

import cv2
import depthai as dai
import numpy as np
from flask import Flask, Response, jsonify

from src.aruco.aruco_detector import ArucoDetector
from src.aruco.pose_estimator import ArucoPoseEstimator
from src.aruco.aruco_result import ArucoResult

from src.yolo.yolo_config import YoloConfig
from src.yolo.yolo_result import YoloResult


# =========================================================
# Paths
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "models" / "valve_yolov8n"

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

# Physical marker dimension = 200 mm
MARKER_SIZE_M = 0.200

VISIBILITY_TIMEOUT_SECONDS = 0.5


# =========================================================
# Flask configuration
# =========================================================

FLASK_HOST = "127.0.0.1"
FLASK_PORT = 5000


# =========================================================
# Load YOLO configuration
# =========================================================

yolo_config = YoloConfig(CONFIG_PATH)

if not BLOB_PATH.exists():
    raise FileNotFoundError(
        f"YOLO blob file not found:\n{BLOB_PATH}"
    )


# =========================================================
# Shared application state
# =========================================================

state_lock = threading.Lock()

latest_jpeg = None

latest_yolo_results = []

tracked_markers = {}

latest_fps = 0.0

stop_event = threading.Event()


# =========================================================
# Flask application
# =========================================================

app = Flask(__name__)


# =========================================================
# Create combined DepthAI pipeline
# =========================================================

def create_pipeline():

    pipeline = dai.Pipeline()

    # -----------------------------------------------------
    # RGB camera
    # -----------------------------------------------------

    camera = pipeline.create(
        dai.node.ColorCamera
    )

    camera.setBoardSocket(
        dai.CameraBoardSocket.CAM_A
    )

    camera.setResolution(
        dai.ColorCameraProperties
        .SensorResolution
        .THE_1080_P
    )

    # This is the frame geometry used by ArUco and by
    # the final browser stream.
    camera.setPreviewSize(
        CAMERA_WIDTH,
        CAMERA_HEIGHT
    )

    camera.setInterleaved(False)

    camera.setColorOrder(
        dai.ColorCameraProperties.ColorOrder.BGR
    )

    camera.setFps(
        CAMERA_FPS
    )

    # -----------------------------------------------------
    # ImageManip
    #
    # Convert the 640x480 source frame to the input
    # dimensions expected by YOLO WITHOUT stretching it.
    #
    # For the current model:
    #
    #     source = 640x480
    #     NN     = 640x640
    #
    # This results in a 640x480 image centred within
    # a 640x640 image with padding above and below.
    # -----------------------------------------------------

    manip = pipeline.create(
        dai.node.ImageManip
    )

    manip.initialConfig.setResizeThumbnail(
        yolo_config.input_width,
        yolo_config.input_height,
        0,
        0,
        0
    )

    manip.initialConfig.setFrameType(
        dai.ImgFrame.Type.BGR888p
    )

    manip.setMaxOutputFrameSize(
        yolo_config.input_width
        * yolo_config.input_height
        * 3
    )

    # -----------------------------------------------------
    # YOLO network
    # -----------------------------------------------------

    yolo = pipeline.create(
        dai.node.YoloDetectionNetwork
    )

    yolo.setBlobPath(
        str(BLOB_PATH)
    )

    yolo.setConfidenceThreshold(
        yolo_config.confidence_threshold
    )

    yolo.setNumClasses(
        yolo_config.num_classes
    )

    yolo.setCoordinateSize(
        yolo_config.coordinate_size
    )

    yolo.setIouThreshold(
        yolo_config.iou_threshold
    )

    if yolo_config.anchors:
        yolo.setAnchors(
            yolo_config.anchors
        )

    if yolo_config.anchor_masks:
        yolo.setAnchorMasks(
            yolo_config.anchor_masks
        )

    # Do not force the camera pipeline to stop if the
    # neural network temporarily falls behind.
    yolo.input.setBlocking(False)

    # -----------------------------------------------------
    # RGB output to Raspberry Pi
    # -----------------------------------------------------

    rgb_out = pipeline.create(
        dai.node.XLinkOut
    )

    rgb_out.setStreamName(
        "rgb"
    )

    # -----------------------------------------------------
    # Detection output to Raspberry Pi
    # -----------------------------------------------------

    detection_out = pipeline.create(
        dai.node.XLinkOut
    )

    detection_out.setStreamName(
        "detections"
    )

    # -----------------------------------------------------
    # Links
    #
    # One camera output feeds BOTH processing branches.
    # -----------------------------------------------------

    camera.preview.link(
        rgb_out.input
    )

    camera.preview.link(
        manip.inputImage
    )

    manip.out.link(
        yolo.input
    )

    yolo.out.link(
        detection_out.input
    )

    return pipeline


# =========================================================
# YOLO helpers
# =========================================================

def convert_depthai_detections(
    detection_packet
):
    """
    Convert DepthAI ImgDetection objects into the
    subsystem's reusable YoloResult representation.
    """

    results = []

    for detection in detection_packet.detections:

        class_name = yolo_config.get_label(
            detection.label
        )

        result = YoloResult.create(
            class_id=detection.label,
            class_name=class_name,
            confidence=detection.confidence,
            xmin=detection.xmin,
            ymin=detection.ymin,
            xmax=detection.xmax,
            ymax=detection.ymax
        )

        results.append(
            result
        )

    return results


def yolo_bbox_to_frame_pixels(
    result,
    frame_width,
    frame_height
):
    """
    Convert a YOLO bounding box from the letterboxed
    neural-network coordinate system back into the
    original camera-frame coordinate system.

    The NN receives a letterboxed image, whereas ArUco
    and the web stream use the original 640x480 frame.
    """

    nn_width = yolo_config.input_width
    nn_height = yolo_config.input_height

    # -----------------------------------------------------
    # Determine scale used by letterboxing
    # -----------------------------------------------------

    scale = min(
        nn_width / frame_width,
        nn_height / frame_height
    )

    resized_width = (
        frame_width * scale
    )

    resized_height = (
        frame_height * scale
    )

    # Padding introduced by letterboxing
    pad_x = (
        nn_width - resized_width
    ) / 2.0

    pad_y = (
        nn_height - resized_height
    ) / 2.0

    # -----------------------------------------------------
    # Convert normalized NN coordinates into NN pixels
    # -----------------------------------------------------

    nn_xmin = (
        result.xmin * nn_width
    )

    nn_ymin = (
        result.ymin * nn_height
    )

    nn_xmax = (
        result.xmax * nn_width
    )

    nn_ymax = (
        result.ymax * nn_height
    )

    # -----------------------------------------------------
    # Remove letterbox padding and reverse the scale
    # -----------------------------------------------------

    xmin = int(
        (nn_xmin - pad_x)
        / scale
    )

    ymin = int(
        (nn_ymin - pad_y)
        / scale
    )

    xmax = int(
        (nn_xmax - pad_x)
        / scale
    )

    ymax = int(
        (nn_ymax - pad_y)
        / scale
    )

    # -----------------------------------------------------
    # Clip to real image boundaries
    # -----------------------------------------------------

    xmin = max(
        0,
        min(frame_width - 1, xmin)
    )

    ymin = max(
        0,
        min(frame_height - 1, ymin)
    )

    xmax = max(
        0,
        min(frame_width - 1, xmax)
    )

    ymax = max(
        0,
        min(frame_height - 1, ymax)
    )

    return (
        xmin,
        ymin,
        xmax,
        ymax
    )


def annotate_yolo(
    frame,
    results
):
    """
    Draw YOLO bounding boxes and class/confidence labels
    onto the 640x480 source frame.
    """

    frame_height, frame_width = (
        frame.shape[:2]
    )

    for result in results:

        (
            xmin,
            ymin,
            xmax,
            ymax
        ) = yolo_bbox_to_frame_pixels(
            result,
            frame_width,
            frame_height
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
                max(20, ymin - 10)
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
    Detect ArUco markers, estimate their pose and annotate
    the frame.

    Returns:
        list[ArucoResult]
    """

    corners, ids, _ = (
        aruco_detector.detect(
            frame
        )
    )

    results = []

    if ids is None or len(ids) == 0:
        return results

    # Draw standard ArUco boundaries/IDs.
    annotated = (
        aruco_detector.annotate(
            frame,
            corners,
            ids
        )
    )

    # Support either an in-place annotation implementation
    # or one that returns the resulting frame.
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

        # -------------------------------------------------
        # Draw pose axes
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
        # Pose text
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

        text_y = int(
            marker_points[0][1]
        )

        text_y = max(
            80,
            text_y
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
# Shared ArUco tracking
# =========================================================

def update_tracked_markers(
    aruco_results,
    current_monotonic_time
):

    for result in aruco_results:

        tracked_markers[
            result.marker_id
        ] = {
            "result": result,
            "last_seen": current_monotonic_time
        }


def get_aruco_state():
    """
    Return JSON-compatible ArUco state, including whether
    each previously detected marker is currently visible.
    """

    current_time = time.monotonic()

    markers = []

    currently_visible_count = 0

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

        last_seen = (
            marker_state["last_seen"]
        )

        age_seconds = max(
            0.0,
            current_time - last_seen
        )

        currently_visible = (
            age_seconds
            <= VISIBILITY_TIMEOUT_SECONDS
        )

        if currently_visible:
            currently_visible_count += 1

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
        "detected": len(markers) > 0,

        "tracked_marker_count":
            len(markers),

        "currently_visible_count":
            currently_visible_count,

        "markers":
            markers
    }


# =========================================================
# Frame status overlay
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


# =========================================================
# Background processing loop
# =========================================================

def processing_loop():

    global latest_jpeg
    global latest_yolo_results
    global latest_fps

    pipeline = create_pipeline()

    # -----------------------------------------------------
    # Create ArUco detector
    # -----------------------------------------------------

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
        f"{CAMERA_WIDTH} x "
        f"{CAMERA_HEIGHT}"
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

        with dai.Device(
            pipeline
        ) as device:

            print(
                "OAK-D Lite connected."
            )

            print(
                "YOLO model loaded onto Myriad X."
            )

            # -------------------------------------------------
            # Obtain RGB calibration from the OAK-D Lite
            # -------------------------------------------------

            calibration = (
                device.readCalibration()
            )

            camera_matrix = np.array(
                calibration.getCameraIntrinsics(
                    dai.CameraBoardSocket.CAM_A,
                    CAMERA_WIDTH,
                    CAMERA_HEIGHT
                ),
                dtype=np.float64
            )

            distortion_coefficients = (
                np.array(
                    calibration
                    .getDistortionCoefficients(
                        dai.CameraBoardSocket.CAM_A
                    ),
                    dtype=np.float64
                )
            )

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

            # -------------------------------------------------
            # Device queues
            # -------------------------------------------------

            rgb_queue = (
                device.getOutputQueue(
                    name="rgb",
                    maxSize=8,
                    blocking=False
                )
            )

            detection_queue = (
                device.getOutputQueue(
                    name="detections",
                    maxSize=8,
                    blocking=False
                )
            )

            # -------------------------------------------------
            # Sequence-number caches
            #
            # The RGB frame and YOLO result from the same
            # original camera image have the same sequence
            # number. Matching them prevents drawing a
            # detection from one frame onto another.
            # -------------------------------------------------

            pending_frames = {}
            pending_detections = {}

            processed_frame_count = 0

            start_time = (
                time.monotonic()
            )

            while not stop_event.is_set():

                # -------------------------------------------------
                # Wait for next camera frame
                # -------------------------------------------------

                rgb_packet = (
                    rgb_queue.get()
                )

                sequence_number = (
                    rgb_packet
                    .getSequenceNum()
                )

                frame = (
                    rgb_packet
                    .getCvFrame()
                )

                pending_frames[
                    sequence_number
                ] = frame

                # -------------------------------------------------
                # Drain any available YOLO result packets
                # -------------------------------------------------

                while True:

                    detection_packet = (
                        detection_queue
                        .tryGet()
                    )

                    if detection_packet is None:
                        break

                    detection_sequence = (
                        detection_packet
                        .getSequenceNum()
                    )

                    pending_detections[
                        detection_sequence
                    ] = (
                        convert_depthai_detections(
                            detection_packet
                        )
                    )

                # -------------------------------------------------
                # Find frames for which BOTH RGB and YOLO output
                # are available.
                # -------------------------------------------------

                common_sequences = sorted(
                    set(
                        pending_frames.keys()
                    )
                    &
                    set(
                        pending_detections.keys()
                    )
                )

                for matched_sequence in (
                    common_sequences
                ):

                    matched_frame = (
                        pending_frames.pop(
                            matched_sequence
                        )
                    )

                    yolo_results = (
                        pending_detections.pop(
                            matched_sequence
                        )
                    )

                    current_time = (
                        time.monotonic()
                    )

                    # ---------------------------------------------
                    # ArUco processing on original 640x480 frame
                    # ---------------------------------------------

                    aruco_results = (
                        process_aruco(
                            matched_frame,
                            aruco_detector,
                            pose_estimator
                        )
                    )

                    # ---------------------------------------------
                    # Track latest ArUco state
                    # ---------------------------------------------

                    with state_lock:

                        update_tracked_markers(
                            aruco_results,
                            current_time
                        )

                    # ---------------------------------------------
                    # Draw YOLO results
                    #
                    # Bounding boxes are transformed out of the
                    # 640x640 letterbox and into 640x480 frame
                    # coordinates.
                    # ---------------------------------------------

                    annotate_yolo(
                        matched_frame,
                        yolo_results
                    )

                    # ---------------------------------------------
                    # FPS
                    # ---------------------------------------------

                    processed_frame_count += 1

                    elapsed = (
                        current_time
                        - start_time
                    )

                    if elapsed > 0:

                        fps = (
                            processed_frame_count
                            / elapsed
                        )

                    else:

                        fps = 0.0

                    # ---------------------------------------------
                    # Status text
                    # ---------------------------------------------

                    annotate_status(
                        matched_frame,
                        fps,
                        len(yolo_results),
                        len(aruco_results)
                    )

                    # ---------------------------------------------
                    # JPEG encoding
                    # ---------------------------------------------

                    success, encoded_frame = (
                        cv2.imencode(
                            ".jpg",
                            matched_frame,
                            [
                                cv2.IMWRITE_JPEG_QUALITY,
                                JPEG_QUALITY
                            ]
                        )
                    )

                    if not success:
                        continue

                    jpeg_bytes = (
                        encoded_frame
                        .tobytes()
                    )

                    # ---------------------------------------------
                    # Publish latest shared state
                    # ---------------------------------------------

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

                # -------------------------------------------------
                # Remove frames/detections that will never match.
                #
                # This prevents slow growth if the NN drops an
                # occasional frame because its input is nonblocking.
                # -------------------------------------------------

                if len(pending_frames) > 30:

                    oldest_sequences = sorted(
                        pending_frames.keys()
                    )[:-20]

                    for old_sequence in (
                        oldest_sequences
                    ):
                        pending_frames.pop(
                            old_sequence,
                            None
                        )

                if len(
                    pending_detections
                ) > 30:

                    oldest_sequences = sorted(
                        pending_detections.keys()
                    )[:-20]

                    for old_sequence in (
                        oldest_sequences
                    ):
                        pending_detections.pop(
                            old_sequence,
                            None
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

        # Avoid repeatedly sending the exact same frame
        # as fast as the Flask thread can execute.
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
# YOLO JSON endpoint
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
# ArUco JSON endpoint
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
# Combined TAIP JSON endpoint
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
                round(fps, 2),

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