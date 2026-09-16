from pathlib import Path
import threading
import time

import cv2
import depthai as dai
from flask import Flask, Response, jsonify

from src.yolo.yolo_config import YoloConfig
from src.yolo.yolo_result import YoloResult


# =========================================================
# Paths
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "models" / "valve_yolov8n"

BLOB_PATH = MODEL_DIR / "best_openvino_2022.1_6shave.blob"
CONFIG_PATH = MODEL_DIR / "best.json"


# =========================================================
# General configuration
# =========================================================

CAMERA_FPS = 15

JPEG_QUALITY = 80

FLASK_HOST = "127.0.0.1"
FLASK_PORT = 5000


# =========================================================
# Load YOLO configuration
# =========================================================

yolo_config = YoloConfig(CONFIG_PATH)


# =========================================================
# Validate model path
# =========================================================

if not BLOB_PATH.exists():
    raise FileNotFoundError(
        f"YOLO blob file not found:\n{BLOB_PATH}"
    )


# =========================================================
# Shared state
# =========================================================

state_lock = threading.Lock()

latest_jpeg = None
latest_results = []

processing_running = True


# =========================================================
# Flask application
# =========================================================

app = Flask(__name__)


# =========================================================
# DepthAI pipeline creation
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

    camera.setPreviewSize(
        yolo_config.input_width,
        yolo_config.input_height
    )

    camera.setInterleaved(False)

    camera.setColorOrder(
        dai.ColorCameraProperties
        .ColorOrder
        .BGR
    )

    camera.setFps(
        CAMERA_FPS
    )

    # -----------------------------------------------------
    # YOLO detection network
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

    yolo.input.setBlocking(
        False
    )

    # -----------------------------------------------------
    # Output streams
    # -----------------------------------------------------

    rgb_out = pipeline.create(
        dai.node.XLinkOut
    )

    rgb_out.setStreamName(
        "rgb"
    )

    detection_out = pipeline.create(
        dai.node.XLinkOut
    )

    detection_out.setStreamName(
        "detections"
    )

    # -----------------------------------------------------
    # Links
    # -----------------------------------------------------

    camera.preview.link(
        yolo.input
    )

    yolo.passthrough.link(
        rgb_out.input
    )

    yolo.out.link(
        detection_out.input
    )

    return pipeline


# =========================================================
# Drawing helper
# =========================================================

def annotate_frame(frame, results, fps):

    frame_height, frame_width = frame.shape[:2]

    for result in results:

        xmin, ymin, xmax, ymax = result.pixel_bbox(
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
            (xmin, max(20, ymin - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

    # -----------------------------------------------------
    # Status overlay
    # -----------------------------------------------------

    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Detections: {len(results)}",
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    return frame


# =========================================================
# Background processing loop
# =========================================================

def processing_loop():

    global latest_jpeg
    global latest_results
    global processing_running

    pipeline = create_pipeline()

    print()
    print("Starting YOLO processing thread")
    print("--------------------------------------")
    print(f"Model:       {BLOB_PATH.name}")
    print(
        f"Input size:  "
        f"{yolo_config.input_width} x "
        f"{yolo_config.input_height}"
    )
    print(
        f"Labels:      "
        f"{yolo_config.labels}"
    )
    print(
        f"Confidence:  "
        f"{yolo_config.confidence_threshold}"
    )
    print(
        f"IoU:         "
        f"{yolo_config.iou_threshold}"
    )
    print("--------------------------------------")
    print()

    with dai.Device(pipeline) as device:

        print("OAK-D Lite connected.")
        print("YOLO model loaded onto device.")
        print()

        rgb_queue = device.getOutputQueue(
            name="rgb",
            maxSize=4,
            blocking=False
        )

        detection_queue = device.getOutputQueue(
            name="detections",
            maxSize=4,
            blocking=False
        )

        frame_counter = 0
        start_time = time.monotonic()

        while processing_running:

            # -------------------------------------------------
            # Get RGB image
            # -------------------------------------------------

            rgb_packet = rgb_queue.get()

            frame = rgb_packet.getCvFrame()

            # -------------------------------------------------
            # Get YOLO detections
            # -------------------------------------------------

            detection_packet = detection_queue.get()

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

                results.append(result)

            # -------------------------------------------------
            # FPS calculation
            # -------------------------------------------------

            frame_counter += 1

            elapsed = (
                time.monotonic()
                - start_time
            )

            if elapsed > 0:
                fps = frame_counter / elapsed
            else:
                fps = 0.0

            # -------------------------------------------------
            # Annotate
            # -------------------------------------------------

            annotated_frame = annotate_frame(
                frame,
                results,
                fps
            )

            # -------------------------------------------------
            # JPEG encode
            # -------------------------------------------------

            success, encoded_frame = cv2.imencode(
                ".jpg",
                annotated_frame,
                [
                    cv2.IMWRITE_JPEG_QUALITY,
                    JPEG_QUALITY
                ]
            )

            if not success:
                continue

            jpeg_bytes = encoded_frame.tobytes()

            # -------------------------------------------------
            # Update shared state
            # -------------------------------------------------

            with state_lock:

                latest_jpeg = jpeg_bytes
                latest_results = results


# =========================================================
# Web page
# =========================================================

@app.route("/")
def index():

    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>TAIP YOLO Test</title>
    </head>

    <body>

        <h1>OAK-D Lite YOLOv8n Detection</h1>

        <p>
            YOLO inference is running on the OAK-D Lite.
        </p>

        <img
            src="/video_feed"
            style="max-width: 100%;"
        >

        <p>
            <a href="/api/yolo/detections">
                View latest detections as JSON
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
            time.sleep(0.01)
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + jpeg
            + b"\r\n"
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
# JSON detection API
# =========================================================

@app.route("/api/yolo/detections")
def yolo_detections():

    with state_lock:

        results = [
            result.to_dict()
            for result in latest_results
        ]

    return jsonify(
        {
            "detected": len(results) > 0,
            "detection_count": len(results),
            "detections": results
        }
    )


# =========================================================
# Main
# =========================================================

if __name__ == "__main__":

    processing_thread = threading.Thread(
        target=processing_loop,
        daemon=True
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
            "Stopping YOLO web stream..."
        )

    finally:

        processing_running = False