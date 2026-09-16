from pathlib import Path
import time

import depthai as dai

from src.yolo.yolo_config import YoloConfig
from src.yolo.yolo_result import YoloResult


# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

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


# ---------------------------------------------------------
# Load YOLO configuration
# ---------------------------------------------------------

yolo_config = YoloConfig(
    CONFIG_PATH
)


# ---------------------------------------------------------
# Validate model
# ---------------------------------------------------------

if not BLOB_PATH.exists():
    raise FileNotFoundError(
        f"YOLO blob file not found:\n{BLOB_PATH}"
    )


# ---------------------------------------------------------
# Create DepthAI pipeline
# ---------------------------------------------------------

pipeline = dai.Pipeline()


# ---------------------------------------------------------
# RGB camera
# ---------------------------------------------------------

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

camera.setInterleaved(
    False
)

camera.setColorOrder(
    dai.ColorCameraProperties
    .ColorOrder
    .BGR
)

camera.setFps(
    15
)


# ---------------------------------------------------------
# YOLO detection network
# ---------------------------------------------------------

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


# YOLOv8 is anchor-free.
# Only configure anchors if values exist.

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


# ---------------------------------------------------------
# Output streams
# ---------------------------------------------------------

rgb_out = pipeline.create(
    dai.node.XLinkOut
)

rgb_out.setStreamName(
    "rgb"
)


detections_out = pipeline.create(
    dai.node.XLinkOut
)

detections_out.setStreamName(
    "detections"
)


# ---------------------------------------------------------
# Pipeline links
# ---------------------------------------------------------

camera.preview.link(
    yolo.input
)

yolo.passthrough.link(
    rgb_out.input
)

yolo.out.link(
    detections_out.input
)


# ---------------------------------------------------------
# Startup information
# ---------------------------------------------------------

print()
print("Starting OAK-D Lite YOLO test")
print("--------------------------------------")

print(
    f"Model:       {BLOB_PATH.name}"
)

print(
    f"Input size:  "
    f"{yolo_config.input_width} x "
    f"{yolo_config.input_height}"
)

print(
    f"Classes:     "
    f"{yolo_config.num_classes}"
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


# ---------------------------------------------------------
# Run pipeline
# ---------------------------------------------------------

try:

    with dai.Device(
        pipeline
    ) as device:

        print(
            "OAK-D Lite connected."
        )

        print(
            "YOLO model loaded onto device."
        )

        print(
            "Press Ctrl+C to stop."
        )

        print()

        rgb_queue = (
            device.getOutputQueue(
                name="rgb",
                maxSize=4,
                blocking=False
            )
        )

        detection_queue = (
            device.getOutputQueue(
                name="detections",
                maxSize=4,
                blocking=False
            )
        )

        frame_counter = 0
        detection_counter = 0

        start_time = time.monotonic()

        while True:

            # -------------------------------------------------
            # Receive image packet
            # -------------------------------------------------

            rgb_packet = rgb_queue.get()

            frame_counter += 1


            # -------------------------------------------------
            # Receive YOLO detections
            # -------------------------------------------------

            detection_packet = (
                detection_queue.tryGet()
            )

            if detection_packet is None:
                continue


            # -------------------------------------------------
            # Convert DepthAI detections into YoloResult objects
            # -------------------------------------------------

            results = []

            for detection in (
                detection_packet.detections
            ):

                class_name = (
                    yolo_config.get_label(
                        detection.label
                    )
                )

                result = YoloResult.create(
                    class_id=detection.label,

                    class_name=class_name,

                    confidence=(
                        detection.confidence
                    ),

                    xmin=detection.xmin,
                    ymin=detection.ymin,
                    xmax=detection.xmax,
                    ymax=detection.ymax
                )

                results.append(
                    result
                )


            # -------------------------------------------------
            # Print detections
            # -------------------------------------------------

            for result in results:

                detection_counter += 1

                print(
                    "Detection | "
                    f"class={result.class_name:<15} "
                    f"confidence={result.confidence:.3f} "
                    f"bbox_norm=("
                    f"{result.xmin:.3f}, "
                    f"{result.ymin:.3f}, "
                    f"{result.xmax:.3f}, "
                    f"{result.ymax:.3f}"
                    f")"
                )


            # -------------------------------------------------
            # Periodic statistics
            # -------------------------------------------------

            elapsed = (
                time.monotonic()
                - start_time
            )

            if (
                frame_counter % 150 == 0
                and elapsed > 0
            ):

                fps = (
                    frame_counter
                    / elapsed
                )

                print()
                print(
                    f"Frames processed: "
                    f"{frame_counter}"
                )

                print(
                    f"Detections: "
                    f"{detection_counter}"
                )

                print(
                    f"Approx. FPS: "
                    f"{fps:.1f}"
                )

                print()


except KeyboardInterrupt:

    print()
    print(
        "YOLO hardware test stopped "
        "by user."
    )


print(
    "Test finished."
)