from pathlib import Path
import threading
import time

import cv2
import numpy as np

from flask import (
    Flask,
    Response,
    jsonify
)

from src.camera.oak_vision_pipeline import (
    OakVisionPipeline
)

from src.aruco.aruco_detector import (
    ArucoDetector
)

from src.aruco.pose_estimator import (
    ArucoPoseEstimator
)

from src.aruco.aruco_result import (
    ArucoResult
)

from src.yolo.yolo_config import (
    YoloConfig
)

from src.detection.valve_state_tracker import (
    ValveStateTracker
)

from src.detection.detection_manager import (
    DetectionManager
)

from src.gauge.gauge_calibration import (
    GaugeCalibration
)

from src.gauge.gauge_reading_tracker import (
    GaugeReadingTracker
)

from src.logging_utils.valve_event_logger import (
    ValveEventLogger
)

from src.interface.taip_web_payload import (
    TaipWebPayload
)


class TaipRuntime:
    """
    Production TAIP subsystem runtime.

    Responsibilities:

        - Own the OAK-D Lite perception pipeline.
        - Run YOLO inference on the OAK Myriad X VPU.
        - Run ArUco detection/pose on the Raspberry Pi.
        - Maintain stable valve state.
        - Calculate calibrated gauge pressure.
        - Maintain central detection state.
        - Log meaningful valve events.
        - Provide Web-Vis JSON endpoints.
        - Provide an MJPEG live video stream.
        - Provide a health-check endpoint.
    """

    # =====================================================
    # Construction
    # =====================================================

    def __init__(
        self
    ):

        # -------------------------------------------------
        # Project paths
        # -------------------------------------------------

        self.project_root = (
            Path(__file__)
            .resolve()
            .parents[2]
        )

        self.model_dir = (
            self.project_root
            / "models"
            / "valve_yolov8n"
        )

        self.blob_path = (
            self.model_dir
            / "best_openvino_2022.1_6shave.blob"
        )

        self.config_path = (
            self.model_dir
            / "best.json"
        )

        # -------------------------------------------------
        # Camera
        # -------------------------------------------------

        self.camera_width = 640
        self.camera_height = 480
        self.camera_fps = 15

        self.jpeg_quality = 80

        # -------------------------------------------------
        # ArUco
        # -------------------------------------------------

        self.aruco_dictionary = (
            "DICT_4X4_50"
        )

        self.marker_size_m = 0.200

        self.aruco_visibility_timeout = (
            0.5
        )

        # -------------------------------------------------
        # Valve state
        # -------------------------------------------------

        self.valve_history_size = 5

        self.valve_min_confirmations = 3

        self.valve_min_confidence = 0.50

        self.valve_visibility_timeout = (
            0.5
        )

        self.valve_evidence_reset_seconds = (
            1.0
        )

        # -------------------------------------------------
        # Gauge state
        # -------------------------------------------------

        self.gauge_required_frames = 3

        self.gauge_visibility_timeout = (
            0.5
        )

        self.gauge_centre_min_confidence = (
            0.30
        )

        self.gauge_tip_min_confidence = (
            0.20
        )

        # Leave geometry checks disabled until formal
        # validation provides defensible limits.

        self.gauge_min_needle_length_norm = (
            None
        )

        self.gauge_max_needle_length_norm = (
            None
        )

        # -------------------------------------------------
        # Current experimentally tuned gauge calibration
        # -------------------------------------------------

        self.gauge_calibration = (
            GaugeCalibration(
                calibration_points=[
                    (174.0, 2.0),
                    (158.0, 3.0),
                    (115.0, 4.0)
                ]
            )
        )

        # -------------------------------------------------
        # Logging
        # -------------------------------------------------

        self.valve_log_path = (
            self.project_root
            / "logs"
            / "valve_events.csv"
        )

        self.valve_log_interval_seconds = (
            1.0
        )

        # -------------------------------------------------
        # Flask
        #
        # 0.0.0.0 allows other computers on the LAN to
        # access the TAIP interface.
        # -------------------------------------------------

        self.flask_host = "0.0.0.0"

        self.flask_port = 5000

        self.app = Flask(
            __name__
        )

        # -------------------------------------------------
        # YOLO model config
        # -------------------------------------------------

        self.yolo_config = (
            YoloConfig(
                self.config_path
            )
        )

        if not self.blob_path.exists():

            raise FileNotFoundError(
                "YOLO blob file not found:\n"
                f"{self.blob_path}"
            )

        # -------------------------------------------------
        # Valve tracker
        # -------------------------------------------------

        self.valve_tracker = (
            ValveStateTracker(
                open_class=
                    "valve_open",

                closed_class=
                    "valve_closed",

                history_size=
                    self.valve_history_size,

                min_confirmations=
                    self.valve_min_confirmations,

                min_confidence=
                    self.valve_min_confidence,

                visibility_timeout=
                    self.valve_visibility_timeout,

                evidence_reset_timeout=
                    self.valve_evidence_reset_seconds
            )
        )

        # -------------------------------------------------
        # Gauge tracker
        # -------------------------------------------------

        self.gauge_tracker = (
            GaugeReadingTracker(
                centre_class=
                    "centre",

                tip_class=
                    "tip",

                required_consecutive_frames=
                    self.gauge_required_frames,

                centre_min_confidence=
                    self.gauge_centre_min_confidence,

                tip_min_confidence=
                    self.gauge_tip_min_confidence,

                visibility_timeout=
                    self.gauge_visibility_timeout,

                calibration=
                    self.gauge_calibration,

                min_needle_length_norm=
                    self.gauge_min_needle_length_norm,

                max_needle_length_norm=
                    self.gauge_max_needle_length_norm
            )
        )

        # -------------------------------------------------
        # Central detection manager
        # -------------------------------------------------

        self.detection_manager = (
            DetectionManager(
                valve_tracker=
                    self.valve_tracker,

                gauge_tracker=
                    self.gauge_tracker,

                aruco_visibility_timeout=
                    self.aruco_visibility_timeout
            )
        )

        # -------------------------------------------------
        # Event logger
        # -------------------------------------------------

        self.valve_event_logger = (
            ValveEventLogger(
                file_path=
                    self.valve_log_path,

                observation_interval_seconds=
                    self.valve_log_interval_seconds
            )
        )

        # -------------------------------------------------
        # Runtime state
        # -------------------------------------------------

        self.state_lock = (
            threading.Lock()
        )

        self.latest_jpeg = None

        self.latest_fps = 0.0

        self.last_frame_monotonic = (
            None
        )

        self.processing_error = None

        self.stop_event = (
            threading.Event()
        )

        self.processing_thread = None

        # -------------------------------------------------
        # Register Flask routes
        # -------------------------------------------------

        self._register_routes()

    # =====================================================
    # Flask configuration
    # =====================================================

    def _register_routes(
        self
    ):

        # -------------------------------------------------
        # Integration-friendly HTTP headers
        #
        # CORS is deliberately permissive because these are
        # currently read-only interfaces intended for LAN
        # integration and development.
        # -------------------------------------------------

        @self.app.after_request
        def add_response_headers(
            response
        ):

            response.headers[
                "Access-Control-Allow-Origin"
            ] = "*"

            response.headers[
                "Access-Control-Allow-Methods"
            ] = "GET, OPTIONS"

            response.headers[
                "Access-Control-Allow-Headers"
            ] = "Content-Type"

            response.headers[
                "Cache-Control"
            ] = "no-store"

            return response

        # -------------------------------------------------
        # Main integration page
        # -------------------------------------------------

        @self.app.route("/")
        def index():

            return """
            <!DOCTYPE html>

            <html>

            <head>
                <title>TAIP Runtime</title>

                <meta
                    name="viewport"
                    content="width=device-width, initial-scale=1"
                >
            </head>

            <body>

                <h1>
                    TAIP Runtime
                </h1>

                <p>
                    Target Acquisition and Image Processing
                    subsystem is running.
                </p>

                <img
                    src="/video_feed"
                    style="max-width: 100%;"
                >

                <h2>
                    Web-Vis Interface
                </h2>

                <p>
                    <a href="/api/health">
                        TAIP Health
                    </a>
                </p>

                <p>
                    <a href="/api/taip">
                        TAIP Web-Vis JSON
                    </a>
                </p>

                <h2>
                    Diagnostic Interfaces
                </h2>

                <p>
                    <a href="/api/valve">
                        Valve State
                    </a>
                </p>

                <p>
                    <a href="/api/gauge">
                        Gauge State
                    </a>
                </p>

                <p>
                    <a href="/api/aruco/markers">
                        ArUco State
                    </a>
                </p>

                <p>
                    <a href="/api/yolo/detections">
                        Raw YOLO Detections
                    </a>
                </p>

            </body>

            </html>
            """

        # -------------------------------------------------
        # Video stream
        # -------------------------------------------------

        @self.app.route(
            "/video_feed"
        )
        def video_feed():

            return Response(
                self._generate_mjpeg(),

                mimetype=(
                    "multipart/x-mixed-replace; "
                    "boundary=frame"
                )
            )

        # -------------------------------------------------
        # Health endpoint
        # -------------------------------------------------

        @self.app.route(
            "/api/health"
        )
        def api_health():

            return jsonify(
                self._get_health_state()
            )

        # -------------------------------------------------
        # Official Web-Vis endpoint
        # -------------------------------------------------

        @self.app.route(
            "/api/taip"
        )
        def api_taip():

            with self.state_lock:

                fps = (
                    self.latest_fps
                )

            internal_state = (
                self.detection_manager
                .get_state()
            )

            health = (
                self._get_health_state()
            )

            payload = (
                TaipWebPayload.create(
                    detection_state=
                        internal_state,

                    fps=
                        fps,

                    system_status=
                        health[
                            "status"
                        ]
                )
            )

            return jsonify(
                payload
            )

        # -------------------------------------------------
        # Diagnostic valve endpoint
        # -------------------------------------------------

        @self.app.route(
            "/api/valve"
        )
        def api_valve():

            return jsonify(
                self.detection_manager
                .get_valve_state()
            )

        # -------------------------------------------------
        # Diagnostic gauge endpoint
        # -------------------------------------------------

        @self.app.route(
            "/api/gauge"
        )
        def api_gauge():

            return jsonify(
                self.detection_manager
                .get_gauge_state()
            )

        # -------------------------------------------------
        # Diagnostic ArUco endpoint
        # -------------------------------------------------

        @self.app.route(
            "/api/aruco/markers"
        )
        def api_aruco():

            return jsonify(
                self.detection_manager
                .get_aruco_state()
            )

        # -------------------------------------------------
        # Diagnostic raw YOLO endpoint
        # -------------------------------------------------

        @self.app.route(
            "/api/yolo/detections"
        )
        def api_yolo():

            return jsonify(
                self.detection_manager
                .get_yolo_state()
            )

    # =====================================================
    # Health state
    # =====================================================

    def _get_health_state(
        self
    ):

        with self.state_lock:

            has_frame = (
                self.latest_jpeg
                is not None
            )

            fps = (
                self.latest_fps
            )

            last_frame_time = (
                self.last_frame_monotonic
            )

            processing_error = (
                self.processing_error
            )

        if last_frame_time is None:

            frame_age_seconds = None

        else:

            frame_age_seconds = max(
                0.0,
                time.monotonic()
                - last_frame_time
            )

        # -------------------------------------------------
        # Determine subsystem health
        # -------------------------------------------------

        if processing_error is not None:

            status = "error"

        elif not has_frame:

            status = "starting"

        elif (
            frame_age_seconds
            is not None
            and frame_age_seconds > 2.0
        ):

            status = "stale"

        else:

            status = "ok"

        camera_active = (
            has_frame
            and status == "ok"
        )

        return {
            "service":
                "TAIP",

            "status":
                status,

            "camera_active":
                camera_active,

            "fps":
                round(
                    float(fps),
                    2
                ),

            "last_frame_age_seconds":
                (
                    round(
                        frame_age_seconds,
                        3
                    )
                    if frame_age_seconds
                    is not None
                    else None
                )
        }

    # =====================================================
    # ArUco processing
    # =====================================================

    def _process_aruco(
        self,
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

        if (
            ids is None
            or len(ids) == 0
        ):

            return results

        # -------------------------------------------------
        # Draw marker outlines / IDs
        # -------------------------------------------------

        annotated = (
            aruco_detector.annotate(
                frame,
                corners,
                ids
            )
        )

        if annotated is not None:

            frame[:] = (
                annotated
            )

        # -------------------------------------------------
        # Pose estimation
        # -------------------------------------------------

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

            rvec = (
                pose["rvec"]
            )

            tvec = (
                pose["tvec"]
            )

            x_m = float(
                tvec[0][0]
            )

            y_m = float(
                tvec[1][0]
            )

            z_m = float(
                tvec[2][0]
            )

            result = (
                ArucoResult.create(
                    marker_id=
                        marker_id,

                    x_m=
                        x_m,

                    y_m=
                        y_m,

                    z_m=
                        z_m
                )
            )

            results.append(
                result
            )

            # ---------------------------------------------
            # Pose axes
            # ---------------------------------------------

            cv2.drawFrameAxes(
                frame,
                pose_estimator.camera_matrix,
                pose_estimator.distortion_coefficients,
                rvec,
                tvec,
                self.marker_size_m
                * 0.5
            )

            # ---------------------------------------------
            # Pose text
            # ---------------------------------------------

            marker_points = (
                np.array(
                    marker_corners,
                    dtype=np.float32
                )
                .reshape(
                    4,
                    2
                )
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

    # =====================================================
    # YOLO annotation
    # =====================================================

    def _annotate_yolo(
        self,
        frame,
        yolo_results,
        vision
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
                vision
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

    # =====================================================
    # Status annotation
    # =====================================================

    def _annotate_status(
        self,
        frame,
        fps,
        yolo_count,
        aruco_count,
        valve_state,
        gauge_state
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

        # -------------------------------------------------
        # Valve
        # -------------------------------------------------

        if valve_state[
            "state_confirmed"
        ]:

            valve_text = (
                f"Valve: "
                f"{valve_state['state'].upper()} "
                f"("
                f"{valve_state['support_count']}/"
                f"{valve_state['required_confirmations']}"
                f")"
            )

            if not valve_state[
                "currently_visible"
            ]:

                valve_text += (
                    " - not visible"
                )

        elif valve_state[
            "currently_visible"
        ]:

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
            0.55,
            (255, 255, 255),
            2
        )

        # -------------------------------------------------
        # Gauge
        # -------------------------------------------------

        if gauge_state[
            "gauge_confirmed"
        ]:

            if gauge_state[
                "reading_valid"
            ]:

                gauge_text = (
                    f"Gauge: "
                    f"{gauge_state['pressure_bar']:.2f} bar "
                    f"| "
                    f"{gauge_state['needle_angle_deg']:.1f} deg"
                )

            else:

                gauge_text = (
                    "Gauge detected - "
                    "reading unavailable"
                )

        elif gauge_state[
            "currently_visible"
        ]:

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

    # =====================================================
    # Main perception loop
    # =====================================================

    def _processing_loop(
        self
    ):

        aruco_detector = (
            ArucoDetector(
                self.aruco_dictionary
            )
        )

        print()

        print(
            "Starting TAIP runtime"
        )

        print(
            "------------------------------------------"
        )

        print(
            f"Camera: "
            f"{self.camera_width} x "
            f"{self.camera_height} @ "
            f"{self.camera_fps} FPS"
        )

        print(
            f"YOLO input: "
            f"{self.yolo_config.input_width} x "
            f"{self.yolo_config.input_height}"
        )

        print(
            f"YOLO labels: "
            f"{self.yolo_config.labels}"
        )

        print(
            f"Gauge calibration: "
            f"{self.gauge_calibration.get_info()}"
        )

        print(
            "------------------------------------------"
        )

        print()

        try:

            with OakVisionPipeline(
                blob_path=
                    self.blob_path,

                yolo_config=
                    self.yolo_config,

                camera_width=
                    self.camera_width,

                camera_height=
                    self.camera_height,

                camera_fps=
                    self.camera_fps
            ) as vision:

                print(
                    "OAK-D Lite connected."
                )

                (
                    camera_matrix,
                    distortion_coefficients
                ) = (
                    vision
                    .get_rgb_calibration()
                )

                pose_estimator = (
                    ArucoPoseEstimator(
                        camera_matrix=
                            camera_matrix,

                        distortion_coefficients=
                            distortion_coefficients,

                        marker_size_m=
                            self.marker_size_m
                    )
                )

                print(
                    "ArUco pose estimator ready."
                )

                print(
                    "TAIP detection manager ready."
                )

                print()

                frame_counter = 0

                start_time = (
                    time.monotonic()
                )

                while not self.stop_event.is_set():

                    (
                        frame,
                        yolo_results,
                        _sequence_number
                    ) = (
                        vision
                        .get_frame_and_detections()
                    )

                    current_time = (
                        time.monotonic()
                    )

                    # -------------------------------------
                    # ArUco
                    # -------------------------------------

                    aruco_results = (
                        self._process_aruco(
                            frame,
                            aruco_detector,
                            pose_estimator
                        )
                    )

                    # -------------------------------------
                    # Update central state
                    # -------------------------------------

                    self.detection_manager.update(
                        yolo_results=
                            yolo_results,

                        aruco_results=
                            aruco_results,

                        current_time=
                            current_time
                    )

                    valve_state = (
                        self.detection_manager
                        .get_valve_state(
                            current_time
                        )
                    )

                    gauge_state = (
                        self.detection_manager
                        .get_gauge_state(
                            current_time
                        )
                    )

                    # -------------------------------------
                    # Event logging
                    # -------------------------------------

                    self.valve_event_logger.update(
                        valve_state=
                            valve_state,

                        current_time=
                            current_time
                    )

                    # -------------------------------------
                    # Video annotation
                    # -------------------------------------

                    self._annotate_yolo(
                        frame,
                        yolo_results,
                        vision
                    )

                    # -------------------------------------
                    # FPS
                    # -------------------------------------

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

                    self._annotate_status(
                        frame=
                            frame,

                        fps=
                            fps,

                        yolo_count=
                            len(
                                yolo_results
                            ),

                        aruco_count=
                            len(
                                aruco_results
                            ),

                        valve_state=
                            valve_state,

                        gauge_state=
                            gauge_state
                    )

                    # -------------------------------------
                    # Browser image
                    # -------------------------------------

                    success, encoded = (
                        cv2.imencode(
                            ".jpg",
                            frame,
                            [
                                cv2.IMWRITE_JPEG_QUALITY,
                                self.jpeg_quality
                            ]
                        )
                    )

                    if not success:
                        continue

                    jpeg_bytes = (
                        encoded.tobytes()
                    )

                    # -------------------------------------
                    # Publish runtime state
                    # -------------------------------------

                    with self.state_lock:

                        self.latest_jpeg = (
                            jpeg_bytes
                        )

                        self.latest_fps = (
                            fps
                        )

                        self.last_frame_monotonic = (
                            current_time
                        )

                        self.processing_error = (
                            None
                        )

        except Exception as error:

            with self.state_lock:

                self.processing_error = (
                    repr(error)
                )

            print()

            print(
                "TAIP processing failed:"
            )

            print(
                repr(error)
            )

    # =====================================================
    # MJPEG
    # =====================================================

    def _generate_mjpeg(
        self
    ):

        while not self.stop_event.is_set():

            with self.state_lock:

                jpeg = (
                    self.latest_jpeg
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

            time.sleep(
                0.005
            )

    # =====================================================
    # Lifecycle
    # =====================================================

    def start_processing(
        self
    ):

        if (
            self.processing_thread
            is not None
            and self.processing_thread.is_alive()
        ):
            return

        self.stop_event.clear()

        self.processing_thread = (
            threading.Thread(
                target=
                    self._processing_loop,

                daemon=True,

                name=
                    "TAIP-Processing"
            )
        )

        self.processing_thread.start()

    def stop(
        self
    ):

        self.stop_event.set()

    def run(
        self
    ):

        self.start_processing()

        print(
            f"TAIP API listening on "
            f"http://{self.flask_host}:"
            f"{self.flask_port}"
        )

        print()

        try:

            self.app.run(
                host=
                    self.flask_host,

                port=
                    self.flask_port,

                debug=False,

                threaded=True,

                use_reloader=False
            )

        finally:

            self.stop()