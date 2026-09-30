from threading import RLock
import time


class DetectionManager:
    """
    Central state manager for TAIP perception results.

    Responsibilities:
        - Store latest raw YOLO detections.
        - Maintain stable valve state.
        - Maintain confirmed gauge state.
        - Track ArUco markers.
        - Manage visibility state.
        - Produce JSON-compatible TAIP output.
    """

    def __init__(
        self,
        valve_tracker,
        gauge_tracker=None,
        aruco_visibility_timeout=0.5
    ):
        self.valve_tracker = (
            valve_tracker
        )

        self.gauge_tracker = (
            gauge_tracker
        )

        self.aruco_visibility_timeout = float(
            aruco_visibility_timeout
        )

        self.latest_yolo_results = []

        self.tracked_markers = {}

        self.lock = RLock()

    # =====================================================
    # Update
    # =====================================================

    def update(
        self,
        yolo_results,
        aruco_results,
        current_time=None
    ):

        if current_time is None:

            current_time = (
                time.monotonic()
            )

        with self.lock:

            self.latest_yolo_results = list(
                yolo_results
            )

            # ---------------------------------------------
            # Valve tracking
            # ---------------------------------------------

            self.valve_tracker.update(
                yolo_results,
                current_time
            )

            # ---------------------------------------------
            # Gauge tracking
            # ---------------------------------------------

            if self.gauge_tracker is not None:

                self.gauge_tracker.update(
                    yolo_results,
                    current_time
                )

            # ---------------------------------------------
            # ArUco tracking
            # ---------------------------------------------

            for result in aruco_results:

                self.tracked_markers[
                    result.marker_id
                ] = {
                    "result":
                        result,

                    "last_seen":
                        current_time
                }

    # =====================================================
    # YOLO state
    # =====================================================

    def get_yolo_state(
        self
    ):

        with self.lock:

            detections = [
                result.to_dict()
                for result
                in self.latest_yolo_results
            ]

            return {
                "detected":
                    len(detections) > 0,

                "detection_count":
                    len(detections),

                "detections":
                    detections
            }

    # =====================================================
    # Valve state
    # =====================================================

    def get_valve_state(
        self,
        current_time=None
    ):

        if current_time is None:

            current_time = (
                time.monotonic()
            )

        with self.lock:

            return (
                self.valve_tracker
                .get_state(
                    current_time
                )
            )

    # =====================================================
    # Gauge state
    # =====================================================

    def get_gauge_state(
        self,
        current_time=None
    ):

        if current_time is None:

            current_time = (
                time.monotonic()
            )

        with self.lock:

            if self.gauge_tracker is None:

                return {
                    "available": False,
                    "currently_visible": False,
                    "reading_valid": False,
                    "pressure_bar": None
                }

            return (
                self.gauge_tracker
                .get_state(
                    current_time
                )
            )

    # =====================================================
    # ArUco state
    # =====================================================

    def get_aruco_state(
        self,
        current_time=None
    ):

        if current_time is None:

            current_time = (
                time.monotonic()
            )

        with self.lock:

            markers = []

            visible_count = 0

            for marker_id in sorted(
                self.tracked_markers.keys()
            ):

                marker_state = (
                    self.tracked_markers[
                        marker_id
                    ]
                )

                result = (
                    marker_state[
                        "result"
                    ]
                )

                age_seconds = max(
                    0.0,
                    current_time
                    - marker_state[
                        "last_seen"
                    ]
                )

                currently_visible = (
                    age_seconds
                    <= self.aruco_visibility_timeout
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

    # =====================================================
    # Combined TAIP state
    # =====================================================

    def get_state(
        self,
        fps=None,
        current_time=None
    ):

        if current_time is None:

            current_time = (
                time.monotonic()
            )

        with self.lock:

            state = {
                "valve":
                    self.get_valve_state(
                        current_time
                    ),

                "gauge":
                    self.get_gauge_state(
                        current_time
                    ),

                "aruco":
                    self.get_aruco_state(
                        current_time
                    ),

                "yolo":
                    self.get_yolo_state()
            }

            if fps is not None:

                state["system"] = {
                    "fps":
                        round(
                            float(fps),
                            2
                        )
                }

            return state