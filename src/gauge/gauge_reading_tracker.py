from collections import deque
from datetime import datetime, timezone
import math
import statistics
import time

from src.gauge.gauge_result import GaugeResult


class GaugeReadingTracker:
    """
    Converts YOLO centre/tip detections into a stable
    pressure-gauge reading.

    A valid gauge observation requires:

        - centre detection above its confidence threshold
        - tip detection above its confidence threshold
        - both detections in the same frame
        - optional needle-length plausibility checks

    A confirmed gauge reading requires multiple consecutive
    valid observations.
    """

    def __init__(
        self,
        centre_class="centre",
        tip_class="tip",
        required_consecutive_frames=3,
        centre_min_confidence=0.3,
        tip_min_confidence=0.2,
        visibility_timeout=0.5,
        calibration=None,
        min_needle_length_norm=None,
        max_needle_length_norm=None
    ):
        if required_consecutive_frames < 1:
            raise ValueError(
                "required_consecutive_frames must be at least 1."
            )

        self.centre_class = str(
            centre_class
        )

        self.tip_class = str(
            tip_class
        )

        self.required_consecutive_frames = int(
            required_consecutive_frames
        )

        self.centre_min_confidence = float(
            centre_min_confidence
        )

        self.tip_min_confidence = float(
            tip_min_confidence
        )

        self.visibility_timeout = float(
            visibility_timeout
        )

        self.calibration = calibration

        self.min_needle_length_norm = (
            min_needle_length_norm
        )

        self.max_needle_length_norm = (
            max_needle_length_norm
        )

        self.observations = deque(
            maxlen=self.required_consecutive_frames
        )

        self.consecutive_valid_frames = 0

        self.last_seen_monotonic = None
        self.last_seen_timestamp = None

        self.latest_raw_angle_deg = None
        self.latest_raw_pressure_bar = None
        self.latest_raw_confidence = None

        self.latest_centre_confidence = None
        self.latest_tip_confidence = None

        self.confirmed_result = None

    # =====================================================
    # Main update
    # =====================================================

    def update(
        self,
        yolo_results,
        current_time=None
    ):

        if current_time is None:
            current_time = time.monotonic()

        # -------------------------------------------------
        # Find highest-confidence centre
        # -------------------------------------------------

        centre_result = (
            self._find_best_detection(
                yolo_results,
                self.centre_class,
                self.centre_min_confidence
            )
        )

        # -------------------------------------------------
        # Find highest-confidence tip
        # -------------------------------------------------

        tip_result = (
            self._find_best_detection(
                yolo_results,
                self.tip_class,
                self.tip_min_confidence
            )
        )

        # -------------------------------------------------
        # Both must exist in the same frame
        # -------------------------------------------------

        if (
            centre_result is None
            or tip_result is None
        ):
            self._register_invalid_frame()
            return

        # -------------------------------------------------
        # Convert bounding boxes to point estimates
        # -------------------------------------------------

        centre_x, centre_y = (
            self._bbox_centre(
                centre_result
            )
        )

        tip_x, tip_y = (
            self._bbox_centre(
                tip_result
            )
        )

        # -------------------------------------------------
        # Needle vector
        # -------------------------------------------------

        dx = (
            tip_x
            - centre_x
        )

        # Image coordinates increase downward.
        # Reverse Y so angle uses normal Cartesian geometry.
        dy = (
            centre_y
            - tip_y
        )

        needle_length_norm = (
            math.hypot(
                dx,
                dy
            )
        )

        # -------------------------------------------------
        # Optional geometry checks
        # -------------------------------------------------

        if (
            self.min_needle_length_norm
            is not None
            and needle_length_norm
            < self.min_needle_length_norm
        ):
            self._register_invalid_frame()
            return

        if (
            self.max_needle_length_norm
            is not None
            and needle_length_norm
            > self.max_needle_length_norm
        ):
            self._register_invalid_frame()
            return

        # -------------------------------------------------
        # Needle angle
        #
        # Convention:
        #
        #   0 deg   = right
        #   90 deg  = up
        #   180 deg = left
        #   270 deg = down
        # -------------------------------------------------

        angle_deg = math.degrees(
            math.atan2(
                dy,
                dx
            )
        )

        angle_deg = (
            angle_deg
            + 360.0
        ) % 360.0

        # -------------------------------------------------
        # Detection confidence
        #
        # The centre/tip pair is only as reliable as the
        # weaker of the two detections.
        # -------------------------------------------------

        centre_confidence = float(
            centre_result.confidence
        )

        tip_confidence = float(
            tip_result.confidence
        )

        combined_confidence = min(
            centre_confidence,
            tip_confidence
        )

        pressure_bar = (
            self._pressure_from_angle(
                angle_deg
            )
        )

        timestamp = (
            self._utc_timestamp()
        )

        observation = {
            "timestamp":
                timestamp,

            "angle_deg":
                angle_deg,

            "pressure_bar":
                pressure_bar,

            "centre_x":
                centre_x,

            "centre_y":
                centre_y,

            "tip_x":
                tip_x,

            "tip_y":
                tip_y,

            "confidence":
                combined_confidence,

            "centre_confidence":
                centre_confidence,

            "tip_confidence":
                tip_confidence,

            "needle_length_norm":
                needle_length_norm
        }

        # -------------------------------------------------
        # Consecutive valid observation
        # -------------------------------------------------

        self.observations.append(
            observation
        )

        self.consecutive_valid_frames += 1

        self.last_seen_monotonic = (
            current_time
        )

        self.last_seen_timestamp = (
            timestamp
        )

        self.latest_raw_angle_deg = (
            angle_deg
        )

        self.latest_raw_pressure_bar = (
            pressure_bar
        )

        self.latest_raw_confidence = (
            combined_confidence
        )

        self.latest_centre_confidence = (
            centre_confidence
        )

        self.latest_tip_confidence = (
            tip_confidence
        )

        # -------------------------------------------------
        # Confirm reading
        # -------------------------------------------------

        if (
            self.consecutive_valid_frames
            >= self.required_consecutive_frames
        ):
            self._confirm_reading()

    # =====================================================
    # Detection selection
    # =====================================================

    @staticmethod
    def _find_best_detection(
        yolo_results,
        class_name,
        min_confidence
    ):

        candidates = [
            result
            for result
            in yolo_results
            if (
                result.class_name
                == class_name
                and float(
                    result.confidence
                )
                >= min_confidence
            )
        ]

        if not candidates:
            return None

        return max(
            candidates,
            key=lambda result:
                result.confidence
        )

    # =====================================================
    # Bounding-box centre
    # =====================================================

    @staticmethod
    def _bbox_centre(
        result
    ):

        x = (
            float(
                result.xmin
            )
            + float(
                result.xmax
            )
        ) / 2.0

        y = (
            float(
                result.ymin
            )
            + float(
                result.ymax
            )
        ) / 2.0

        return (
            x,
            y
        )

    # =====================================================
    # Invalid frame
    # =====================================================

    def _register_invalid_frame(
        self
    ):
        """
        Any frame missing a valid centre/tip pair breaks
        the consecutive-frame confirmation sequence.

        The previous confirmed reading is deliberately
        retained as historical state.
        """

        self.consecutive_valid_frames = 0

        self.observations.clear()

    # =====================================================
    # Reading confirmation
    # =====================================================

    def _confirm_reading(
        self
    ):

        observations = list(
            self.observations
        )

        if not observations:
            return

        # -------------------------------------------------
        # Circular angle filtering
        # -------------------------------------------------

        angles = [
            observation[
                "angle_deg"
            ]
            for observation
            in observations
        ]

        filtered_angle = (
            self._circular_median_deg(
                angles
            )
        )

        # -------------------------------------------------
        # Median geometry
        # -------------------------------------------------

        centre_x = statistics.median(
            observation[
                "centre_x"
            ]
            for observation
            in observations
        )

        centre_y = statistics.median(
            observation[
                "centre_y"
            ]
            for observation
            in observations
        )

        tip_x = statistics.median(
            observation[
                "tip_x"
            ]
            for observation
            in observations
        )

        tip_y = statistics.median(
            observation[
                "tip_y"
            ]
            for observation
            in observations
        )

        needle_length_norm = (
            statistics.median(
                observation[
                    "needle_length_norm"
                ]
                for observation
                in observations
            )
        )

        # -------------------------------------------------
        # Mean confidence across confirmation window
        # -------------------------------------------------

        confidence = (
            statistics.mean(
                observation[
                    "confidence"
                ]
                for observation
                in observations
            )
        )

        # -------------------------------------------------
        # Convert filtered angle to pressure
        # -------------------------------------------------

        pressure_bar = (
            self._pressure_from_angle(
                filtered_angle
            )
        )

        self.confirmed_result = (
            GaugeResult.create(
                needle_angle_deg=
                    filtered_angle,

                pressure_bar=
                    pressure_bar,

                centre_x=
                    centre_x,

                centre_y=
                    centre_y,

                tip_x=
                    tip_x,

                tip_y=
                    tip_y,

                confidence=
                    confidence,

                needle_length_norm=
                    needle_length_norm
            )
        )

    # =====================================================
    # Circular filtering
    # =====================================================

    @staticmethod
    def _circular_median_deg(
        angles
    ):

        if not angles:
            raise ValueError(
                "Cannot calculate circular median "
                "of an empty angle list."
            )

        reference = float(
            angles[0]
        )

        offsets = []

        for angle in angles:

            offset = (
                (
                    float(angle)
                    - reference
                    + 180.0
                )
                % 360.0
            ) - 180.0

            offsets.append(
                offset
            )

        median_offset = (
            statistics.median(
                offsets
            )
        )

        return (
            reference
            + median_offset
        ) % 360.0

    # =====================================================
    # Pressure calibration
    # =====================================================

    def _pressure_from_angle(
        self,
        angle_deg
    ):

        if self.calibration is None:
            return None

        return (
            self.calibration
            .pressure_from_angle(
                angle_deg
            )
        )

    # =====================================================
    # Public state
    # =====================================================

    def get_state(
        self,
        current_time=None
    ):

        if current_time is None:
            current_time = time.monotonic()

        # -------------------------------------------------
        # Visibility
        # -------------------------------------------------

        if self.last_seen_monotonic is None:

            age_seconds = None

            currently_visible = False

        else:

            age_seconds = max(
                0.0,
                current_time
                - self.last_seen_monotonic
            )

            currently_visible = (
                age_seconds
                <= self.visibility_timeout
            )

        gauge_confirmed = (
            self.confirmed_result
            is not None
        )

        calibrated = (
            self.calibration
            is not None
        )

        reading_valid = (
            gauge_confirmed
            and currently_visible
            and calibrated
            and self.confirmed_result.pressure_bar
            is not None
        )

        state = {
            "ever_detected":
                self.last_seen_monotonic
                is not None,

            "currently_visible":
                currently_visible,

            "gauge_confirmed":
                gauge_confirmed,

            "reading_valid":
                reading_valid,

            "calibrated":
                calibrated,

            "consecutive_valid_frames":
                self.consecutive_valid_frames,

            "required_consecutive_frames":
                self.required_consecutive_frames,

            "centre_min_confidence":
                self.centre_min_confidence,

            "tip_min_confidence":
                self.tip_min_confidence,

            "latest_centre_confidence":
                (
                    round(
                        self.latest_centre_confidence,
                        3
                    )
                    if self.latest_centre_confidence
                    is not None
                    else None
                ),

            "latest_tip_confidence":
                (
                    round(
                        self.latest_tip_confidence,
                        3
                    )
                    if self.latest_tip_confidence
                    is not None
                    else None
                ),

            "latest_raw_angle_deg":
                (
                    round(
                        self.latest_raw_angle_deg,
                        3
                    )
                    if self.latest_raw_angle_deg
                    is not None
                    else None
                ),

            "latest_raw_pressure_bar":
                (
                    round(
                        self.latest_raw_pressure_bar,
                        3
                    )
                    if self.latest_raw_pressure_bar
                    is not None
                    else None
                ),

            "latest_raw_confidence":
                (
                    round(
                        self.latest_raw_confidence,
                        3
                    )
                    if self.latest_raw_confidence
                    is not None
                    else None
                ),

            "last_seen_timestamp":
                self.last_seen_timestamp,

            "age_seconds":
                (
                    round(
                        age_seconds,
                        3
                    )
                    if age_seconds
                    is not None
                    else None
                )
        }

        # -------------------------------------------------
        # Confirmed result
        # -------------------------------------------------

        if gauge_confirmed:

            confirmed = (
                self.confirmed_result
                .to_dict()
            )

            state.update(
                {
                    "timestamp":
                        confirmed[
                            "timestamp"
                        ],

                    "needle_angle_deg":
                        confirmed[
                            "needle_angle_deg"
                        ],

                    "pressure_bar":
                        confirmed[
                            "pressure_bar"
                        ],

                    "centre":
                        confirmed[
                            "centre"
                        ],

                    "tip":
                        confirmed[
                            "tip"
                        ],

                    "confidence":
                        confirmed[
                            "confidence"
                        ],

                    "needle_length_norm":
                        confirmed[
                            "needle_length_norm"
                        ]
                }
            )

        else:

            state.update(
                {
                    "timestamp":
                        None,

                    "needle_angle_deg":
                        None,

                    "pressure_bar":
                        None,

                    "centre":
                        None,

                    "tip":
                        None,

                    "confidence":
                        None,

                    "needle_length_norm":
                        None
                }
            )

        return state

    # =====================================================
    # Utility
    # =====================================================

    @staticmethod
    def _utc_timestamp():

        return datetime.now(
            timezone.utc
        ).isoformat(
            timespec="milliseconds"
        )