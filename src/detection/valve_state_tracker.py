from collections import deque
from datetime import datetime, timezone
import time


class ValveStateTracker:
    """
    Converts frame-by-frame YOLO valve detections into a
    stable subsystem-level OPEN/CLOSED state.

    A valve state is confirmed only after the same state has
    been detected for the required number of consecutive
    valid frames.

    Missing detections or a conflicting valve state reset
    the current confirmation sequence.

    The previously confirmed state is deliberately retained
    when this happens.
    """

    OPEN_STATE = "open"
    CLOSED_STATE = "closed"

    def __init__(
        self,
        open_class="valve_open",
        closed_class="valve_closed",
        history_size=5,
        min_confirmations=3,
        min_confidence=0.5,
        visibility_timeout=0.5,
        evidence_reset_timeout=1.0
    ):
        if history_size < 1:
            raise ValueError(
                "history_size must be at least 1."
            )

        if (
            min_confirmations < 1
            or min_confirmations > history_size
        ):
            raise ValueError(
                "min_confirmations must be between "
                "1 and history_size."
            )

        self.open_class = str(
            open_class
        )

        self.closed_class = str(
            closed_class
        )

        self.history_size = int(
            history_size
        )

        self.min_confirmations = int(
            min_confirmations
        )

        self.min_confidence = float(
            min_confidence
        )

        self.visibility_timeout = float(
            visibility_timeout
        )

        self.evidence_reset_timeout = float(
            evidence_reset_timeout
        )

        self.history = deque(
            maxlen=self.history_size
        )

        self.confirmed_state = None
        self.confirmed_timestamp = None
        self.confirmed_confidence = None

        self.latest_raw_state = None
        self.latest_raw_confidence = None

        self.last_seen_monotonic = None
        self.last_seen_timestamp = None

    # =====================================================
    # Update
    # =====================================================

    def update(
        self,
        yolo_results,
        current_time=None
    ):
        """
        Process the latest frame of YOLO detections.

        The highest-confidence valid valve detection is used.

        The same valve state must then occur in consecutive
        valid frames before it becomes confirmed.
        """

        if current_time is None:
            current_time = time.monotonic()

        candidate = self._find_best_candidate(
            yolo_results
        )

        # -------------------------------------------------
        # No valve detected in this frame.
        #
        # Break the consecutive confirmation chain, but
        # retain any previously confirmed subsystem state.
        # -------------------------------------------------

        if candidate is None:

            self.history.clear()

            self.latest_raw_state = None
            self.latest_raw_confidence = None

            return

        state, result = candidate

        # -------------------------------------------------
        # If there has been a long gap since the previous
        # detection, discard any partial evidence.
        # -------------------------------------------------

        if self.last_seen_monotonic is not None:

            gap = (
                current_time
                - self.last_seen_monotonic
            )

            if (
                gap
                > self.evidence_reset_timeout
            ):
                self.history.clear()

        # -------------------------------------------------
        # Consecutive-state requirement
        #
        # If the new detection disagrees with the current
        # evidence sequence, start a new sequence using the
        # new state.
        # -------------------------------------------------

        if self.history:

            previous_state = (
                self.history[-1]["state"]
            )

            if state != previous_state:

                self.history.clear()

        # -------------------------------------------------
        # Record current observation
        # -------------------------------------------------

        self.last_seen_monotonic = (
            current_time
        )

        self.last_seen_timestamp = (
            getattr(
                result,
                "timestamp",
                self._utc_timestamp()
            )
        )

        self.latest_raw_state = (
            state
        )

        self.latest_raw_confidence = float(
            result.confidence
        )

        self.history.append(
            {
                "state":
                    state,

                "confidence":
                    float(
                        result.confidence
                    )
            }
        )

        # -------------------------------------------------
        # Check whether the current consecutive sequence is
        # long enough to confirm the valve state.
        # -------------------------------------------------

        self._evaluate_confirmation()

    # =====================================================
    # Candidate selection
    # =====================================================

    def _find_best_candidate(
        self,
        yolo_results
    ):
        candidates = []

        for result in yolo_results:

            confidence = float(
                result.confidence
            )

            if (
                confidence
                < self.min_confidence
            ):
                continue

            if (
                result.class_name
                == self.open_class
            ):

                state = (
                    self.OPEN_STATE
                )

            elif (
                result.class_name
                == self.closed_class
            ):

                state = (
                    self.CLOSED_STATE
                )

            else:
                continue

            candidates.append(
                (
                    state,
                    result
                )
            )

        if not candidates:
            return None

        return max(
            candidates,
            key=lambda candidate:
                candidate[1].confidence
        )

    # =====================================================
    # Consecutive confirmation
    # =====================================================

    def _evaluate_confirmation(
        self
    ):
        if not self.history:
            return

        current_state = (
            self.history[-1]["state"]
        )

        # Because the history is cleared whenever the state
        # changes, every entry currently in the history
        # should support the same state.

        consecutive_count = (
            len(self.history)
        )

        if (
            consecutive_count
            < self.min_confirmations
        ):
            return

        confidence_values = [
            observation["confidence"]
            for observation
            in self.history
        ]

        average_confidence = (
            sum(confidence_values)
            / len(confidence_values)
        )

        # -------------------------------------------------
        # Only change the confirmation timestamp when the
        # actual confirmed valve state changes.
        # -------------------------------------------------

        if (
            current_state
            != self.confirmed_state
        ):

            self.confirmed_state = (
                current_state
            )

            self.confirmed_timestamp = (
                self.last_seen_timestamp
            )

        # Keep confidence updated as new consecutive
        # supporting observations arrive.

        self.confirmed_confidence = (
            average_confidence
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

        # -------------------------------------------------
        # Current consecutive support
        # -------------------------------------------------

        if self.history:

            support_count = (
                len(self.history)
            )

        else:

            support_count = 0

        return {
            "ever_detected":
                self.last_seen_monotonic
                is not None,

            "currently_visible":
                currently_visible,

            "state":
                self.confirmed_state,

            "state_confirmed":
                self.confirmed_state
                is not None,

            "state_confidence":
                (
                    round(
                        self.confirmed_confidence,
                        3
                    )
                    if (
                        self.confirmed_confidence
                        is not None
                    )
                    else None
                ),

            "support_count":
                support_count,

            "required_confirmations":
                self.min_confirmations,

            "history_size":
                len(self.history),

            "history_capacity":
                self.history_size,

            "latest_raw_state":
                self.latest_raw_state,

            "latest_raw_confidence":
                (
                    round(
                        self.latest_raw_confidence,
                        3
                    )
                    if (
                        self.latest_raw_confidence
                        is not None
                    )
                    else None
                ),

            "last_seen_timestamp":
                self.last_seen_timestamp,

            "confirmed_timestamp":
                self.confirmed_timestamp,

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