from collections import deque
from datetime import datetime, timezone
import time


class ValveStateTracker:
    """
    Converts frame-by-frame YOLO valve detections into a stable
    subsystem-level OPEN/CLOSED valve state.

    The confirmed state only changes when enough recent observations
    support the new state.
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

        self.open_class = str(open_class)
        self.closed_class = str(closed_class)

        self.history_size = int(history_size)
        self.min_confirmations = int(min_confirmations)

        self.min_confidence = float(min_confidence)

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
        Process the latest YOLO detections.

        If more than one valve detection exists in the frame,
        the highest-confidence valid valve detection is used.
        """

        if current_time is None:
            current_time = time.monotonic()

        candidate = self._find_best_candidate(
            yolo_results
        )

        if candidate is None:
            return

        state, result = candidate

        # -------------------------------------------------
        # Clear old temporal evidence after a long gap.
        #
        # The previous confirmed state is deliberately
        # retained, but new observations must build fresh
        # evidence before changing it.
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

        self.latest_raw_state = state

        self.latest_raw_confidence = float(
            result.confidence
        )

        self.history.append(
            {
                "state": state,
                "confidence": float(
                    result.confidence
                )
            }
        )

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

                state = self.OPEN_STATE

            elif (
                result.class_name
                == self.closed_class
            ):

                state = self.CLOSED_STATE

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
    # Confirmation logic
    # =====================================================

    def _evaluate_confirmation(self):

        counts = {
            self.OPEN_STATE: 0,
            self.CLOSED_STATE: 0
        }

        confidence_values = {
            self.OPEN_STATE: [],
            self.CLOSED_STATE: []
        }

        for observation in self.history:

            state = observation["state"]

            counts[state] += 1

            confidence_values[state].append(
                observation["confidence"]
            )

        eligible_states = [
            state
            for state, count
            in counts.items()
            if count >= self.min_confirmations
        ]

        if eligible_states:

            def score(state):

                values = (
                    confidence_values[state]
                )

                average_confidence = (
                    sum(values) / len(values)
                )

                return (
                    counts[state],
                    average_confidence
                )

            selected_state = max(
                eligible_states,
                key=score
            )

            # Only record a new confirmation timestamp
            # when the actual confirmed state changes.

            if (
                selected_state
                != self.confirmed_state
            ):

                self.confirmed_state = (
                    selected_state
                )

                self.confirmed_timestamp = (
                    self.last_seen_timestamp
                )

        # -------------------------------------------------
        # Update confidence supporting current confirmed
        # state, even if the state did not just change.
        # -------------------------------------------------

        if self.confirmed_state is not None:

            matching_confidences = [
                observation["confidence"]
                for observation
                in self.history
                if (
                    observation["state"]
                    == self.confirmed_state
                )
            ]

            if matching_confidences:

                self.confirmed_confidence = (
                    sum(
                        matching_confidences
                    )
                    / len(
                        matching_confidences
                    )
                )

    # =====================================================
    # State output
    # =====================================================

    def get_state(
        self,
        current_time=None
    ):

        if current_time is None:
            current_time = time.monotonic()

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

        if self.confirmed_state is None:

            support_count = 0

        else:

            support_count = sum(
                1
                for observation
                in self.history
                if (
                    observation["state"]
                    == self.confirmed_state
                )
            )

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