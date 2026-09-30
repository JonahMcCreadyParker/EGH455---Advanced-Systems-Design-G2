from pathlib import Path
from datetime import datetime, timezone
import csv
import time


class ValveEventLogger:
    """
    Event-oriented logger for subsystem-level valve state.

    Rather than logging every YOLO frame, this logger records
    meaningful events such as:

        detected
        state_confirmed
        state_changed
        observation
        lost
    """

    FIELDNAMES = [
        "timestamp",
        "event_type",
        "state",
        "state_confidence",
        "latest_raw_state",
        "latest_raw_confidence",
        "support_count",
        "required_confirmations",
        "currently_visible"
    ]

    def __init__(
        self,
        file_path,
        observation_interval_seconds=1.0
    ):
        self.file_path = Path(file_path)

        self.observation_interval_seconds = float(
            observation_interval_seconds
        )

        self.file_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self._was_visible = False

        self._last_confirmed_state = None

        self._last_observation_time = None

        self._create_file_if_required()

    # =====================================================
    # File creation
    # =====================================================

    def _create_file_if_required(self):

        file_missing = (
            not self.file_path.exists()
        )

        file_empty = (
            not file_missing
            and self.file_path.stat().st_size == 0
        )

        if file_missing or file_empty:

            with self.file_path.open(
                "w",
                newline="",
                encoding="utf-8"
            ) as csv_file:

                writer = csv.DictWriter(
                    csv_file,
                    fieldnames=self.FIELDNAMES
                )

                writer.writeheader()

    # =====================================================
    # Update
    # =====================================================

    def update(
        self,
        valve_state,
        current_time=None
    ):
        """
        Examine the current ValveStateTracker output and
        write any events caused by a change in state.

        This method should be called once per processed frame.
        """

        if current_time is None:

            current_time = (
                time.monotonic()
            )

        currently_visible = bool(
            valve_state[
                "currently_visible"
            ]
        )

        state_confirmed = bool(
            valve_state[
                "state_confirmed"
            ]
        )

        confirmed_state = (
            valve_state[
                "state"
            ]
        )

        meaningful_event_logged = False

        # -------------------------------------------------
        # Valve has appeared
        # -------------------------------------------------

        if (
            currently_visible
            and not self._was_visible
        ):

            self._write_event(
                "detected",
                valve_state
            )

            meaningful_event_logged = True

        # -------------------------------------------------
        # Valve has disappeared
        # -------------------------------------------------

        if (
            self._was_visible
            and not currently_visible
        ):

            self._write_event(
                "lost",
                valve_state
            )

            meaningful_event_logged = True

        # -------------------------------------------------
        # First confirmed state
        # -------------------------------------------------

        if state_confirmed:

            if (
                self._last_confirmed_state
                is None
            ):

                self._write_event(
                    "state_confirmed",
                    valve_state
                )

                meaningful_event_logged = True

                self._last_confirmed_state = (
                    confirmed_state
                )

            # ---------------------------------------------
            # Confirmed state has changed
            # ---------------------------------------------

            elif (
                confirmed_state
                != self._last_confirmed_state
            ):

                self._write_event(
                    "state_changed",
                    valve_state
                )

                meaningful_event_logged = True

                self._last_confirmed_state = (
                    confirmed_state
                )

        # -------------------------------------------------
        # Periodic confirmed observation
        # -------------------------------------------------

        if (
            currently_visible
            and state_confirmed
            and not meaningful_event_logged
        ):

            observation_due = (
                self._last_observation_time
                is None
            )

            if (
                self._last_observation_time
                is not None
            ):

                observation_due = (
                    current_time
                    - self._last_observation_time
                    >= self.observation_interval_seconds
                )

            if observation_due:

                self._write_event(
                    "observation",
                    valve_state
                )

                self._last_observation_time = (
                    current_time
                )

        # If a more important event was just written, reset
        # the observation interval from this moment.

        if meaningful_event_logged:

            self._last_observation_time = (
                current_time
            )

        self._was_visible = (
            currently_visible
        )

    # =====================================================
    # CSV writing
    # =====================================================

    def _write_event(
        self,
        event_type,
        valve_state
    ):

        timestamp = datetime.now(
            timezone.utc
        ).isoformat(
            timespec="milliseconds"
        )

        row = {
            "timestamp":
                timestamp,

            "event_type":
                event_type,

            "state":
                valve_state.get(
                    "state"
                ),

            "state_confidence":
                valve_state.get(
                    "state_confidence"
                ),

            "latest_raw_state":
                valve_state.get(
                    "latest_raw_state"
                ),

            "latest_raw_confidence":
                valve_state.get(
                    "latest_raw_confidence"
                ),

            "support_count":
                valve_state.get(
                    "support_count"
                ),

            "required_confirmations":
                valve_state.get(
                    "required_confirmations"
                ),

            "currently_visible":
                valve_state.get(
                    "currently_visible"
                )
        }

        with self.file_path.open(
            "a",
            newline="",
            encoding="utf-8"
        ) as csv_file:

            writer = csv.DictWriter(
                csv_file,
                fieldnames=self.FIELDNAMES
            )

            writer.writerow(
                row
            )