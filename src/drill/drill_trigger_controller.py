import threading


class DrillTriggerController:
    """
    Controls activation of the drilling sequence.

    The drilling sequence is triggered only when:

        1. Landing has been confirmed.
        2. The gauge reading is currently valid.
        3. Pressure is below the configured threshold.
        4. The pressure condition has persisted for the
           required number of consecutive updates.
        5. The drill has not already been triggered.

    The actual drilling function is executed in a separate
    thread so TAIP perception and Web-Vis streaming continue
    operating while the drill sequence runs.
    """

    def __init__(
        self,
        drill_function,
        pressure_threshold_bar=2.0,
        required_consecutive_readings=3
    ):
        if required_consecutive_readings < 1:
            raise ValueError(
                "required_consecutive_readings must be at least 1."
            )

        self.drill_function = (
            drill_function
        )

        self.pressure_threshold_bar = float(
            pressure_threshold_bar
        )

        self.required_consecutive_readings = int(
            required_consecutive_readings
        )

        self.below_threshold_count = 0

        self.landing_confirmed = False

        self.trigger_latched = False

        self.is_drilling = False

        self.sequence_completed = False

        self.error = None

        self.lock = threading.Lock()

    # =====================================================
    # Update
    # =====================================================

    def update(
        self,
        gauge_state,
        landing_confirmed=False
    ):
        """
        Evaluate whether the drill sequence should start.
        """

        should_start = False

        with self.lock:

            self.landing_confirmed = bool(
                landing_confirmed
            )

            # -------------------------------------------------
            # Once triggered, never automatically trigger again
            # during the same mission/runtime.
            # -------------------------------------------------

            if self.trigger_latched:

                return

            # -------------------------------------------------
            # UAV must have landed.
            # -------------------------------------------------

            if not self.landing_confirmed:

                self.below_threshold_count = 0

                return

            # -------------------------------------------------
            # Gauge reading must currently be valid.
            # -------------------------------------------------

            reading_valid = bool(
                gauge_state.get(
                    "reading_valid",
                    False
                )
            )

            pressure_bar = gauge_state.get(
                "pressure_bar"
            )

            if (
                not reading_valid
                or pressure_bar is None
            ):

                self.below_threshold_count = 0

                return

            pressure_bar = float(
                pressure_bar
            )

            # -------------------------------------------------
            # Pressure threshold
            #
            # Requirement is LESS THAN 2 bar.
            # Therefore exactly 2.0 bar does not trigger.
            # -------------------------------------------------

            if (
                pressure_bar
                < self.pressure_threshold_bar
            ):

                self.below_threshold_count += 1

            else:

                self.below_threshold_count = 0

            # -------------------------------------------------
            # Consecutive pressure confirmation
            # -------------------------------------------------

            if (
                self.below_threshold_count
                >= self.required_consecutive_readings
            ):

                # Latch BEFORE starting the thread.
                #
                # This prevents another TAIP frame from
                # launching a second drill sequence.

                self.trigger_latched = True

                self.is_drilling = True

                should_start = True

        # -------------------------------------------------
        # Do not start the worker while holding the lock.
        # -------------------------------------------------

        if should_start:

            worker = threading.Thread(
                target=
                    self._run_drill_sequence,

                daemon=True,

                name=
                    "Drill-Sequence"
            )

            worker.start()

    # =====================================================
    # Drill worker
    # =====================================================

    def _run_drill_sequence(
        self
    ):
        print()

        print(
            "=========================================="
        )

        print(
            "DRILL TRIGGERED"
        )

        print(
            f"Confirmed pressure below "
            f"{self.pressure_threshold_bar:.2f} bar."
        )

        print(
            "Starting drill sequence..."
        )

        print(
            "=========================================="
        )

        print()

        try:

            self.drill_function()

            with self.lock:

                self.sequence_completed = (
                    True
                )

                self.error = (
                    None
                )

            print()

            print(
                "Drill sequence completed."
            )

        except Exception as error:

            with self.lock:

                self.error = (
                    repr(error)
                )

            print()

            print(
                "Drill sequence failed:"
            )

            print(
                repr(error)
            )

        finally:

            with self.lock:

                self.is_drilling = (
                    False
                )

    # =====================================================
    # State
    # =====================================================

    def get_state(
        self
    ):
        with self.lock:

            return {
                "landing_confirmed":
                    self.landing_confirmed,

                "pressure_threshold_bar":
                    self.pressure_threshold_bar,

                "below_threshold_count":
                    self.below_threshold_count,

                "required_consecutive_readings":
                    self.required_consecutive_readings,

                "trigger_latched":
                    self.trigger_latched,

                "is_drilling":
                    self.is_drilling,

                "sequence_completed":
                    self.sequence_completed,

                "error":
                    self.error
            }

    # =====================================================
    # New-mission reset
    # =====================================================

    def reset(
        self
    ):
        """
        Manually reset the drilling controller for a new
        mission.

        Never automatically reset simply because pressure
        rises again.
        """

        with self.lock:

            if self.is_drilling:

                raise RuntimeError(
                    "Cannot reset while the drill sequence "
                    "is running."
                )

            self.below_threshold_count = 0

            self.landing_confirmed = False

            self.trigger_latched = False

            self.sequence_completed = False

            self.error = None