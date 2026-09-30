from datetime import datetime, timezone


class TaipWebPayload:
    """
    Converts detailed internal TAIP state into a stable
    Web-Vis-facing JSON structure.

    Web-Vis should use this interface instead of depending
    directly on DetectionManager internals.
    """

    SCHEMA_VERSION = "1.0"

    @classmethod
    def create(
        cls,
        detection_state,
        fps=None,
        system_status="running"
    ):
        timestamp = datetime.now(
            timezone.utc
        ).isoformat(
            timespec="milliseconds"
        )

        valve_state = detection_state.get(
            "valve",
            {}
        )

        gauge_state = detection_state.get(
            "gauge",
            {}
        )

        aruco_state = detection_state.get(
            "aruco",
            {}
        )

        return {
            "schema_version":
                cls.SCHEMA_VERSION,

            "timestamp":
                timestamp,

            "system": {
                "status":
                    str(system_status),

                "fps":
                    (
                        round(
                            float(fps),
                            2
                        )
                        if fps is not None
                        else None
                    )
            },

            "valve": {
                "currently_visible":
                    bool(
                        valve_state.get(
                            "currently_visible",
                            False
                        )
                    ),

                "state":
                    valve_state.get(
                        "state"
                    ),

                "state_confirmed":
                    bool(
                        valve_state.get(
                            "state_confirmed",
                            False
                        )
                    ),

                "confidence":
                    valve_state.get(
                        "state_confidence"
                    ),

                "last_seen_timestamp":
                    valve_state.get(
                        "last_seen_timestamp"
                    )
            },

            "gauge": {
                "currently_visible":
                    bool(
                        gauge_state.get(
                            "currently_visible",
                            False
                        )
                    ),

                "reading_valid":
                    bool(
                        gauge_state.get(
                            "reading_valid",
                            False
                        )
                    ),

                "pressure_bar":
                    gauge_state.get(
                        "pressure_bar"
                    ),

                "unit":
                    "bar",

                "needle_angle_deg":
                    gauge_state.get(
                        "needle_angle_deg"
                    ),

                "confidence":
                    gauge_state.get(
                        "confidence"
                    ),

                "last_seen_timestamp":
                    gauge_state.get(
                        "last_seen_timestamp"
                    )
            },

            "aruco": {
                "currently_visible_count":
                    int(
                        aruco_state.get(
                            "currently_visible_count",
                            0
                        )
                    ),

                "markers":
                    cls._format_aruco_markers(
                        aruco_state
                    )
            }
        }

    # =====================================================
    # ArUco formatting
    # =====================================================

    @staticmethod
    def _format_aruco_markers(
        aruco_state
    ):

        markers = []

        for marker in aruco_state.get(
            "markers",
            []
        ):

            # Only publish currently visible markers to the
            # Web-Vis live-data interface.

            if not marker.get(
                "currently_visible",
                False
            ):
                continue

            markers.append(
                {
                    "marker_id":
                        marker.get(
                            "marker_id"
                        ),

                    "x_m":
                        marker.get(
                            "x_m"
                        ),

                    "y_m":
                        marker.get(
                            "y_m"
                        ),

                    "z_m":
                        marker.get(
                            "z_m"
                        ),

                    "currently_visible":
                        True,

                    "timestamp":
                        marker.get(
                            "timestamp"
                        )
                }
            )

        return markers