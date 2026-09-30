from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional


@dataclass
class GaugeResult:
    """
    Structured representation of one confirmed gauge reading.
    """

    timestamp: str

    needle_angle_deg: float
    pressure_bar: Optional[float]

    centre_x: float
    centre_y: float

    tip_x: float
    tip_y: float

    confidence: float
    needle_length_norm: float

    @classmethod
    def create(
        cls,
        needle_angle_deg,
        pressure_bar,
        centre_x,
        centre_y,
        tip_x,
        tip_y,
        confidence,
        needle_length_norm
    ):
        timestamp = datetime.now(
            timezone.utc
        ).isoformat(
            timespec="milliseconds"
        )

        return cls(
            timestamp=timestamp,

            needle_angle_deg=float(
                needle_angle_deg
            ),

            pressure_bar=(
                float(pressure_bar)
                if pressure_bar is not None
                else None
            ),

            centre_x=float(
                centre_x
            ),

            centre_y=float(
                centre_y
            ),

            tip_x=float(
                tip_x
            ),

            tip_y=float(
                tip_y
            ),

            confidence=float(
                confidence
            ),

            needle_length_norm=float(
                needle_length_norm
            )
        )

    def to_dict(self):
        """
        JSON-friendly gauge representation.
        """

        return {
            "timestamp":
                self.timestamp,

            "needle_angle_deg":
                round(
                    self.needle_angle_deg,
                    3
                ),

            "pressure_bar":
                (
                    round(
                        self.pressure_bar,
                        3
                    )
                    if self.pressure_bar
                    is not None
                    else None
                ),

            "centre": {
                "x":
                    round(
                        self.centre_x,
                        5
                    ),

                "y":
                    round(
                        self.centre_y,
                        5
                    )
            },

            "tip": {
                "x":
                    round(
                        self.tip_x,
                        5
                    ),

                "y":
                    round(
                        self.tip_y,
                        5
                    )
            },

            "confidence":
                round(
                    self.confidence,
                    3
                ),

            "needle_length_norm":
                round(
                    self.needle_length_norm,
                    5
                )
        }