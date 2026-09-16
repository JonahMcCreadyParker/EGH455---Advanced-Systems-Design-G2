from dataclasses import dataclass, asdict
from datetime import datetime, timezone


@dataclass
class ArucoResult:
    """
    Structured result for a single detected ArUco marker.
    """

    timestamp: str
    marker_id: int
    x_m: float
    y_m: float
    z_m: float

    @classmethod
    def create(
        cls,
        marker_id,
        x_m,
        y_m,
        z_m
    ):
        """
        Create a result using the current UTC timestamp.
        """

        timestamp = datetime.now(
            timezone.utc
        ).isoformat(
            timespec="milliseconds"
        )

        return cls(
            timestamp=timestamp,
            marker_id=int(marker_id),
            x_m=float(x_m),
            y_m=float(y_m),
            z_m=float(z_m)
        )

    def to_dict(self):
        """
        Convert result into a normal Python dictionary.
        """

        return asdict(self)