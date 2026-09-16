from dataclasses import dataclass, asdict
from datetime import datetime, timezone


@dataclass
class YoloResult:
    """
    Structured representation of one YOLO detection.

    Bounding-box values are stored as normalized coordinates in the
    range 0.0 to 1.0 so that results are independent of display
    resolution.
    """

    timestamp: str

    class_id: int
    class_name: str
    confidence: float

    xmin: float
    ymin: float
    xmax: float
    ymax: float

    @classmethod
    def create(
        cls,
        class_id,
        class_name,
        confidence,
        xmin,
        ymin,
        xmax,
        ymax
    ):
        timestamp = datetime.now(
            timezone.utc
        ).isoformat(
            timespec="milliseconds"
        )

        return cls(
            timestamp=timestamp,

            class_id=int(class_id),
            class_name=str(class_name),
            confidence=float(confidence),

            xmin=float(xmin),
            ymin=float(ymin),
            xmax=float(xmax),
            ymax=float(ymax)
        )

    def to_dict(self):
        """
        Convert the result into a dictionary suitable for JSON output.
        """

        return asdict(self)

    def pixel_bbox(self, frame_width, frame_height):
        """
        Convert the normalized bounding box into pixel coordinates.

        Returns:
            xmin, ymin, xmax, ymax
        """

        xmin = int(
            max(0.0, min(1.0, self.xmin)) * frame_width
        )

        ymin = int(
            max(0.0, min(1.0, self.ymin)) * frame_height
        )

        xmax = int(
            max(0.0, min(1.0, self.xmax)) * frame_width
        )

        ymax = int(
            max(0.0, min(1.0, self.ymax)) * frame_height
        )

        return xmin, ymin, xmax, ymax