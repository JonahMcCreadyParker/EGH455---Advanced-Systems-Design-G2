from pathlib import Path
import json


class YoloConfig:
    """
    Loads the Luxonis YOLO model configuration JSON.

    Provides the model input size, class labels, confidence threshold,
    IoU threshold, class count, coordinate size, anchors and anchor masks.
    """

    def __init__(self, config_path):
        self.config_path = Path(config_path)

        if not self.config_path.exists():
            raise FileNotFoundError(
                f"YOLO configuration file not found:\n{self.config_path}"
            )

        with open(self.config_path, "r", encoding="utf-8") as config_file:
            config = json.load(config_file)

        self.raw_config = config

        try:
            nn_config = config["nn_config"]
            metadata = nn_config["NN_specific_metadata"]

            self.labels = config["mappings"]["labels"]

            input_size = nn_config["input_size"]

            self.input_width, self.input_height = map(
                int,
                input_size.split("x")
            )

            self.num_classes = int(metadata["classes"])
            self.coordinate_size = int(metadata["coordinates"])

            self.confidence_threshold = float(
                metadata["confidence_threshold"]
            )

            self.iou_threshold = float(
                metadata["iou_threshold"]
            )

            self.anchors = metadata.get("anchors", [])
            self.anchor_masks = metadata.get("anchor_masks", {})

        except KeyError as error:
            raise ValueError(
                f"Missing required field in YOLO config: {error}"
            ) from error

        self._validate()

    def _validate(self):
        """
        Perform basic consistency checks on the model configuration.
        """

        if len(self.labels) != self.num_classes:
            raise ValueError(
                "YOLO configuration mismatch: "
                f"{self.num_classes} classes are declared, "
                f"but {len(self.labels)} labels were supplied."
            )

        if self.input_width <= 0 or self.input_height <= 0:
            raise ValueError(
                "YOLO input dimensions must be greater than zero."
            )

        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ValueError(
                "YOLO confidence threshold must be between 0 and 1."
            )

        if not 0.0 <= self.iou_threshold <= 1.0:
            raise ValueError(
                "YOLO IoU threshold must be between 0 and 1."
            )

    def get_label(self, class_id):
        """
        Convert a numeric model class ID into its configured class name.
        """

        class_id = int(class_id)

        if 0 <= class_id < len(self.labels):
            return self.labels[class_id]

        return f"class_{class_id}"

    def __str__(self):
        return (
            f"YOLO Config | "
            f"input={self.input_width}x{self.input_height}, "
            f"classes={self.num_classes}, "
            f"confidence={self.confidence_threshold:.2f}, "
            f"iou={self.iou_threshold:.2f}"
        )