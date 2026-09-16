import csv
import os


class ArucoLogger:
    """
    Logs structured ArUco detection results to a CSV file.
    """

    def __init__(self, file_path):
        self.file_path = file_path

        # Create parent directory if required
        parent_directory = os.path.dirname(
            self.file_path
        )

        if parent_directory:
            os.makedirs(
                parent_directory,
                exist_ok=True
            )

        # Create CSV with header if it does not exist
        if not os.path.exists(self.file_path):
            with open(
                self.file_path,
                mode="w",
                newline="",
                encoding="utf-8"
            ) as csv_file:

                writer = csv.writer(csv_file)

                writer.writerow([
                    "timestamp",
                    "marker_id",
                    "x_m",
                    "y_m",
                    "z_m"
                ])

    def log(self, result):
        """
        Append one ArUcoResult to the CSV file.
        """

        with open(
            self.file_path,
            mode="a",
            newline="",
            encoding="utf-8"
        ) as csv_file:

            writer = csv.writer(csv_file)

            writer.writerow([
                result.timestamp,
                result.marker_id,
                result.x_m,
                result.y_m,
                result.z_m
            ])