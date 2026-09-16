import cv2
import numpy as np


class ArucoPoseEstimator:
    """
    Estimates the 3D pose of detected ArUco markers.

    Inputs:
        - Camera intrinsic matrix
        - Camera distortion coefficients
        - Known physical marker size

    Outputs:
        - Rotation vector (rvec)
        - Translation vector (tvec)

    Coordinate convention:
        +X = right
        +Y = down
        +Z = forward from the camera
    """

    def __init__(
        self,
        camera_matrix,
        distortion_coefficients,
        marker_size_m
    ):
        # Convert calibration data into NumPy arrays.
        # OpenCV functions expect NumPy-compatible matrix data.
        self.camera_matrix = np.array(
            camera_matrix,
            dtype=np.float64
        )

        self.distortion_coefficients = np.array(
            distortion_coefficients,
            dtype=np.float64
        )

        self.marker_size_m = float(marker_size_m)

        # Half marker size is useful when defining
        # object-space corner coordinates.
        half_size = self.marker_size_m / 2.0

        # Marker corner positions in the marker's own
        # coordinate frame.
        #
        # Order must correspond to the corner order returned
        # by the ArUco detector:
        #
        # top-left
        # top-right
        # bottom-right
        # bottom-left
        #
        self.object_points = np.array(
            [
                [-half_size,  half_size, 0.0],
                [ half_size,  half_size, 0.0],
                [ half_size, -half_size, 0.0],
                [-half_size, -half_size, 0.0],
            ],
            dtype=np.float32
        )

    def estimate_pose(self, corners):
        """
        Estimate the pose of each detected ArUco marker.

        Parameters:
            corners:
                Marker corner arrays returned by
                OpenCV ArUco detection.

        Returns:
            List containing one entry per marker.

            Each successful entry is a dictionary:

                {
                    "rvec": rotation_vector,
                    "tvec": translation_vector
                }

            If pose estimation fails for a marker,
            the corresponding entry is None.
        """

        results = []

        for marker_corners in corners:

            # Convert marker image coordinates to
            # a 4x2 NumPy array.
            image_points = np.array(
                marker_corners,
                dtype=np.float32
            ).reshape(4, 2)

            success, rvec, tvec = cv2.solvePnP(
                self.object_points,
                image_points,
                self.camera_matrix,
                self.distortion_coefficients,
                flags=cv2.SOLVEPNP_IPPE_SQUARE
            )

            if success:
                results.append(
                    {
                        "rvec": rvec,
                        "tvec": tvec
                    }
                )
            else:
                results.append(None)

        return results