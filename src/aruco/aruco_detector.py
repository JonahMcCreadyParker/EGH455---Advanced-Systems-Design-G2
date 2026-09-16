import cv2


class ArucoDetector:
    """
    Detects ArUco markers in OpenCV images.

    This class performs:
        - marker detection
        - marker ID extraction
        - visual annotation

    Pose estimation is intentionally handled separately.
    """

    DICTIONARIES = {
        "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
        "DICT_4X4_100": cv2.aruco.DICT_4X4_100,
        "DICT_4X4_250": cv2.aruco.DICT_4X4_250,
        "DICT_4X4_1000": cv2.aruco.DICT_4X4_1000,

        "DICT_5X5_50": cv2.aruco.DICT_5X5_50,
        "DICT_5X5_100": cv2.aruco.DICT_5X5_100,
        "DICT_5X5_250": cv2.aruco.DICT_5X5_250,
        "DICT_5X5_1000": cv2.aruco.DICT_5X5_1000,

        "DICT_6X6_50": cv2.aruco.DICT_6X6_50,
        "DICT_6X6_100": cv2.aruco.DICT_6X6_100,
        "DICT_6X6_250": cv2.aruco.DICT_6X6_250,
        "DICT_6X6_1000": cv2.aruco.DICT_6X6_1000,
    }

    def __init__(self, dictionary_name):
        if dictionary_name not in self.DICTIONARIES:
            raise ValueError(
                f"Unsupported ArUco dictionary: {dictionary_name}"
            )

        dictionary_id = self.DICTIONARIES[dictionary_name]

        self.dictionary = cv2.aruco.getPredefinedDictionary(
            dictionary_id
        )

        self.parameters = cv2.aruco.DetectorParameters()

        self.detector = cv2.aruco.ArucoDetector(
            self.dictionary,
            self.parameters
        )

    def detect(self, frame):
        """
        Detect ArUco markers in a frame.

        Returns:
            corners:
                Detected marker corner locations.

            ids:
                Detected marker IDs.

            rejected:
                Candidate regions rejected by the detector.
        """

        corners, ids, rejected = self.detector.detectMarkers(frame)

        return corners, ids, rejected

    def annotate(self, frame, corners, ids):
        """
        Draw detected marker boundaries and IDs.

        Returns a copy so the original frame is not modified.
        """

        annotated_frame = frame.copy()

        if ids is not None:
            cv2.aruco.drawDetectedMarkers(
                annotated_frame,
                corners,
                ids
            )

        return annotated_frame
