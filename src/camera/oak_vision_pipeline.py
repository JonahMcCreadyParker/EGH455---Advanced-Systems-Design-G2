import depthai as dai
import numpy as np

from src.yolo.yolo_result import YoloResult


class OakVisionPipeline:
    """
    Owns the OAK-D Lite device and combined camera/YOLO pipeline.

    Responsibilities:
        - Configure the RGB camera.
        - Preserve a calibrated 640x480 RGB stream for Raspberry Pi processing.
        - Letterbox the RGB stream to the YOLO input resolution.
        - Run YOLO inference on the OAK-D Lite Myriad X VPU.
        - Synchronise RGB frames with their YOLO detection results.
        - Convert DepthAI detections into YoloResult objects.
        - Provide RGB calibration for ArUco pose estimation.
    """

    def __init__(
        self,
        blob_path,
        yolo_config,
        camera_width=640,
        camera_height=480,
        camera_fps=15
    ):
        self.blob_path = str(blob_path)
        self.yolo_config = yolo_config

        self.camera_width = int(camera_width)
        self.camera_height = int(camera_height)
        self.camera_fps = int(camera_fps)

        self.pipeline = None
        self.device = None

        self.rgb_queue = None
        self.detection_queue = None

        self.camera_matrix = None
        self.distortion_coefficients = None

        self.pending_frames = {}
        self.pending_detections = {}

        self._build_pipeline()

    # =====================================================
    # Pipeline construction
    # =====================================================

    def _build_pipeline(self):

        pipeline = dai.Pipeline()

        # -------------------------------------------------
        # RGB camera
        # -------------------------------------------------

        camera = pipeline.create(
            dai.node.ColorCamera
        )

        camera.setBoardSocket(
            dai.CameraBoardSocket.CAM_A
        )

        camera.setResolution(
            dai.ColorCameraProperties
            .SensorResolution
            .THE_1080_P
        )

        # This frame is sent to the Raspberry Pi and retains
        # the geometry used for ArUco pose estimation.
        camera.setPreviewSize(
            self.camera_width,
            self.camera_height
        )

        camera.setInterleaved(
            False
        )

        camera.setColorOrder(
            dai.ColorCameraProperties.ColorOrder.BGR
        )

        camera.setFps(
            self.camera_fps
        )

        # -------------------------------------------------
        # Image manipulation for YOLO
        # -------------------------------------------------

        manip = pipeline.create(
            dai.node.ImageManip
        )

        # Preserve aspect ratio by letterboxing instead of
        # stretching the source camera image.
        manip.initialConfig.setResizeThumbnail(
            self.yolo_config.input_width,
            self.yolo_config.input_height,
            0,
            0,
            0
        )

        manip.initialConfig.setFrameType(
            dai.ImgFrame.Type.BGR888p
        )

        manip.setMaxOutputFrameSize(
            self.yolo_config.input_width
            * self.yolo_config.input_height
            * 3
        )

        # -------------------------------------------------
        # YOLO neural network
        # -------------------------------------------------

        yolo = pipeline.create(
            dai.node.YoloDetectionNetwork
        )

        yolo.setBlobPath(
            self.blob_path
        )

        yolo.setConfidenceThreshold(
            self.yolo_config.confidence_threshold
        )

        yolo.setNumClasses(
            self.yolo_config.num_classes
        )

        yolo.setCoordinateSize(
            self.yolo_config.coordinate_size
        )

        yolo.setIouThreshold(
            self.yolo_config.iou_threshold
        )

        if self.yolo_config.anchors:
            yolo.setAnchors(
                self.yolo_config.anchors
            )

        if self.yolo_config.anchor_masks:
            yolo.setAnchorMasks(
                self.yolo_config.anchor_masks
            )

        yolo.input.setBlocking(
            False
        )

        # -------------------------------------------------
        # RGB output
        # -------------------------------------------------

        rgb_out = pipeline.create(
            dai.node.XLinkOut
        )

        rgb_out.setStreamName(
            "rgb"
        )

        # -------------------------------------------------
        # YOLO detection output
        # -------------------------------------------------

        detection_out = pipeline.create(
            dai.node.XLinkOut
        )

        detection_out.setStreamName(
            "detections"
        )

        # -------------------------------------------------
        # Pipeline links
        # -------------------------------------------------

        # Original calibrated camera frame -> Raspberry Pi
        camera.preview.link(
            rgb_out.input
        )

        # Same frame -> letterbox -> YOLO
        camera.preview.link(
            manip.inputImage
        )

        manip.out.link(
            yolo.input
        )

        yolo.out.link(
            detection_out.input
        )

        self.pipeline = pipeline

    # =====================================================
    # Device lifecycle
    # =====================================================

    def start(self):
        """
        Start the OAK-D Lite pipeline and initialise queues
        and camera calibration.
        """

        if self.device is not None:
            return

        self.device = dai.Device(
            self.pipeline
        )

        self.rgb_queue = self.device.getOutputQueue(
            name="rgb",
            maxSize=8,
            blocking=False
        )

        self.detection_queue = (
            self.device.getOutputQueue(
                name="detections",
                maxSize=8,
                blocking=False
            )
        )

        self._load_rgb_calibration()

    def close(self):
        """
        Release the OAK-D Lite device.
        """

        if self.device is not None:

            self.device.close()

            self.device = None

        self.rgb_queue = None
        self.detection_queue = None

        self.pending_frames.clear()
        self.pending_detections.clear()

    def __enter__(self):

        self.start()

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback
    ):

        self.close()

    # =====================================================
    # Calibration
    # =====================================================

    def _load_rgb_calibration(self):

        calibration = (
            self.device.readCalibration()
        )

        self.camera_matrix = np.array(
            calibration.getCameraIntrinsics(
                dai.CameraBoardSocket.CAM_A,
                self.camera_width,
                self.camera_height
            ),
            dtype=np.float64
        )

        self.distortion_coefficients = np.array(
            calibration.getDistortionCoefficients(
                dai.CameraBoardSocket.CAM_A
            ),
            dtype=np.float64
        )

    def get_rgb_calibration(self):
        """
        Return RGB camera matrix and distortion coefficients.
        """

        if self.camera_matrix is None:
            raise RuntimeError(
                "OAK vision pipeline has not been started."
            )

        return (
            self.camera_matrix,
            self.distortion_coefficients
        )

    # =====================================================
    # YOLO conversion
    # =====================================================

    def _convert_detections(
        self,
        detection_packet
    ):

        results = []

        for detection in (
            detection_packet.detections
        ):

            class_name = (
                self.yolo_config.get_label(
                    detection.label
                )
            )

            result = YoloResult.create(
                class_id=detection.label,
                class_name=class_name,
                confidence=detection.confidence,
                xmin=detection.xmin,
                ymin=detection.ymin,
                xmax=detection.xmax,
                ymax=detection.ymax
            )

            results.append(
                result
            )

        return results

    # =====================================================
    # Synchronised RGB + YOLO acquisition
    # =====================================================

    def get_frame_and_detections(self):
        """
        Return one camera frame together with the YOLO
        detections generated from the same source frame.

        Returns:
            frame
            yolo_results
            sequence_number
        """

        if self.device is None:
            raise RuntimeError(
                "OakVisionPipeline.start() must be called "
                "before receiving frames."
            )

        while True:

            # ---------------------------------------------
            # Receive camera frame
            # ---------------------------------------------

            rgb_packet = (
                self.rgb_queue.get()
            )

            sequence_number = (
                rgb_packet.getSequenceNum()
            )

            frame = (
                rgb_packet.getCvFrame()
            )

            self.pending_frames[
                sequence_number
            ] = frame

            # ---------------------------------------------
            # Drain available YOLO packets
            # ---------------------------------------------

            while True:

                detection_packet = (
                    self.detection_queue.tryGet()
                )

                if detection_packet is None:
                    break

                detection_sequence = (
                    detection_packet
                    .getSequenceNum()
                )

                self.pending_detections[
                    detection_sequence
                ] = self._convert_detections(
                    detection_packet
                )

            # ---------------------------------------------
            # Find matching RGB + YOLO sequence numbers
            # ---------------------------------------------

            common_sequences = sorted(
                set(
                    self.pending_frames.keys()
                )
                &
                set(
                    self.pending_detections.keys()
                )
            )

            if common_sequences:

                matched_sequence = (
                    common_sequences[0]
                )

                matched_frame = (
                    self.pending_frames.pop(
                        matched_sequence
                    )
                )

                matched_detections = (
                    self.pending_detections.pop(
                        matched_sequence
                    )
                )

                self._trim_pending_packets()

                return (
                    matched_frame,
                    matched_detections,
                    matched_sequence
                )

            self._trim_pending_packets()

    # =====================================================
    # Cache management
    # =====================================================

    def _trim_pending_packets(
        self,
        maximum_packets=30,
        packets_to_keep=20
    ):
        """
        Prevent unmatched frame/detection caches growing
        indefinitely if the neural network drops frames.
        """

        if (
            len(self.pending_frames)
            > maximum_packets
        ):

            old_sequences = sorted(
                self.pending_frames.keys()
            )[:-packets_to_keep]

            for sequence in old_sequences:

                self.pending_frames.pop(
                    sequence,
                    None
                )

        if (
            len(self.pending_detections)
            > maximum_packets
        ):

            old_sequences = sorted(
                self.pending_detections.keys()
            )[:-packets_to_keep]

            for sequence in old_sequences:

                self.pending_detections.pop(
                    sequence,
                    None
                )

    # =====================================================
    # YOLO coordinate conversion
    # =====================================================

    def yolo_bbox_to_frame_pixels(
        self,
        result,
        frame_width=None,
        frame_height=None
    ):
        """
        Convert a normalized YOLO bounding box from the
        letterboxed neural-network image back to coordinates
        on the original camera frame.
        """

        if frame_width is None:
            frame_width = self.camera_width

        if frame_height is None:
            frame_height = self.camera_height

        nn_width = (
            self.yolo_config.input_width
        )

        nn_height = (
            self.yolo_config.input_height
        )

        # -------------------------------------------------
        # Letterbox scale
        # -------------------------------------------------

        scale = min(
            nn_width / frame_width,
            nn_height / frame_height
        )

        resized_width = (
            frame_width * scale
        )

        resized_height = (
            frame_height * scale
        )

        pad_x = (
            nn_width - resized_width
        ) / 2.0

        pad_y = (
            nn_height - resized_height
        ) / 2.0

        # -------------------------------------------------
        # Normalized YOLO coordinates -> NN pixels
        # -------------------------------------------------

        nn_xmin = (
            result.xmin * nn_width
        )

        nn_ymin = (
            result.ymin * nn_height
        )

        nn_xmax = (
            result.xmax * nn_width
        )

        nn_ymax = (
            result.ymax * nn_height
        )

        # -------------------------------------------------
        # Remove padding and reverse resize
        # -------------------------------------------------

        xmin = int(
            (nn_xmin - pad_x)
            / scale
        )

        ymin = int(
            (nn_ymin - pad_y)
            / scale
        )

        xmax = int(
            (nn_xmax - pad_x)
            / scale
        )

        ymax = int(
            (nn_ymax - pad_y)
            / scale
        )

        # -------------------------------------------------
        # Clip to real frame
        # -------------------------------------------------

        xmin = max(
            0,
            min(frame_width - 1, xmin)
        )

        ymin = max(
            0,
            min(frame_height - 1, ymin)
        )

        xmax = max(
            0,
            min(frame_width - 1, xmax)
        )

        ymax = max(
            0,
            min(frame_height - 1, ymax)
        )

        return (
            xmin,
            ymin,
            xmax,
            ymax
        )