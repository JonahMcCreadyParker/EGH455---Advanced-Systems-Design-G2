import depthai as dai


class OakCamera:
    def __init__(
        self,
        width=640,
        height=480,
        fps=15,
        queue_size=4
    ):
        self.width = width
        self.height = height
        self.fps = fps

        # Create DepthAI pipeline
        self.pipeline = dai.Pipeline()

        # RGB camera
        self.cam_rgb = self.pipeline.create(dai.node.ColorCamera)

        self.cam_rgb.setPreviewSize(
            self.width,
            self.height
        )

        self.cam_rgb.setInterleaved(False)
        self.cam_rgb.setFps(self.fps)

        # Output from OAK-D Lite to Raspberry Pi
        self.xout_rgb = self.pipeline.create(
            dai.node.XLinkOut
        )

        self.xout_rgb.setStreamName("rgb")

        self.cam_rgb.preview.link(
            self.xout_rgb.input
        )

        # Start OAK device
        self.device = dai.Device(self.pipeline)

        self.rgb_queue = self.device.getOutputQueue(
            name="rgb",
            maxSize=queue_size,
            blocking=False
        )

    def get_frame(self):
        """
        Wait for the next RGB frame and return it
        as an OpenCV/NumPy image.
        """

        packet = self.rgb_queue.get()

        return packet.getCvFrame()

    def close(self):
        """
        Cleanly close the OAK-D Lite connection.
        """

        self.device.close()

    def get_rgb_calibration(self):
        """
        Return the RGB camera intrinsic matrix and distortion coefficients.
        """

        calibration = self.device.readCalibration()

        camera_matrix = calibration.getCameraIntrinsics(
            dai.CameraBoardSocket.RGB,
            self.width,
            self.height
        )

        distortion_coefficients = calibration.getDistortionCoefficients(
            dai.CameraBoardSocket.RGB
        )

        return camera_matrix, distortion_coefficients