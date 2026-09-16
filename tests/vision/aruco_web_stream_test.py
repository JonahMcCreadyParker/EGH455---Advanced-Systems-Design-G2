import cv2
import numpy as np

from flask import Flask, Response

from src.camera.oak_camera import OakCamera
from src.aruco.aruco_detector import ArucoDetector
from src.aruco.pose_estimator import ArucoPoseEstimator


# --------------------------------------------------
# Configuration
# --------------------------------------------------

ARUCO_DICTIONARY = "DICT_4X4_50"

# Project marker size:
# 200 mm x 200 mm = 0.200 m
MARKER_SIZE_M = 0.200

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 15

JPEG_QUALITY = 80


# --------------------------------------------------
# Flask application
# --------------------------------------------------

app = Flask(__name__)


# --------------------------------------------------
# OAK-D Lite camera
# --------------------------------------------------

camera = OakCamera(
    width=CAMERA_WIDTH,
    height=CAMERA_HEIGHT,
    fps=CAMERA_FPS
)


# --------------------------------------------------
# Camera calibration
# --------------------------------------------------

camera_matrix, distortion_coefficients = (
    camera.get_rgb_calibration()
)

# Convert calibration data into NumPy arrays.
# This is required by OpenCV functions such as
# solvePnP() and drawFrameAxes().
camera_matrix = np.array(
    camera_matrix,
    dtype=np.float64
)

distortion_coefficients = np.array(
    distortion_coefficients,
    dtype=np.float64
)


# --------------------------------------------------
# Print calibration information
# --------------------------------------------------

print("\nCamera matrix:")
print(camera_matrix)

print("\nCamera matrix type:")
print(type(camera_matrix))

print("\nCamera matrix shape:")
print(camera_matrix.shape)

print("\nDistortion coefficients:")
print(distortion_coefficients)

print("\nDistortion coefficients type:")
print(type(distortion_coefficients))

print("\nDistortion coefficients shape:")
print(distortion_coefficients.shape)


# --------------------------------------------------
# ArUco detector
# --------------------------------------------------

aruco_detector = ArucoDetector(
    dictionary_name=ARUCO_DICTIONARY
)


# --------------------------------------------------
# ArUco pose estimator
# --------------------------------------------------

pose_estimator = ArucoPoseEstimator(
    camera_matrix=camera_matrix,
    distortion_coefficients=distortion_coefficients,
    marker_size_m=MARKER_SIZE_M
)


# --------------------------------------------------
# MJPEG frame generator
# --------------------------------------------------

def generate_frames():
    """
    Continuously:
        1. Acquire an RGB frame from the OAK-D Lite
        2. Detect ArUco markers
        3. Estimate marker pose
        4. Draw marker boundary and coordinate axes
        5. Display marker ID and X/Y/Z position
        6. JPEG encode the frame
        7. Send the frame to the browser
    """

    while True:

        # ------------------------------------------
        # Acquire frame
        # ------------------------------------------

        frame = camera.get_frame()


        # ------------------------------------------
        # Detect ArUco markers
        # ------------------------------------------

        corners, ids, rejected = (
            aruco_detector.detect(frame)
        )


        # ------------------------------------------
        # Draw detected marker outlines and IDs
        # ------------------------------------------

        annotated_frame = aruco_detector.annotate(
            frame,
            corners,
            ids
        )


        # ------------------------------------------
        # Pose estimation
        # ------------------------------------------

        if ids is not None and len(corners) > 0:

            poses = pose_estimator.estimate_pose(
                corners
            )

            for i, marker_id in enumerate(
                ids.flatten()
            ):

                pose = poses[i]

                if pose is None:
                    continue

                rvec = pose["rvec"]
                tvec = pose["tvec"]


                # ----------------------------------
                # Translation vector
                # ----------------------------------

                x = float(tvec[0][0])
                y = float(tvec[1][0])
                z = float(tvec[2][0])


                # ----------------------------------
                # Determine marker image centre
                # ----------------------------------

                marker_corners = np.array(
                    corners[i],
                    dtype=np.float32
                ).reshape(4, 2)

                centre_x = int(
                    marker_corners[:, 0].mean()
                )

                centre_y = int(
                    marker_corners[:, 1].mean()
                )


                # ----------------------------------
                # Draw coordinate axes
                # ----------------------------------

                cv2.drawFrameAxes(
                    annotated_frame,
                    pose_estimator.camera_matrix,
                    pose_estimator.distortion_coefficients,
                    rvec,
                    tvec,
                    MARKER_SIZE_M * 0.5
                )


                # ----------------------------------
                # Display pose text
                # ----------------------------------

                text_x = centre_x + 10
                text_y = centre_y

                cv2.putText(
                    annotated_frame,
                    f"ID: {marker_id}",
                    (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    annotated_frame,
                    f"X: {x:+.3f} m",
                    (text_x, text_y + 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    annotated_frame,
                    f"Y: {y:+.3f} m",
                    (text_x, text_y + 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    annotated_frame,
                    f"Z: {z:+.3f} m",
                    (text_x, text_y + 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    2
                )


        # ------------------------------------------
        # Marker count
        # ------------------------------------------

        marker_count = (
            0 if ids is None else len(ids)
        )

        cv2.putText(
            annotated_frame,
            f"Markers detected: {marker_count}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )


        # ------------------------------------------
        # JPEG encode frame
        # ------------------------------------------

        success, buffer = cv2.imencode(
            ".jpg",
            annotated_frame,
            [
                cv2.IMWRITE_JPEG_QUALITY,
                JPEG_QUALITY
            ]
        )

        if not success:
            continue

        frame_bytes = buffer.tobytes()


        # ------------------------------------------
        # Return MJPEG frame
        # ------------------------------------------

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + frame_bytes
            + b"\r\n"
        )


# --------------------------------------------------
# Main webpage
# --------------------------------------------------

@app.route("/")
def index():
    """
    Simple webpage displaying the live
    ArUco pose-estimation stream.
    """

    return f"""
    <!DOCTYPE html>

    <html>

        <head>
            <title>
                OAK-D Lite ArUco Pose Estimation
            </title>
        </head>

        <body>

            <h1>
                OAK-D Lite ArUco Pose Estimation
            </h1>

            <p>
                Dictionary:
                {ARUCO_DICTIONARY}
                <br>

                Marker size:
                {MARKER_SIZE_M * 1000:.0f} mm
                <br>

                Camera resolution:
                {CAMERA_WIDTH} x {CAMERA_HEIGHT}
                <br>

                Camera FPS:
                {CAMERA_FPS}
            </p>

            <img
                src="/video_feed"
                width="{CAMERA_WIDTH}"
                height="{CAMERA_HEIGHT}"
            >

        </body>

    </html>
    """


# --------------------------------------------------
# Video stream endpoint
# --------------------------------------------------

@app.route("/video_feed")
def video_feed():
    """
    Provides the MJPEG stream to the webpage.
    """

    return Response(
        generate_frames(),
        mimetype=(
            "multipart/x-mixed-replace; "
            "boundary=frame"
        )
    )


# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":

    try:

        print("\nOAK-D Lite initialized.")

        print(
            f"ArUco dictionary: "
            f"{ARUCO_DICTIONARY}"
        )

        print(
            f"Marker size: "
            f"{MARKER_SIZE_M:.3f} m"
        )

        print(
            f"Camera resolution: "
            f"{CAMERA_WIDTH} x {CAMERA_HEIGHT}"
        )

        print(
            f"Camera FPS: "
            f"{CAMERA_FPS}"
        )

        print("\nStarting ArUco pose stream...")
        print("Server running on port 5000.")
        print("Press Ctrl+C to stop.\n")

        app.run(
            host="127.0.0.1",
            port=5000,
            debug=False,
            threaded=True,
            use_reloader=False
        )

    finally:

        print("\nClosing OAK-D Lite...")

        camera.close()

        print("Camera closed.")