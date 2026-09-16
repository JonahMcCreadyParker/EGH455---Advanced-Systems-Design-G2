import cv2

from flask import Flask, Response

from src.camera.oak_camera import OakCamera
from src.aruco.aruco_detector import ArucoDetector


# --------------------------------------------------
# Configuration
# --------------------------------------------------

ARUCO_DICTIONARY = "DICT_4X4_50"
# IMPORTANT:
# Replace this with the actual dictionary used by
# the supplied EGH455 markers once confirmed.


# --------------------------------------------------
# Flask application
# --------------------------------------------------

app = Flask(__name__)


# --------------------------------------------------
# Camera
# --------------------------------------------------

camera = OakCamera(
    width=640,
    height=480,
    fps=15
)


# --------------------------------------------------
# ArUco detector
# --------------------------------------------------

aruco_detector = ArucoDetector(
    dictionary_name=ARUCO_DICTIONARY
)


# --------------------------------------------------
# MJPEG generator
# --------------------------------------------------

def generate_frames():

    while True:

        # Get RGB frame from OAK-D Lite
        frame = camera.get_frame()

        # Detect ArUco markers
        corners, ids, rejected = aruco_detector.detect(frame)

        # Draw markers onto image
        annotated_frame = aruco_detector.annotate(
            frame,
            corners,
            ids
        )

        # Display number of detections
        marker_count = 0 if ids is None else len(ids)

        cv2.putText(
            annotated_frame,
            f"Markers detected: {marker_count}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        # JPEG encode
        success, buffer = cv2.imencode(
            ".jpg",
            annotated_frame,
            [cv2.IMWRITE_JPEG_QUALITY, 80]
        )

        if not success:
            continue

        frame_bytes = buffer.tobytes()

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + frame_bytes
            + b"\r\n"
        )


# --------------------------------------------------
# Web page
# --------------------------------------------------

@app.route("/")
def index():

    return """
    <!DOCTYPE html>

    <html>
        <head>
            <title>OAK-D Lite ArUco Detection</title>
        </head>

        <body>

            <h1>OAK-D Lite ArUco Detection</h1>

            <img
                src="/video_feed"
                width="640"
                height="480"
            >

        </body>
    </html>
    """


# --------------------------------------------------
# Video endpoint
# --------------------------------------------------

@app.route("/video_feed")
def video_feed():

    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


# --------------------------------------------------
# Run server
# --------------------------------------------------

if __name__ == "__main__":

    try:

        print("OAK-D Lite initialized.")
        print(
            f"ArUco dictionary: {ARUCO_DICTIONARY}"
        )
        print("Starting ArUco detection stream...")
        print("Server running on port 5000.")
        print("Press Ctrl+C to stop.")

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
