import cv2

from flask import Flask, Response
from src.camera.oak_camera import OakCamera


# --------------------------------------------------
# Flask application
# --------------------------------------------------

app = Flask(__name__)


# --------------------------------------------------
# OAK-D Lite camera
# --------------------------------------------------

camera = OakCamera(
    width=640,
    height=480,
    fps=15
)


# --------------------------------------------------
# MJPEG frame generator
# --------------------------------------------------

def generate_frames():
    """
    Continuously retrieve RGB frames from the OAK-D Lite,
    encode them as JPEG images, and send them to the browser
    as an MJPEG stream.
    """

    while True:

        # Get OpenCV/NumPy frame from reusable camera module
        frame = camera.get_frame()

        # Encode frame as JPEG
        success, buffer = cv2.imencode(
            ".jpg",
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, 80]
        )

        # If JPEG encoding fails, skip this frame
        if not success:
            continue

        frame_bytes = buffer.tobytes()

        # Send frame using MJPEG format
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
    Simple webpage containing the live OAK-D Lite stream.
    """

    return """
    <!DOCTYPE html>

    <html>
        <head>
            <title>OAK-D Lite Stream</title>
        </head>

        <body>
            <h1>OAK-D Lite RGB Stream</h1>

            <img
                src="/video_feed"
                width="640"
                height="480"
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
    Provides the MJPEG stream used by the webpage.
    """

    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


# --------------------------------------------------
# Start web server
# --------------------------------------------------

if __name__ == "__main__":

    try:

        print("OAK-D Lite initialized.")
        print("Starting web stream...")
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