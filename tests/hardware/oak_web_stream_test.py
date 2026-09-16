import depthai as dai
import cv2

from flask import Flask, Response


app = Flask(__name__)


# --------------------------------------------------
# DepthAI pipeline
# --------------------------------------------------

pipeline = dai.Pipeline()

cam_rgb = pipeline.create(dai.node.ColorCamera)
xout_rgb = pipeline.create(dai.node.XLinkOut)

xout_rgb.setStreamName("rgb")

cam_rgb.setPreviewSize(640, 480)
cam_rgb.setInterleaved(False)

# Lower than 30 FPS initially to reduce USB/network load
cam_rgb.setFps(15)

cam_rgb.preview.link(xout_rgb.input)


# --------------------------------------------------
# Start OAK-D Lite
# --------------------------------------------------

device = dai.Device(pipeline)

rgb_queue = device.getOutputQueue(
    name="rgb",
    maxSize=4,
    blocking=False
)


# --------------------------------------------------
# Video generator
# --------------------------------------------------

def generate_frames():

    while True:

        packet = rgb_queue.get()
        frame = packet.getCvFrame()

        # Convert OpenCV frame into JPEG
        success, buffer = cv2.imencode(
            ".jpg",
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, 80]
        )

        if not success:
            continue

        frame_bytes = buffer.tobytes()

        # Send JPEG as part of an MJPEG stream
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + frame_bytes
            + b"\r\n"
        )


# --------------------------------------------------
# Web pages
# --------------------------------------------------

@app.route("/")
def index():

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

        print("Starting OAK-D Lite web stream...")
        print("Server running on port 5000.")

        app.run(
            host="127.0.0.1",
            port=5000,
            debug=False,
            threaded=True,
            use_reloader=False
        )

    finally:

        device.close()