import depthai as dai
import cv2

pipeline = dai.Pipeline()

# Create RGB camera node
cam_rgb = pipeline.create(dai.node.ColorCamera)

# Create output link from OAK device to Raspberry Pi
xout_rgb = pipeline.create(dai.node.XLinkOut)
xout_rgb.setStreamName("rgb")

# Configure camera preview
cam_rgb.setPreviewSize(640, 480)
cam_rgb.setInterleaved(False)

# Connect camera output to USB output
cam_rgb.preview.link(xout_rgb.input)

print("Starting OAK-D Lite...")

with dai.Device(pipeline) as device:

    rgb_queue = device.getOutputQueue(
        name="rgb",
        maxSize=4,
        blocking=False
    )

    print("Waiting for RGB frame...")

    frame_packet = rgb_queue.get()
    frame = frame_packet.getCvFrame()

    cv2.imwrite("oak_rgb_test.jpg", frame)

    print("Image captured successfully.")
    print("Saved as oak_rgb_test.jpg")