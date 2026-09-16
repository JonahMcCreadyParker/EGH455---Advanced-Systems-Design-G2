import depthai as dai
import time


pipeline = dai.Pipeline()

cam_rgb = pipeline.create(dai.node.ColorCamera)
xout_rgb = pipeline.create(dai.node.XLinkOut)

xout_rgb.setStreamName("rgb")

cam_rgb.setPreviewSize(640, 480)
cam_rgb.setInterleaved(False)
cam_rgb.setFps(30)

cam_rgb.preview.link(xout_rgb.input)


with dai.Device(pipeline) as device:

    rgb_queue = device.getOutputQueue(
        name="rgb",
        maxSize=4,
        blocking=False
    )

    print("RGB stream started.")
    print("Press Ctrl+C to stop.")

    frame_count = 0
    start_time = time.time()
    last_report = start_time

    try:
        while True:
            packet = rgb_queue.get()
            frame = packet.getCvFrame()

            frame_count += 1

            current_time = time.time()

            if current_time - last_report >= 1.0:
                elapsed = current_time - start_time
                fps = frame_count / elapsed

                print(
                    f"FPS: {fps:.2f} | "
                    f"Frame size: {frame.shape}"
                )

                last_report = current_time

    except KeyboardInterrupt:
        print("\nStream stopped.")