from src.camera.oak_camera import OakCamera


camera = OakCamera(
    width=640,
    height=480,
    fps=15
)

try:
    print("Camera started.")

    for i in range(100):
        frame = camera.get_frame()

        print(
            f"Frame {i + 1}: "
            f"{frame.shape}"
        )

finally:
    camera.close()
    print("Camera closed.")