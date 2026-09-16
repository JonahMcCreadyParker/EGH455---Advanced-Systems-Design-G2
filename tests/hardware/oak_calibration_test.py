from src.camera.oak_camera import OakCamera


camera = OakCamera(
    width=640,
    height=480,
    fps=15
)

try:

    camera_matrix, distortion = camera.get_rgb_calibration()

    print("Camera matrix:")
    print(camera_matrix)

    print("\nDistortion coefficients:")
    print(distortion)

finally:
    camera.close()
