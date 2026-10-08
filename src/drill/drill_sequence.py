import time
from gpiozero import Servo

servo = Servo(13)

thread_pitch = 1.0 # 1mm per rotation for M6 threaded rod
motor_speed = 60 # approx speed
target_mm = 50 #38 # 30mm descent

required_rots = target_mm/thread_pitch
rots_per_sec = motor_speed / 60
duration = required_rots / rots_per_sec

def drill_sequence():
    print(f"moving {target_mm}mm requires {required_rots} rotations")
    print(f"running motor for {duration} seconds")

    servo.max()
    for i in range(int(duration)):
        print(i)
        time.sleep(1)

    print("retracting now")
    servo.mid()
    time.sleep(1)

    servo.min()
    for i in range(int(duration)):
        print(i)
        time.sleep(1)

    servo.mid()
    print("DONE!!")