import os
import sqlite3
import subprocess
import threading
import time

from datetime import datetime


# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

VIDEO_DIR = os.path.join(
    BASE_DIR,
    "video"
)

DATABASE_PATH = os.path.join(
    BASE_DIR,
    "historical.db"
)

TAIP_VIDEO_URL = (
    "http://127.0.0.1:5001/video_feed"
)

# 5 minute video files
VIDEO_SEGMENT_SECONDS = 300


# =========================================================
# RECORDER STATE
# =========================================================

recorder_running = False
recorder_thread = None


# =========================================================
# DATABASE
# =========================================================

def initialise_video_database():

    os.makedirs(
        VIDEO_DIR,
        exist_ok=True
    )

    connection = sqlite3.connect(
        DATABASE_PATH
    )

    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS video_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            filepath TEXT NOT NULL,
            start_timestamp TEXT NOT NULL,
            end_timestamp TEXT,
            duration REAL
        )
    """)

    connection.commit()
    connection.close()

    print(
        "Historical video database ready"
    )


# =========================================================
# CREATE VIDEO RECORD
# =========================================================

def create_video_record(
    filename,
    filepath,
    start_timestamp
):

    connection = sqlite3.connect(
        DATABASE_PATH
    )

    cursor = connection.cursor()

    cursor.execute(
        """
        INSERT INTO video_history (
            filename,
            filepath,
            start_timestamp
        )
        VALUES (?, ?, ?)
        """,
        (
            filename,
            filepath,
            start_timestamp
        )
    )

    record_id = cursor.lastrowid

    connection.commit()
    connection.close()

    return record_id


# =========================================================
# FINISH VIDEO RECORD
# =========================================================

def finish_video_record(
    record_id,
    end_timestamp,
    duration
):

    connection = sqlite3.connect(
        DATABASE_PATH
    )

    cursor = connection.cursor()

    cursor.execute(
        """
        UPDATE video_history
        SET
            end_timestamp = ?,
            duration = ?
        WHERE id = ?
        """,
        (
            end_timestamp,
            duration,
            record_id
        )
    )

    connection.commit()
    connection.close()


# =========================================================
# RECORD ONE VIDEO SEGMENT
# =========================================================

def record_video_segment():

    start_time = datetime.now()

    timestamp_string = (
        start_time.strftime(
            "%Y-%m-%d_%H-%M-%S"
        )
    )

    filename = (
        f"video_{timestamp_string}.mp4"
    )

    filepath = os.path.join(
        VIDEO_DIR,
        filename
    )

    start_timestamp = (
        start_time.isoformat(
            timespec="seconds"
        )
    )

    print(
        f"Starting historical video: "
        f"{filename}"
    )

    record_id = create_video_record(
        filename,
        filepath,
        start_timestamp
    )

        # =====================================================
    # FFMPEG
    # =====================================================

    command = [
        "ffmpeg",
        "-y",

        # Read input at real-time speed
        "-re",

        "-i",
        TAIP_VIDEO_URL,

        # Record configured duration
        "-t",
        str(VIDEO_SEGMENT_SECONDS),

        "-an",

        # Force normal 25 FPS output
        "-r",
        "25",

        "-c:v",
        "libx264",

        "-preset",
        "ultrafast",

        "-crf",
        "23",

        "-pix_fmt",
        "yuv420p",

        "-movflags",
        "+faststart",

        filepath
    ]

    process_start = time.time()

    try:

        result = subprocess.run(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )

        duration = (
            time.time()
            - process_start
        )

        end_time = datetime.now()

        end_timestamp = (
            end_time.isoformat(
                timespec="seconds"
            )
        )

        finish_video_record(
            record_id,
            end_timestamp,
            duration
        )

        if result.returncode == 0:

            print(
                f"Finished historical video: "
                f"{filename} "
                f"({duration:.1f}s)"
            )

        else:

            print(
                "FFmpeg historical recording "
                f"failed with code "
                f"{result.returncode}"
            )

    except Exception as error:

        print(
            f"Historical video error: "
            f"{error}"
        )


# =========================================================
# RECORDER LOOP
# =========================================================

def recorder_loop():

    global recorder_running

    print(
        "Historical video recorder started"
    )

    while recorder_running:

        try:

            record_video_segment()

        except Exception as error:

            print(
                f"Video recorder error: "
                f"{error}"
            )

            time.sleep(5)

    print(
        "Historical video recorder stopped"
    )


# =========================================================
# START RECORDER
# =========================================================

def start_video_recorder():

    global recorder_running
    global recorder_thread

    if recorder_running:
        return

    initialise_video_database()

    recorder_running = True

    recorder_thread = threading.Thread(
        target=recorder_loop,
        daemon=True
    )

    recorder_thread.start()
