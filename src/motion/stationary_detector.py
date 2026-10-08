import threading
import time

import cv2
import numpy as np


class StationaryDetector:
    """
    Estimates whether the camera is stationary relative
    to the surrounding visual scene.

    Uses Lucas-Kanade optical flow and the median tracked
    feature displacement between consecutive frames.

    IMPORTANT:
    Stationary does not necessarily mean landed.
    """

    def __init__(
        self,
        required_stationary_seconds=2.0,
        motion_threshold_px=0.75,
        analysis_width=320,
        analysis_height=240,
        min_tracked_points=20,
        max_frame_gap_seconds=0.5
    ):
        if required_stationary_seconds <= 0:
            raise ValueError(
                "Stationary duration must be positive."
            )

        if motion_threshold_px <= 0:
            raise ValueError(
                "Motion threshold must be positive."
            )

        if min_tracked_points < 1:
            raise ValueError(
                "Minimum tracked points must be positive."
            )

        self.required_stationary_seconds = float(
            required_stationary_seconds
        )

        self.motion_threshold_px = float(
            motion_threshold_px
        )

        self.analysis_size = (
            int(analysis_width),
            int(analysis_height)
        )

        self.min_tracked_points = int(
            min_tracked_points
        )

        self.max_frame_gap_seconds = float(
            max_frame_gap_seconds
        )

        self.lock = threading.RLock()

        self.previous_gray = None
        self.previous_time = None

        self.stationary_since = None
        self.stationary_confirmed = False

        self.last_motion_px = None
        self.tracked_points = 0
        self.consecutive_stationary_frames = 0

        self.status = "initializing"

    def update(self, frame, current_time=None):
        """
        Process an original, unannotated BGR camera frame.

        Returns the latest stationary detector state.
        """

        if current_time is None:
            current_time = time.monotonic()

        # Use a reduced image size for lower CPU usage.
        resized = cv2.resize(
            frame,
            self.analysis_size,
            interpolation=cv2.INTER_AREA
        )

        gray = cv2.cvtColor(
            resized,
            cv2.COLOR_BGR2GRAY
        )

        with self.lock:

            # Start a new comparison sequence after an
            # interruption or on the first frame.
            if (
                self.previous_gray is None
                or self.previous_time is None
                or current_time - self.previous_time
                > self.max_frame_gap_seconds
            ):
                self._reset_confirmation()
                self.previous_gray = gray
                self.previous_time = current_time
                self.status = "initializing"
                return self.get_state()

            # Detect distinctive visual features in
            # the previous frame.
            points = cv2.goodFeaturesToTrack(
                self.previous_gray,
                maxCorners=120,
                qualityLevel=0.01,
                minDistance=8,
                blockSize=7
            )

            if points is None:
                return self._invalid_frame(
                    gray,
                    current_time
                )

            # Track those points into the current frame.
            next_points, status, _ = (
                cv2.calcOpticalFlowPyrLK(
                    self.previous_gray,
                    gray,
                    points,
                    None,
                    winSize=(21, 21),
                    maxLevel=2,
                    criteria=(
                        cv2.TERM_CRITERIA_EPS
                        | cv2.TERM_CRITERIA_COUNT,
                        20,
                        0.03
                    )
                )
            )

            if next_points is None or status is None:
                return self._invalid_frame(
                    gray,
                    current_time
                )

            valid = status.reshape(-1) == 1

            old_points = points.reshape(-1, 2)[valid]
            new_points = next_points.reshape(-1, 2)[valid]

            # Exclude invalid numeric results.
            finite = (
                np.isfinite(old_points).all(axis=1)
                & np.isfinite(new_points).all(axis=1)
            )

            old_points = old_points[finite]
            new_points = new_points[finite]

            self.tracked_points = len(old_points)

            if self.tracked_points < self.min_tracked_points:
                return self._invalid_frame(
                    gray,
                    current_time
                )

            # Displacement of each tracked scene feature.
            displacement = np.linalg.norm(
                new_points - old_points,
                axis=1
            )

            # Median is more resistant to isolated moving
            # objects than a whole-frame pixel difference.
            median_motion = float(
                np.median(displacement)
            )

            self.last_motion_px = median_motion

            if median_motion <= self.motion_threshold_px:

                if self.stationary_since is None:
                    self.stationary_since = current_time

                self.consecutive_stationary_frames += 1

                stationary_duration = (
                    current_time - self.stationary_since
                )

                self.stationary_confirmed = (
                    stationary_duration
                    >= self.required_stationary_seconds
                )

                self.status = (
                    "stationary"
                    if self.stationary_confirmed
                    else "confirming"
                )

            else:
                self._reset_confirmation()

                # Preserve the measured motion for diagnostics.
                self.last_motion_px = median_motion
                self.tracked_points = len(old_points)

                self.status = "moving"

            # Update comparison baseline.
            self.previous_gray = gray
            self.previous_time = current_time

            return self.get_state()

    def _invalid_frame(self, gray, current_time):
        """
        Insufficient trustworthy visual information:
        reset confirmation rather than guessing.
        """

        self._reset_confirmation()

        self.previous_gray = gray
        self.previous_time = current_time

        self.status = "insufficient_features"

        return self.get_state()

    def _reset_confirmation(self):
        self.stationary_since = None
        self.stationary_confirmed = False
        self.consecutive_stationary_frames = 0
        self.last_motion_px = None
        self.tracked_points = 0

    def get_state(self, current_time=None):

        if current_time is None:
            current_time = time.monotonic()

        with self.lock:

            if self.stationary_since is None:
                stationary_duration = 0.0
            else:
                stationary_duration = max(
                    0.0,
                    current_time - self.stationary_since
                )

            return {
                "status": self.status,
                "stationary_confirmed":
                    self.stationary_confirmed,

                "stationary_duration_seconds":
                    round(stationary_duration, 2),

                "required_stationary_seconds":
                    self.required_stationary_seconds,

                "median_motion_px":
                    (
                        round(self.last_motion_px, 3)
                        if self.last_motion_px is not None
                        else None
                    ),

                "motion_threshold_px":
                    self.motion_threshold_px,

                "tracked_points":
                    self.tracked_points,

                "consecutive_stationary_frames":
                    self.consecutive_stationary_frames
            }