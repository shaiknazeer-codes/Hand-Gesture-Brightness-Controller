"""
Real-time Hand Gesture Screen Brightness Controller.

Uses OpenCV for webcam capture/UI, MediaPipe Tasks (HandLandmarker in VIDEO mode)
for 21-point hand landmark detection, and screen-brightness-control to adjust
the display brightness based on the pinch distance between thumb tip (4) and
index finger tip (8).
"""

import math
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import screen_brightness_control as sbc

# MediaPipe HandLandmarker model URL and local file path
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = Path(__file__).resolve().parent / "hand_landmarker.task"

# Pinch distance range (in pixels) mapped to 0% - 100% brightness
MIN_PINCH_PX = 30
MAX_PINCH_PX = 200

# Only update hardware brightness when it changes by at least this many percent
BRIGHTNESS_CHANGE_THRESHOLD = 2


def ensure_model_downloaded(model_path: Path, model_url: str) -> None:
    """Download the MediaPipe hand_landmarker.task model if not present locally."""
    if model_path.exists() and model_path.stat().st_size > 0:
        return

    print(f"Downloading hand landmarker model to {model_path}...")
    tmp_path = model_path.with_suffix(".task.tmp")
    try:
        urllib.request.urlretrieve(model_url, tmp_path)
        tmp_path.replace(model_path)
        print("Model download complete.")
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink()
        raise RuntimeError(
            f"Failed to download model from {model_url}. "
            "Check your internet connection and try again."
        ) from exc


def get_initial_brightness() -> int:
    """Read the current screen brightness for the initial UI bar, defaulting to 50%."""
    try:
        levels = sbc.get_brightness(display=0)
        if isinstance(levels, list) and levels:
            return int(levels[0])
        if isinstance(levels, (int, float)):
            return int(levels)
    except Exception:
        pass
    return 50


def set_hardware_brightness(level: int) -> bool:
    """Safely set screen brightness, returning False if unsupported on this display."""
    try:
        sbc.set_brightness(level)
        return True
    except Exception:
        return False


def draw_brightness_ui(
    frame: np.ndarray,
    brightness: int,
    hardware_supported: bool,
) -> None:
    """Draw the vertical brightness bar, percentage readout, and quit hint."""
    # Bar geometry (left side of the frame)
    bar_x1, bar_y1 = 40, 110
    bar_x2, bar_y2 = 75, 360

    # Interpolate the filled height from bottom (bar_y2) to top (bar_y1)
    fill_top = int(np.interp(brightness, [0, 100], [bar_y2, bar_y1]))

    # Outer border and filled level
    cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), (255, 255, 255), 2)
    cv2.rectangle(frame, (bar_x1, fill_top), (bar_x2, bar_y2), (0, 220, 120), cv2.FILLED)

    # Percentage readout below the bar
    cv2.putText(
        frame,
        f"{brightness}%",
        (32, bar_y2 + 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # Quit instruction at the top-left
    cv2.putText(
        frame,
        "Press Q to quit",
        (30, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # Subtle warning if OS/monitor doesn't allow software brightness control
    if not hardware_supported:
        cv2.putText(
            frame,
            "Preview mode (hardware brightness unavailable)",
            (30, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 200, 255),
            1,
            cv2.LINE_AA,
        )


def main() -> None:
    """Run the real-time hand gesture brightness controller."""
    # Step 1: Ensure the MediaPipe HandLandmarker model file exists locally
    ensure_model_downloaded(MODEL_PATH, MODEL_URL)

    # Step 2: Configure MediaPipe HandLandmarker in VIDEO mode (1 hand)
    base_options = mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH))
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
    )

    # Step 3: Open the default webcam (index 0)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print(
            "Error: Could not open the webcam (camera index 0).\n"
            "Make sure a camera is connected, not in use by another app, "
            "and that your terminal/OS has camera permission."
        )
        return

    current_brightness = get_initial_brightness()
    last_applied_brightness: int | None = None
    last_timestamp_ms = -1
    hardware_supported = True

    try:
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                # Step 4: Read a frame from the webcam
                ret, frame = cap.read()
                if not ret:
                    print("Warning: Failed to grab frame from webcam. Exiting.")
                    break

                # Mirror the frame horizontally so movements feel natural
                frame = cv2.flip(frame, 1)
                frame_height, frame_width, _ = frame.shape

                # Convert OpenCV BGR image to RGB for MediaPipe
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                # Step 5: Generate a strictly increasing integer timestamp (ms)
                timestamp_ms = int(time.monotonic() * 1000)
                if timestamp_ms <= last_timestamp_ms:
                    timestamp_ms = last_timestamp_ms + 1
                last_timestamp_ms = timestamp_ms

                # Step 6: Detect hand landmarks for the current video frame
                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                if result.hand_landmarks:
                    hand_landmarks = result.hand_landmarks[0]

                    # Landmark 4 = Thumb tip, Landmark 8 = Index finger tip
                    thumb_tip = hand_landmarks[4]
                    index_tip = hand_landmarks[8]

                    # Convert normalized [0, 1] coordinates to pixel coordinates
                    x1 = int(thumb_tip.x * frame_width)
                    y1 = int(thumb_tip.y * frame_height)
                    x2 = int(index_tip.x * frame_width)
                    y2 = int(index_tip.y * frame_height)

                    # Draw circles on both fingertips and a line connecting them
                    cv2.circle(frame, (x1, y1), 10, (255, 0, 255), cv2.FILLED)
                    cv2.circle(frame, (x2, y2), 10, (255, 0, 255), cv2.FILLED)
                    cv2.line(frame, (x1, y1), (x2, y2), (255, 0, 255), 3)

                    # Compute Euclidean distance and map [30, 200] px -> [0, 100]%
                    distance = math.hypot(x2 - x1, y2 - y1)
                    current_brightness = int(
                        round(np.interp(distance, [MIN_PINCH_PX, MAX_PINCH_PX], [0, 100]))
                    )

                    # Only update OS brightness when it changes by at least 2%
                    if (
                        last_applied_brightness is None
                        or abs(current_brightness - last_applied_brightness)
                        >= BRIGHTNESS_CHANGE_THRESHOLD
                    ):
                        hardware_supported = set_hardware_brightness(current_brightness)
                        last_applied_brightness = current_brightness

                # Step 7: Draw the live brightness bar and instructions
                draw_brightness_ui(frame, current_brightness, hardware_supported)

                # Step 8: Display the annotated frame and exit when 'q' is pressed
                cv2.imshow("Hand Gesture Brightness Controller", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        # Always release the webcam and close OpenCV windows cleanly
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
