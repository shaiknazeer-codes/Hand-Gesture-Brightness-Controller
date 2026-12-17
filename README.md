# Hand Gesture Screen Brightness Controller

A beginner-friendly computer vision project that lets you control your screen brightness in real time by pinching your thumb and index finger in front of your webcam.

## How It Works

1. **Webcam Capture (OpenCV)**: Captures live video from your default webcam (`cv2.VideoCapture(0)`), flips it horizontally like a mirror, and converts frames from BGR to RGB.
2. **Hand Landmark Detection (MediaPipe Tasks)**: Uses MediaPipe's `HandLandmarker` in `RunningMode.VIDEO` to detect 21 3D hand landmarks per frame. On first run, it automatically downloads `hand_landmarker.task`.
3. **Pinch Distance Calculation**: Measures the Euclidean distance (`math.hypot`) between **Landmark 4 (Thumb Tip)** and **Landmark 8 (Index Finger Tip)**.
4. **Brightness Mapping & Control**: Maps a pinch distance of `30–200` pixels to `0%–100%` brightness using `numpy.interp`, and updates your display brightness via `screen-brightness-control` whenever it changes by at least `2%`.

## Setup

1. Activate the virtual environment:

   **Windows (PowerShell):**
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

   **macOS / Linux:**
   ```bash
   source .venv/bin/activate
   ```

2. (If setting up from scratch) Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Run

```bash
python brightness_control.py
```

- Pinch your thumb and index finger closer together to dim the screen, or spread them apart to brighten it.
- Press **`q`** in the video window to quit cleanly.

> **Note:** On some external monitors or operating systems (such as macOS), software brightness control may not be supported. If that happens, the app will still run smoothly in preview mode and show the live brightness bar on screen.
