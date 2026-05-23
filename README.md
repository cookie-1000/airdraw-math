# AirDraw Math

AirDraw Math is a webcam-based handwriting interface for writing simple math expressions in the air. It uses MediaPipe hand landmarks for gesture tracking, OpenCV for drawing and UI overlays, and Tesseract OCR for equation recognition.

## Features

- Draw with a thumb-middle pinch while the index finger stays as the cursor.
- Cooldown frames after pen-down and pen-up to avoid stray pinch-motion strokes.
- Smoothed cursor motion, ghost trail, commit flash, undo, and auto-recognition countdown.
- Local OCR preprocessing with thresholding and dilation before Tesseract recognition.

## Controls

| Key / Gesture | Action |
| --- | --- |
| Thumb + middle pinch | Draw |
| Space | Toggle drawing |
| Z | Undo last stroke/symbol |
| R | Recognize equation |
| C | Clear canvas |
| G | Toggle grid |
| Q / Esc | Quit |

## Setup

Install Python dependencies:

```bash
pip install opencv-python mediapipe numpy pytesseract
```

Install the Tesseract engine separately if you want live OCR. On macOS with Homebrew:

```bash
brew install tesseract
```

## Run

```bash
python3 Main.py
```

The app opens your default webcam and shows the drawing zone. Write large, clear symbols for best recognition.
