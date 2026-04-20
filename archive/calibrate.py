#!/usr/bin/env python3
"""Step 2: Calibrate paper boundaries with 4-corner click."""

import cv2 as cv
import numpy as np
import json
import time
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from camera import select_camera, list_available_cameras

# Calibration state
corners = []
CALIBRATION_FILE = "calibration.json"

def mouse_callback(event, x, y, flags, param):
    """Handle mouse clicks to collect corners."""
    global corners
    if event == cv.EVENT_LBUTTONDOWN and len(corners) < 4:
        corners.append((x, y))
        print(f"Corner {len(corners)}: ({x}, {y})")

def save_calibration(corners, output_size):
    """Save calibration to JSON file."""
    data = {
        "corners": corners,
        "output_size": list(output_size)
    }
    with open(CALIBRATION_FILE, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"Saved calibration to {CALIBRATION_FILE}")

def get_perspective_transform(corners, output_size):
    """Compute perspective transform matrix."""
    src = np.array(corners, dtype=np.float32)
    dst = np.array([
        [0, 0],
        [output_size[0] - 1, 0],
        [output_size[0] - 1, output_size[1] - 1],
        [0, output_size[1] - 1]
    ], dtype=np.float32)
    return cv.getPerspectiveTransform(src, dst)

def main():
    global corners

    print("="*50)
    print("CALIBRATION")
    print("="*50)
    print("\nClick the 4 corners of your paper in this order:")
    print("  1. Top-left")
    print("  2. Top-right")
    print("  3. Bottom-right")
    print("  4. Bottom-left")
    print("\nKeys: R=reset, S=save, N=switch camera, Q=quit")
    print("="*50)

    # Select camera
    device_id = select_camera()
    cap = cv.VideoCapture(device_id)
    if not cap.isOpened():
        print("Failed to open camera!")
        return
    available = list_available_cameras()

    cap.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, 720)
    time.sleep(0.5)

    window_name = "Calibration - Click 4 corners"
    cv.namedWindow(window_name, cv.WINDOW_NORMAL)
    cv.setMouseCallback(window_name, mouse_callback)

    output_size = (800, 600)  # Size of rectified output
    transform_matrix = None

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        display = frame.copy()

        # Draw corners
        corner_labels = ["TL", "TR", "BR", "BL"]
        for i, (x, y) in enumerate(corners):
            cv.circle(display, (x, y), 8, (0, 255, 0), -1)
            cv.putText(display, corner_labels[i], (x + 10, y - 10),
                       cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Draw lines between corners
        if len(corners) >= 2:
            for i in range(len(corners) - 1):
                cv.line(display, corners[i], corners[i + 1], (0, 255, 0), 2)
            if len(corners) == 4:
                cv.line(display, corners[3], corners[0], (0, 255, 0), 2)

        # Show instructions
        if len(corners) < 4:
            text = f"Click corner {len(corners) + 1} ({corner_labels[len(corners)]})"
            cv.putText(display, text, (10, 30),
                       cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        else:
            cv.putText(display, "4 corners set! Press S to save, R to reset",
                       (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv.imshow(window_name, display)

        # Show rectified preview if we have 4 corners
        if len(corners) == 4:
            transform_matrix = get_perspective_transform(corners, output_size)
            rectified = cv.warpPerspective(frame, transform_matrix, output_size)
            cv.imshow("Rectified Preview", rectified)

        key = cv.waitKey(30) & 0xFF

        if key == ord('q') or key == 27:
            break
        elif key == ord('r'):
            corners = []
            transform_matrix = None
            cv.destroyWindow("Rectified Preview")
            print("Reset corners")
        elif key == ord('s') and len(corners) == 4:
            save_calibration(corners, output_size)
            print("\nCalibration saved! You can now run capture.py")
        elif key == ord('n') or key == ord('N'):
            if len(available) > 1:
                cap.release()
                cur_idx = available.index(device_id) if device_id in available else 0
                device_id = available[(cur_idx + 1) % len(available)]
                cap = cv.VideoCapture(device_id)
                cap.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv.CAP_PROP_FRAME_HEIGHT, 720)
                print(f"Switched to camera {device_id}")
            else:
                print("No other cameras")

    cap.release()
    cv.destroyAllWindows()

if __name__ == "__main__":
    main()
