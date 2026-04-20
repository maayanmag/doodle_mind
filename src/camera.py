"""Camera interface for capturing RGB frames.

Uses OpenCV VideoCapture which works with most cameras including
RealSense when native drivers are installed.
"""

import cv2 as cv
import numpy as np


def list_available_cameras(max_check: int = 5) -> list[int]:
    """Check which camera indices are available.

    Args:
        max_check: Maximum device index to check

    Returns:
        List of available camera device indices
    """
    available = []
    for i in range(max_check):
        cap = cv.VideoCapture(i)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                available.append(i)
            cap.release()
    return available


def list_cameras_with_info(max_check: int = 5) -> list[dict]:
    """List cameras with resolution info for user selection."""
    cameras = []
    for i in range(max_check):
        cap = cv.VideoCapture(i)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                w = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
                cameras.append({"id": i, "width": w, "height": h})
            cap.release()
    return cameras


def select_camera(max_check: int = 5) -> int:
    """Interactive camera selector. Returns device id."""
    cameras = list_cameras_with_info(max_check)
    if not cameras:
        print("No cameras found!")
        return 0
    if len(cameras) == 1:
        c = cameras[0]
        print(f"Using camera {c['id']} ({c['width']}x{c['height']})")
        return c["id"]

    print("\nAvailable cameras:")
    for i, c in enumerate(cameras):
        print(f"  [{i}] Device {c['id']} — {c['width']}x{c['height']}")
    print()
    while True:
        try:
            choice = input(f"Select camera (0-{len(cameras)-1}): ").strip()
            idx = int(choice)
            if 0 <= idx < len(cameras):
                c = cameras[idx]
                print(f"Using camera {c['id']} ({c['width']}x{c['height']})")
                return c["id"]
        except (ValueError, EOFError):
            pass
        print("Invalid choice, try again.")


class Camera:
    """Interface for camera capture using OpenCV."""

    def __init__(self, device_id: int = 0, width: int = 640, height: int = 480):
        """Initialize camera configuration.

        Args:
            device_id: Camera device index (0 for default camera)
            width: Desired frame width in pixels
            height: Desired frame height in pixels
        """
        self.device_id = device_id
        self.width = width
        self.height = height
        self.cap: cv.VideoCapture | None = None

    def start(self) -> bool:
        """Start the camera stream.

        Returns:
            True if started successfully, False otherwise
        """
        try:
            self.cap = cv.VideoCapture(self.device_id)
            if not self.cap.isOpened():
                print(f"[Camera] Failed to open device {self.device_id}")
                return False

            # Set resolution
            self.cap.set(cv.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv.CAP_PROP_FRAME_HEIGHT, self.height)

            # Read actual resolution
            actual_w = int(self.cap.get(cv.CAP_PROP_FRAME_WIDTH))
            actual_h = int(self.cap.get(cv.CAP_PROP_FRAME_HEIGHT))
            print(f"[Camera] Opened device {self.device_id} at {actual_w}x{actual_h}")

            return True
        except Exception as e:
            print(f"[Camera] Failed to start: {e}")
            self.cap = None
            return False

    def get_frame(self) -> np.ndarray | None:
        """Capture and return the current RGB frame.

        Returns:
            BGR image as numpy array, or None if capture failed
        """
        if self.cap is None:
            return None
        try:
            ret, frame = self.cap.read()
            if not ret or frame is None:
                return None
            return frame
        except Exception as e:
            print(f"[Camera] Frame capture failed: {e}")
            return None

    def stop(self):
        """Stop the camera stream and release resources."""
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
        return False


# Alias for backward compatibility
RealSenseCamera = Camera
