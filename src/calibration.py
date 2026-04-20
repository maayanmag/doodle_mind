"""Paper boundary calibration with perspective transform."""

import json
from pathlib import Path
import cv2 as cv
import numpy as np


class PaperCalibration:
    """Interactive calibration for defining paper boundaries."""

    CALIBRATION_FILE = "config/calibration.json"

    def __init__(self, output_size: tuple[int, int] = (800, 600)):
        """Initialize calibration.

        Args:
            output_size: Size of rectified output image (width, height)
        """
        self.output_size = output_size
        self.corners: list[tuple[int, int]] = []
        self.transform_matrix: np.ndarray | None = None
        self._calibrating = False
        self._window_name = ""

    def load(self, path: Path | str = ".") -> bool:
        """Load calibration from file.

        Args:
            path: Directory containing calibration.json

        Returns:
            True if loaded successfully
        """
        filepath = Path(path) / self.CALIBRATION_FILE
        if not filepath.exists():
            return False
        try:
            with open(filepath) as f:
                data = json.load(f)
            self.corners = [tuple(c) for c in data.get("corners", [])]
            self.output_size = tuple(data.get("output_size", self.output_size))
            if len(self.corners) == 4:
                self._compute_transform()
                return True
        except Exception as e:
            print(f"[Calibration] Failed to load: {e}")
        return False

    def save(self, path: Path | str = ".") -> bool:
        """Save calibration to file.

        Args:
            path: Directory to save calibration.json

        Returns:
            True if saved successfully
        """
        if len(self.corners) != 4:
            return False
        filepath = Path(path) / self.CALIBRATION_FILE
        try:
            with open(filepath, "w") as f:
                json.dump({
                    "corners": self.corners,
                    "output_size": self.output_size
                }, f, indent=2)
            return True
        except Exception as e:
            print(f"[Calibration] Failed to save: {e}")
            return False

    def reset(self):
        """Clear current calibration."""
        self.corners = []
        self.transform_matrix = None

    def is_calibrated(self) -> bool:
        """Check if calibration is complete."""
        return self.transform_matrix is not None

    def _compute_transform(self):
        """Compute perspective transform matrix from corners."""
        if len(self.corners) != 4:
            self.transform_matrix = None
            return
        src = np.float32(self.corners)
        dst = np.float32([
            [0, 0],
            [self.output_size[0], 0],
            [self.output_size[0], self.output_size[1]],
            [0, self.output_size[1]]
        ])
        self.transform_matrix = cv.getPerspectiveTransform(src, dst)

    def apply(self, img: np.ndarray) -> np.ndarray:
        """Apply perspective transform to rectify image.

        Args:
            img: Input BGR image

        Returns:
            Rectified image, or original if not calibrated
        """
        if self.transform_matrix is None:
            return img
        return cv.warpPerspective(
            img, self.transform_matrix, self.output_size
        )

    def _mouse_callback(self, event, x, y, flags, param):
        """Handle mouse clicks during calibration."""
        if event == cv.EVENT_LBUTTONDOWN and self._calibrating:
            if len(self.corners) < 4:
                self.corners.append((x, y))
                print(f"[Calibration] Corner {len(self.corners)}/4: ({x}, {y})")
                if len(self.corners) == 4:
                    self._compute_transform()
                    self._calibrating = False
                    print("[Calibration] Complete! Press any key to continue.")

    def start_calibration(self, window_name: str):
        """Enter calibration mode for a given window.

        Args:
            window_name: Name of the OpenCV window to use
        """
        self.reset()
        self._calibrating = True
        self._window_name = window_name
        cv.setMouseCallback(window_name, self._mouse_callback)
        print("[Calibration] Click the 4 corners of the paper:")
        print("  1. Top-left")
        print("  2. Top-right")
        print("  3. Bottom-right")
        print("  4. Bottom-left")

    def is_calibrating(self) -> bool:
        """Check if currently in calibration mode."""
        return self._calibrating

    def draw_overlay(self, img: np.ndarray) -> np.ndarray:
        """Draw calibration overlay on image.

        Args:
            img: Input BGR image

        Returns:
            Image with calibration overlay
        """
        vis = img.copy()

        # Draw existing corners
        for i, (x, y) in enumerate(self.corners):
            cv.circle(vis, (x, y), 8, (0, 255, 0), -1)
            cv.putText(vis, str(i + 1), (x + 10, y - 10),
                       cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Draw lines between corners
        if len(self.corners) >= 2:
            for i in range(len(self.corners) - 1):
                cv.line(vis, self.corners[i], self.corners[i + 1],
                        (0, 255, 0), 2)
            if len(self.corners) == 4:
                cv.line(vis, self.corners[3], self.corners[0],
                        (0, 255, 0), 2)

        # Draw instructions
        if self._calibrating:
            remaining = 4 - len(self.corners)
            text = f"Click corner {len(self.corners) + 1}/4"
            cv.putText(vis, text, (10, 30),
                       cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        elif self.is_calibrated():
            cv.putText(vis, "Calibrated", (10, 30),
                       cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        return vis
