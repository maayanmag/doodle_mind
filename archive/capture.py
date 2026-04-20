#!/usr/bin/env python3
"""Main capture application for Subconscious Scribble Collaborator.

Usage:
    python src/capture.py

Controls:
    SPACE   - Capture and analyze scribble
    C       - Enter calibration mode (click 4 corners)
    R       - Reset calibration
    N       - Switch to next camera
    Q / ESC - Quit
"""

import sys
from datetime import datetime
from pathlib import Path
import cv2 as cv
import numpy as np


from camera import Camera, list_available_cameras
from calibration import PaperCalibration
from processing import ScribbleProcessor
from analysis import ScribbleAnalyzer, ScribbleMetrics


class CaptureApp:
    """Main application for capturing and analyzing scribbles."""

    WINDOW_NAME = "Scribble Capture"
    CAPTURES_DIR = "captures"

    def __init__(self, project_root: Path | str = ".", device_id: int | None = None):
        """Initialize the capture application.

        Args:
            project_root: Root directory of the project
            device_id: Camera device index (None for auto-detect)
        """
        self.project_root = Path(project_root)
        self.available_cameras = list_available_cameras()
        if not self.available_cameras:
            self.available_cameras = [0]  # Fallback
        self.camera_index = 0  # Index into available_cameras list
        if device_id is not None and device_id in self.available_cameras:
            self.camera_index = self.available_cameras.index(device_id)
        self.camera = Camera(device_id=self.available_cameras[self.camera_index], width=1280, height=720)
        self.calibration = PaperCalibration(output_size=(800, 600))
        self.processor = ScribbleProcessor()
        self.analyzer = ScribbleAnalyzer()
        self.session_num = 1
        self.session_dir: Path | None = None

    def _switch_camera(self):
        """Switch to the next available camera."""
        if len(self.available_cameras) <= 1:
            print("[Camera] No other cameras available")
            return

        self.camera.stop()
        self.camera_index = (self.camera_index + 1) % len(self.available_cameras)
        new_device_id = self.available_cameras[self.camera_index]
        print(f"[Camera] Switching to camera {new_device_id}...")
        self.camera = Camera(device_id=new_device_id, width=1280, height=720)
        if not self.camera.start():
            print(f"[Camera] Failed to start camera {new_device_id}, trying next...")
            self._switch_camera()

    def _ensure_session_dir(self) -> Path:
        """Create and return the current session directory."""
        captures_dir = self.project_root / self.CAPTURES_DIR
        captures_dir.mkdir(exist_ok=True)

        # Find next session number
        existing = list(captures_dir.glob("session_*"))
        if existing:
            nums = []
            for d in existing:
                try:
                    nums.append(int(d.name.split("_")[1]))
                except (ValueError, IndexError):
                    pass
            if nums:
                self.session_num = max(nums) + 1

        self.session_dir = captures_dir / f"session_{self.session_num:03d}"
        self.session_dir.mkdir(exist_ok=True)
        return self.session_dir

    def _save_capture(self, raw_img: np.ndarray, vis_img: np.ndarray,
                      metrics: ScribbleMetrics) -> tuple[Path, Path, Path]:
        """Save captured images and analysis.

        Returns:
            Tuple of (raw_path, vis_path, json_path)
        """
        session_dir = self._ensure_session_dir()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = f"scribble_{timestamp}"

        raw_path = session_dir / f"{base_name}.png"
        vis_path = session_dir / f"{base_name}_processed.png"
        json_path = session_dir / f"{base_name}_analysis.json"

        cv.imwrite(str(raw_path), raw_img)
        cv.imwrite(str(vis_path), vis_img)
        with open(json_path, "w") as f:
            f.write(metrics.to_json())

        return raw_path, vis_path, json_path

    def _draw_help(self, img: np.ndarray) -> np.ndarray:
        """Draw help text overlay on image."""
        vis = img.copy()
        cam_info = f"Cam {self.available_cameras[self.camera_index]}"
        if len(self.available_cameras) > 1:
            cam_info += f" ({self.camera_index + 1}/{len(self.available_cameras)})"
        help_lines = [
            f"SPACE: Capture | C: Calibrate | R: Reset | N: Next Camera | Q: Quit | {cam_info}"
        ]
        y = img.shape[0] - 20
        for line in help_lines:
            cv.putText(vis, line, (10, y),
                       cv.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            y -= 20
        return vis

    def run(self):
        """Run the main capture loop."""
        print("\n" + "=" * 50)
        print("SUBCONSCIOUS SCRIBBLE COLLABORATOR - Phase 0")
        print("=" * 50)
        print(f"\nAvailable cameras: {self.available_cameras}")
        print(f"Using camera: {self.available_cameras[self.camera_index]}")
        print("\nControls:")
        print("  SPACE   - Capture and analyze scribble")
        print("  C       - Calibrate paper boundaries")
        print("  R       - Reset calibration")
        print("  N       - Switch to next camera")
        print("  Q / ESC - Quit")
        print()

        # Try to load existing calibration
        if self.calibration.load(self.project_root):
            print("[Calibration] Loaded from file")
        else:
            print("[Calibration] No calibration found. Press C to calibrate.")

        # Start camera
        if not self.camera.start():
            print("[Error] Could not start camera. Exiting.")
            return 1

        print("[Camera] Started successfully")
        print()

        cv.namedWindow(self.WINDOW_NAME, cv.WINDOW_NORMAL)
        cv.resizeWindow(self.WINDOW_NAME, 800, 600)
        cv.moveWindow(self.WINDOW_NAME, 100, 100)
        cv.waitKey(1)

        try:
            while True:
                # Get frame
                frame = self.camera.get_frame()
                if frame is None:
                    continue

                # Apply calibration if available
                if self.calibration.is_calibrated():
                    display_frame = self.calibration.apply(frame)
                else:
                    display_frame = frame.copy()

                # Draw overlays
                if self.calibration.is_calibrating():
                    display_frame = self.calibration.draw_overlay(frame)
                else:
                    display_frame = self._draw_help(display_frame)
                    if self.calibration.is_calibrated():
                        cv.putText(display_frame, "Calibrated", (10, 30),
                                   cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                cv.imshow(self.WINDOW_NAME, display_frame)

                # Handle keys
                key = cv.waitKey(1) & 0xFF

                if key == ord('q') or key == 27:  # Q or ESC
                    break

                elif key == ord('c'):  # Calibrate
                    self.calibration.start_calibration(self.WINDOW_NAME)

                elif key == ord('r'):  # Reset calibration
                    self.calibration.reset()
                    print("[Calibration] Reset")

                elif key == ord('n'):  # Next camera
                    self._switch_camera()

                elif key == ord(' '):  # Space - Capture
                    self._handle_capture(frame)

        finally:
            self.camera.stop()
            cv.destroyAllWindows()

        print("\nGoodbye!")
        return 0

    def _handle_capture(self, frame: np.ndarray):
        """Handle capture key press."""
        print("\n[Capture] Processing...")

        # Apply calibration to get paper-only view
        if self.calibration.is_calibrated():
            img = self.calibration.apply(frame)
        else:
            img = frame.copy()
            print("[Warning] No calibration - using full frame")

        # Process
        processed = self.processor.process(img)

        # Analyze
        metrics = self.analyzer.analyze(processed)
        self.analyzer.print_summary(metrics)

        # Create visualization
        vis = self.processor.create_visualization(
            img, processed, metrics.endpoints, metrics.junctions
        )

        # Save
        raw_path, vis_path, json_path = self._save_capture(img, vis, metrics)
        print(f"[Saved] {raw_path.name}")
        print(f"[Saved] {vis_path.name}")
        print(f"[Saved] {json_path.name}")

        # Also save calibration if it exists
        if self.calibration.is_calibrated():
            self.calibration.save(self.project_root)


def main():
    # Determine project root (parent of src/)
    script_dir = Path(__file__).parent
    project_root = script_dir.parent

    # Check for --test flag to use test image instead of camera
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        return run_test_mode(project_root)

    # Check for --check flag to just verify camera works (no GUI)
    if len(sys.argv) > 1 and sys.argv[1] == "--check":
        return run_camera_check()

    app = CaptureApp(project_root)
    return app.run()


def run_camera_check():
    """Check if camera works without opening GUI."""
    print("\n" + "=" * 50)
    print("SUBCONSCIOUS SCRIBBLE COLLABORATOR - Phase 0")
    print("=" * 50)
    print("\nControls:")
    print("  SPACE   - Capture and analyze scribble")
    print("  C       - Calibrate paper boundaries")
    print("  R       - Reset calibration")
    print("  Q / ESC - Quit")
    print()
    print("[Calibration] No calibration found. Press C to calibrate.")

    camera = Camera(device_id=0, width=640, height=480)
    if camera.start():
        print("[Camera] Started successfully")
        frame = camera.get_frame()
        if frame is not None:
            print(f"[Camera] Captured test frame: {frame.shape}")
        camera.stop()
        print("\nCamera check passed!")
        return 0
    else:
        print("[Error] Could not start camera.")
        return 1


def run_test_mode(project_root: Path):
    """Run processing pipeline on a test image (no camera needed)."""
    print("\n" + "=" * 50)
    print("TEST MODE - Processing Pipeline Verification")
    print("=" * 50)

    # Create a synthetic test image with scribble-like marks
    test_img = np.ones((600, 800, 3), dtype=np.uint8) * 255  # White background

    # Draw some scribble-like lines
    cv.line(test_img, (100, 300), (400, 200), (0, 0, 0), 3)
    cv.line(test_img, (400, 200), (500, 350), (0, 0, 0), 3)
    cv.line(test_img, (500, 350), (700, 280), (0, 0, 0), 3)
    cv.ellipse(test_img, (300, 400), (80, 50), 30, 0, 270, (0, 0, 0), 3)
    cv.line(test_img, (200, 500), (350, 450), (0, 0, 0), 3)
    cv.line(test_img, (350, 450), (400, 520), (0, 0, 0), 3)

    print("\n[Test] Created synthetic scribble image")

    # Process
    processor = ScribbleProcessor()
    processed = processor.process(test_img)
    print("[Test] Processing complete")

    # Analyze
    analyzer = ScribbleAnalyzer()
    metrics = analyzer.analyze(processed)
    analyzer.print_summary(metrics)

    # Create visualization
    vis = processor.create_visualization(
        test_img, processed, metrics.endpoints, metrics.junctions
    )

    # Save test outputs
    captures_dir = project_root / "captures" / "test"
    captures_dir.mkdir(parents=True, exist_ok=True)

    raw_path = captures_dir / "test_scribble.png"
    vis_path = captures_dir / "test_scribble_processed.png"
    json_path = captures_dir / "test_scribble_analysis.json"

    cv.imwrite(str(raw_path), test_img)
    cv.imwrite(str(vis_path), vis)
    with open(json_path, "w") as f:
        f.write(metrics.to_json())

    print(f"\n[Saved] {raw_path}")
    print(f"[Saved] {vis_path}")
    print(f"[Saved] {json_path}")

    # Show images
    cv.imshow("Test Scribble", test_img)
    cv.imshow("Processed", vis)
    print("\nPress any key to close windows...")
    cv.waitKey(0)
    cv.destroyAllWindows()

    print("\nTest complete!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
