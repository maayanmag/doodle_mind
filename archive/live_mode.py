#!/usr/bin/env python3
"""
LIVE MODE - Continuous real-time stroke analysis with machine opposition simulation.

Press R to toggle machine response (accumulates over time)
Press K to clear accumulated machine strokes
Press Q to quit
"""

import cv2 as cv
import numpy as np
import json
import time
import os
from collections import deque
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

CALIBRATION_FILE = "calibration.json"

# Buffer settings
BUFFER_DURATION = 2.5  # seconds of history
DELAY_MIN = 0.5
DELAY_MAX = 1.5
SAMPLE_INTERVAL = 0.033  # ~30fps sampling


@dataclass
class StrokeSnapshot:
    """A snapshot of stroke state at a point in time."""
    timestamp: float
    endpoints: List[Tuple[int, int]]
    contour_points: List[Tuple[int, int]]  # Sample points along strokes
    centroid: Optional[Tuple[float, float]]


class TemporalBuffer:
    """Maintains a rolling buffer of stroke snapshots."""

    def __init__(self, duration: float = 2.5):
        self.duration = duration
        self.snapshots: deque = deque()

    def add(self, endpoints: List[Tuple[int, int]], contour_points: List[Tuple[int, int]]):
        """Add a new snapshot."""
        now = time.time()

        # Compute centroid from all points
        all_points = endpoints + contour_points
        if all_points:
            cx = sum(p[0] for p in all_points) / len(all_points)
            cy = sum(p[1] for p in all_points) / len(all_points)
            centroid = (cx, cy)
        else:
            centroid = None

        self.snapshots.append(StrokeSnapshot(
            timestamp=now,
            endpoints=endpoints.copy(),
            contour_points=contour_points.copy(),
            centroid=centroid
        ))

        # Remove old snapshots
        cutoff = now - self.duration
        while self.snapshots and self.snapshots[0].timestamp < cutoff:
            self.snapshots.popleft()

    def get_delayed_snapshot(self, delay: float) -> Optional[StrokeSnapshot]:
        """Get snapshot from 'delay' seconds ago."""
        if not self.snapshots:
            return None

        target_time = time.time() - delay
        best = None
        best_diff = float('inf')

        for snap in self.snapshots:
            diff = abs(snap.timestamp - target_time)
            if diff < best_diff:
                best_diff = diff
                best = snap

        return best

    def get_motion_vector(self, delay: float, window: float = 0.4) -> Optional[Tuple[float, float]]:
        """Compute motion vector from 'delay' seconds ago."""
        if len(self.snapshots) < 2:
            return None

        now = time.time()
        t_start = now - delay - window
        t_end = now - delay

        start_snap = None
        end_snap = None

        for snap in self.snapshots:
            if snap.centroid is None:
                continue
            if snap.timestamp <= t_start:
                start_snap = snap
            if snap.timestamp <= t_end:
                end_snap = snap

        if start_snap is None or end_snap is None:
            return None
        if start_snap.centroid is None or end_snap.centroid is None:
            return None

        dx = end_snap.centroid[0] - start_snap.centroid[0]
        dy = end_snap.centroid[1] - start_snap.centroid[1]

        length = np.sqrt(dx*dx + dy*dy)
        if length < 3:
            return None

        return (dx / length, dy / length)

    def get_line_direction_at(self, delay: float) -> Optional[Tuple[float, float]]:
        """Get dominant line direction from delayed snapshot."""
        snap = self.get_delayed_snapshot(delay)
        if snap is None or len(snap.contour_points) < 10:
            return None

        # Use PCA on contour points to find dominant direction
        points = np.array(snap.contour_points, dtype=np.float32)
        mean = np.mean(points, axis=0)
        centered = points - mean

        # Covariance matrix
        cov = np.cov(centered.T)
        if cov.shape != (2, 2):
            return None

        # Eigenvectors
        eigenvalues, eigenvectors = np.linalg.eig(cov)
        idx = np.argmax(eigenvalues)
        direction = eigenvectors[:, idx]

        return (float(direction[0]), float(direction[1]))


class MachineDrawing:
    """Accumulates machine-drawn strokes over time - with pen lift capability."""

    def __init__(self):
        self.completed_strokes: List[List[Tuple[int, int]]] = []  # Finished strokes
        self.pending_strokes: List[List[Tuple[int, int]]] = []  # Strokes waiting to draw
        self.current_stroke: List[Tuple[int, int]] = []  # Currently drawing
        self.current_target_points: List[Tuple[int, int]] = []  # Points to reach in current stroke
        self.draw_speed = 250  # pixels per second
        self.pen_down = False

    def clear(self):
        """Clear all accumulated strokes."""
        self.completed_strokes = []
        self.pending_strokes = []
        self.current_stroke = []
        self.current_target_points = []
        self.pen_down = False

    def add_stroke(self, points: List[Tuple[int, int]]):
        """Add a new separate stroke (pen will lift before this)."""
        if len(points) >= 2:
            self.pending_strokes.append(points)

    def update(self, dt: float):
        """Update drawing progress - animate stroke drawing with pen lifts."""
        # If not currently drawing, start next pending stroke
        if not self.pen_down:
            if self.pending_strokes:
                self.current_target_points = self.pending_strokes.pop(0)
                self.current_stroke = [self.current_target_points.pop(0)]
                self.pen_down = True
            return

        # Drawing in progress
        if not self.current_target_points:
            # Finished current stroke - pen up
            if len(self.current_stroke) >= 2:
                self.completed_strokes.append(self.current_stroke.copy())
            self.current_stroke = []
            self.pen_down = False
            return

        # Animate drawing
        pixels_to_draw = self.draw_speed * dt

        while pixels_to_draw > 0 and self.current_target_points:
            current_pos = self.current_stroke[-1]
            target_pos = self.current_target_points[0]

            dx = target_pos[0] - current_pos[0]
            dy = target_pos[1] - current_pos[1]
            dist = np.sqrt(dx*dx + dy*dy)

            if dist <= pixels_to_draw:
                self.current_stroke.append(target_pos)
                self.current_target_points.pop(0)
                pixels_to_draw -= dist
            else:
                ratio = pixels_to_draw / dist
                new_x = int(current_pos[0] + dx * ratio)
                new_y = int(current_pos[1] + dy * ratio)
                self.current_stroke.append((new_x, new_y))
                pixels_to_draw = 0

    def draw(self, img):
        """Draw all accumulated strokes on image."""
        yellow = (0, 255, 255)
        yellow_dark = (0, 200, 200)

        # Draw completed strokes
        for stroke in self.completed_strokes:
            if len(stroke) >= 2:
                pts = np.array(stroke, dtype=np.int32).reshape((-1, 1, 2))
                cv.polylines(img, [pts], False, yellow, 2, cv.LINE_AA)
                # Mark start point (where we picked up from human drawing)
                cv.circle(img, stroke[0], 4, (0, 255, 0), -1)

        # Draw current stroke in progress
        if len(self.current_stroke) >= 2:
            pts = np.array(self.current_stroke, dtype=np.int32).reshape((-1, 1, 2))
            cv.polylines(img, [pts], False, yellow, 3, cv.LINE_AA)

            # Draw "pen" position
            last_pt = self.current_stroke[-1]
            cv.circle(img, last_pt, 6, yellow, -1)
            cv.circle(img, last_pt, 6, (255, 255, 255), 2)

        # Show pending strokes as ghosted
        for stroke in self.pending_strokes:
            if len(stroke) >= 2:
                pts = np.array(stroke, dtype=np.int32).reshape((-1, 1, 2))
                cv.polylines(img, [pts], False, (0, 100, 100), 1, cv.LINE_AA)


def load_calibration():
    """Load calibration from JSON file."""
    if not os.path.exists(CALIBRATION_FILE):
        return None, None

    with open(CALIBRATION_FILE, 'r') as f:
        data = json.load(f)

    corners = [tuple(c) for c in data["corners"]]
    output_size = tuple(data["output_size"])

    src = np.array(corners, dtype=np.float32)
    dst = np.array([
        [0, 0],
        [output_size[0] - 1, 0],
        [output_size[0] - 1, output_size[1] - 1],
        [0, output_size[1] - 1]
    ], dtype=np.float32)

    matrix = cv.getPerspectiveTransform(src, dst)
    return matrix, output_size


def fast_process(img):
    """Fast processing - optimized for real-time."""
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    blur = cv.GaussianBlur(gray, (5, 5), 0)

    # Adaptive threshold works better for varying lighting
    thresh = cv.adaptiveThreshold(
        blur, 255,
        cv.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv.THRESH_BINARY_INV,
        11, 2
    )

    # Clear borders
    border = 5
    thresh[:border, :] = 0
    thresh[-border:, :] = 0
    thresh[:, :border] = 0
    thresh[:, -border:] = 0

    # Cleanup - remove noise, keep strokes
    kernel = np.ones((2, 2), np.uint8)
    clean = cv.morphologyEx(thresh, cv.MORPH_OPEN, kernel)
    clean = cv.morphologyEx(clean, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    return clean


def extract_stroke_features(binary_img) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """Extract endpoints and sample points along strokes."""
    # Find contours
    contours, _ = cv.findContours(binary_img, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)

    endpoints = []
    contour_points = []

    for contour in contours:
        area = cv.contourArea(contour)
        if area < 30:  # Lower threshold to catch thin lines
            continue

        # Sample points along contour
        for i in range(0, len(contour), 5):
            pt = contour[i][0]
            contour_points.append((int(pt[0]), int(pt[1])))

        # For thin strokes (lines), find actual endpoints
        # Use convexity defects or contour extremes
        if len(contour) > 10:
            # Get bounding box aspect ratio
            x, y, w, h = cv.boundingRect(contour)
            aspect = max(w, h) / (min(w, h) + 1)

            if aspect > 2:  # Elongated shape - likely a line
                # Find the two most distant points (line endpoints)
                pts = contour.reshape(-1, 2)
                max_dist = 0
                ep1, ep2 = pts[0], pts[-1]

                # Sample to find most distant pair
                step = max(1, len(pts) // 20)
                for i in range(0, len(pts), step):
                    for j in range(i + step, len(pts), step):
                        d = np.sqrt((pts[i][0] - pts[j][0])**2 + (pts[i][1] - pts[j][1])**2)
                        if d > max_dist:
                            max_dist = d
                            ep1, ep2 = pts[i], pts[j]

                for pt in [ep1, ep2]:
                    pt_int = (int(pt[0]), int(pt[1]))
                    if all(np.sqrt((pt_int[0]-e[0])**2 + (pt_int[1]-e[1])**2) > 12 for e in endpoints):
                        endpoints.append(pt_int)
            else:
                # More compact shape - use extremes
                left = tuple(contour[contour[:, :, 0].argmin()][0])
                right = tuple(contour[contour[:, :, 0].argmax()][0])
                top = tuple(contour[contour[:, :, 1].argmin()][0])
                bottom = tuple(contour[contour[:, :, 1].argmax()][0])

                for pt in [left, right, top, bottom]:
                    pt_int = (int(pt[0]), int(pt[1]))
                    if all(np.sqrt((pt_int[0]-e[0])**2 + (pt_int[1]-e[1])**2) > 12 for e in endpoints):
                        endpoints.append(pt_int)

    return endpoints, contour_points


def generate_machine_response(
    buffer: TemporalBuffer,
    img_shape: Tuple[int, int],
    machine_drawing: MachineDrawing
):
    """
    Generate intelligent machine opposition strokes.

    Strategy: Pick an endpoint from human drawing, continue it briefly
    (cooperation/memory), then break with a perpendicular stroke (rupture).
    Each intervention is a SEPARATE stroke - pen lifts between them.
    """

    # Get delayed state
    delay = np.random.uniform(DELAY_MIN, DELAY_MAX)
    delayed_snap = buffer.get_delayed_snapshot(delay)

    if delayed_snap is None:
        return

    # Need endpoints to respond to
    if not delayed_snap.endpoints:
        return

    # Pick an endpoint to respond to
    start_point = delayed_snap.endpoints[np.random.randint(len(delayed_snap.endpoints))]
    sx, sy = float(start_point[0]), float(start_point[1])

    # Get direction at this point (from motion or line direction)
    motion = buffer.get_motion_vector(delay, window=0.5)
    line_dir = buffer.get_line_direction_at(delay)

    if motion:
        dx, dy = motion
    elif line_dir:
        dx, dy = line_dir
    else:
        # Estimate direction from nearby contour points
        if delayed_snap.contour_points:
            nearby = [(p[0] - sx, p[1] - sy) for p in delayed_snap.contour_points
                      if np.sqrt((p[0]-sx)**2 + (p[1]-sy)**2) < 50]
            if nearby:
                avg_dx = sum(p[0] for p in nearby) / len(nearby)
                avg_dy = sum(p[1] for p in nearby) / len(nearby)
                length = np.sqrt(avg_dx**2 + avg_dy**2)
                if length > 1:
                    dx, dy = avg_dx / length, avg_dy / length
                else:
                    dx, dy = 1.0, 0.0
            else:
                dx, dy = 1.0, 0.0
        else:
            dx, dy = 1.0, 0.0

    # === STROKE 1: Continuation (cooperation/memory) ===
    # Continue in the same direction briefly, with slight organic variation
    continuation_points = [(int(sx), int(sy))]
    current_x, current_y = sx, sy

    num_segments = np.random.randint(2, 4)
    total_continuation = np.random.uniform(30, 70)
    segment_length = total_continuation / num_segments

    for i in range(num_segments):
        # Slight angle variation for organic feel
        angle_var = np.random.uniform(-0.15, 0.15)
        cos_a, sin_a = np.cos(angle_var), np.sin(angle_var)
        dir_x = dx * cos_a - dy * sin_a
        dir_y = dx * sin_a + dy * cos_a

        current_x += dir_x * segment_length
        current_y += dir_y * segment_length

        # Clamp to image bounds
        current_x = max(15, min(img_shape[1] - 15, current_x))
        current_y = max(15, min(img_shape[0] - 15, current_y))

        continuation_points.append((int(current_x), int(current_y)))

    # Add continuation as separate stroke
    machine_drawing.add_stroke(continuation_points)

    # === STROKE 2: Rupture (perpendicular break) ===
    # Pen lifts, moves to near end of continuation, draws perpendicular cross

    # Start the crossing stroke from near the end of continuation
    cross_start_x = current_x + np.random.uniform(-10, 10)
    cross_start_y = current_y + np.random.uniform(-10, 10)

    # Perpendicular direction (randomly left or right)
    if np.random.random() > 0.5:
        perp_x, perp_y = -dy, dx
    else:
        perp_x, perp_y = dy, -dx

    # Add some randomness to crossing angle (not perfectly perpendicular)
    angle_offset = np.random.uniform(-0.4, 0.4)
    cos_a, sin_a = np.cos(angle_offset), np.sin(angle_offset)
    cross_dx = perp_x * cos_a - perp_y * sin_a
    cross_dy = perp_x * sin_a + perp_y * cos_a

    # Crossing stroke length
    cross_length = np.random.uniform(60, 120)

    # Build crossing stroke points with slight curve
    cross_points = [(int(cross_start_x), int(cross_start_y))]
    cx, cy = cross_start_x, cross_start_y

    num_cross_segments = np.random.randint(2, 4)
    seg_len = cross_length / num_cross_segments

    for i in range(num_cross_segments):
        # Slight curve as it crosses
        curve = np.random.uniform(-0.1, 0.1)
        cos_c, sin_c = np.cos(curve), np.sin(curve)
        step_dx = cross_dx * cos_c - cross_dy * sin_c
        step_dy = cross_dx * sin_c + cross_dy * cos_c

        cx += step_dx * seg_len
        cy += step_dy * seg_len

        cx = max(15, min(img_shape[1] - 15, cx))
        cy = max(15, min(img_shape[0] - 15, cy))

        cross_points.append((int(cx), int(cy)))

    # Add crossing as separate stroke
    machine_drawing.add_stroke(cross_points)


def draw_live_indicator(img, response_active: bool):
    """Draw LIVE indicator."""
    pulse = int((np.sin(time.time() * 5) + 1) * 60)
    red = (0, 0, 140 + pulse)

    cv.circle(img, (25, 25), 8, red, -1)
    cv.circle(img, (25, 25), 8, (255, 255, 255), 1)
    cv.putText(img, "LIVE", (42, 32), cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    if response_active:
        cv.putText(img, "RESPONSE ON", (110, 32), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)


def draw_analysis_overlay(img, endpoints, contour_points, buffer: TemporalBuffer):
    """Draw analysis visualization."""
    # Draw contour points (small, subtle)
    for pt in contour_points[::3]:  # Every 3rd point
        cv.circle(img, pt, 1, (100, 100, 100), -1)

    # Draw endpoints
    for pt in endpoints:
        cv.circle(img, pt, 5, (0, 255, 0), -1)
        cv.circle(img, pt, 5, (255, 255, 255), 1)

    # Draw motion trail
    if len(buffer.snapshots) > 1:
        trail_points = []
        for snap in list(buffer.snapshots)[-30:]:  # Last 30 snapshots
            if snap.centroid:
                trail_points.append((int(snap.centroid[0]), int(snap.centroid[1])))

        if len(trail_points) > 1:
            for i in range(len(trail_points) - 1):
                alpha = (i + 1) / len(trail_points)
                color = (int(50 + 150 * alpha), int(50 + 100 * alpha), int(200 * alpha))
                cv.line(img, trail_points[i], trail_points[i + 1], color, 1, cv.LINE_AA)


def find_working_cameras():
    """Find all working camera indices."""
    working = []
    print("Scanning cameras...")
    for i in range(5):
        cap = cv.VideoCapture(i)
        if cap.isOpened():
            time.sleep(0.3)
            ret, frame = cap.read()
            if ret and frame is not None:
                h, w = frame.shape[:2]
                working.append((i, w, h))
                print(f"  Camera {i}: {w}x{h}")
            cap.release()
    return working


def open_camera(device_id):
    """Open camera with optimized settings."""
    cap = cv.VideoCapture(device_id)
    if not cap.isOpened():
        return None

    cap.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv.CAP_PROP_FPS, 30)
    cap.set(cv.CAP_PROP_BUFFERSIZE, 1)

    time.sleep(0.5)

    # Verify it works
    for _ in range(5):
        ret, frame = cap.read()
        if ret and frame is not None:
            return cap
        time.sleep(0.1)

    cap.release()
    return None


def main():
    print("="*50)
    print("LIVE MODE - Real-time Analysis & Response")
    print("="*50)
    print("\nControls:")
    print("  R = Toggle machine response (accumulates)")
    print("  K = Clear machine strokes")
    print("  N = Next camera")
    print("  Q = Quit")
    print("="*50)

    # Load calibration
    matrix, output_size = load_calibration()
    if matrix is None:
        print("ERROR: No calibration found. Run calibrate.py first.")
        return

    print(f"Calibration loaded: {output_size}")

    # Find all working cameras
    working_cameras = find_working_cameras()
    if not working_cameras:
        print("\nNo cameras found!")
        return

    print(f"\nFound {len(working_cameras)} camera(s): {[c[0] for c in working_cameras]}")

    # Let user pick if multiple cameras
    if len(working_cameras) > 1:
        print("\nEnter camera index to use (or press Enter for first):")
        user_input = input("> ").strip()
        if user_input:
            current_camera_idx = int(user_input)
        else:
            current_camera_idx = working_cameras[0][0]
    else:
        current_camera_idx = working_cameras[0][0]

    # Initialize
    buffer = TemporalBuffer(duration=BUFFER_DURATION)
    machine_drawing = MachineDrawing()
    last_sample_time = 0
    last_response_time = 0
    response_interval = 0.8

    # Open selected camera
    cap = open_camera(current_camera_idx)
    if cap is None:
        print(f"Failed to open camera {current_camera_idx}")
        return

    print(f"Using camera {current_camera_idx}")

    window_name = "LIVE MODE"
    cv.namedWindow(window_name, cv.WINDOW_NORMAL)

    response_active = False
    last_frame_time = time.time()
    available_indices = [c[0] for c in working_cameras]

    print("\nLive mode running...")

    while True:
        # Flush buffer by reading multiple frames (reduces latency)
        for _ in range(2):
            cap.grab()

        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        now = time.time()
        dt = now - last_frame_time
        last_frame_time = now

        # Apply calibration
        rectified = cv.warpPerspective(frame, matrix, output_size)
        display = rectified.copy()

        # Fast processing
        binary = fast_process(rectified)
        endpoints, contour_points = extract_stroke_features(binary)

        # Update buffer
        if now - last_sample_time >= SAMPLE_INTERVAL:
            buffer.add(endpoints, contour_points)
            last_sample_time = now

        # Draw analysis overlay
        draw_analysis_overlay(display, endpoints, contour_points, buffer)

        # Handle machine response
        if response_active:
            # Generate new response periodically
            if now - last_response_time >= response_interval:
                generate_machine_response(buffer, rectified.shape[:2], machine_drawing)
                last_response_time = now

            # Update drawing animation
            machine_drawing.update(dt)

        # Draw machine strokes
        machine_drawing.draw(display)

        # Draw UI
        draw_live_indicator(display, response_active)

        # Stats
        cv.putText(display, f"Cam {current_camera_idx}", (output_size[0] - 130, 25),
                   cv.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
        cv.putText(display, f"Endpoints: {len(endpoints)}", (output_size[0] - 130, 45),
                   cv.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
        cv.putText(display, f"FPS: {1/max(dt, 0.001):.0f}", (output_size[0] - 130, 65),
                   cv.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
        cv.putText(display, "R=response K=clear N=cam Q=quit", (10, output_size[1] - 10),
                   cv.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)

        cv.imshow(window_name, display)

        # Handle keys
        key = cv.waitKey(1) & 0xFF

        if key == ord('q') or key == 27:
            break
        elif key == ord('r'):
            response_active = not response_active
            if response_active:
                last_response_time = now
                print("  Response ON")
            else:
                print("  Response OFF")
        elif key == ord('k'):
            machine_drawing.clear()
            print("  Cleared machine strokes")
        elif key == ord('n'):
            # Switch to next camera
            if len(available_indices) > 1:
                current_pos = available_indices.index(current_camera_idx) if current_camera_idx in available_indices else -1
                next_pos = (current_pos + 1) % len(available_indices)
                next_idx = available_indices[next_pos]

                print(f"  Switching to camera {next_idx}...")
                cap.release()
                cap = open_camera(next_idx)
                if cap:
                    current_camera_idx = next_idx
                    print(f"  Now using camera {current_camera_idx}")
                else:
                    print(f"  Failed, reopening camera {current_camera_idx}")
                    cap = open_camera(current_camera_idx)

    cap.release()
    cv.destroyAllWindows()
    print("\nLive mode ended.")


if __name__ == "__main__":
    main()
