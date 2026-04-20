#!/usr/bin/env python3
"""The Straightener — bureaucratic stamp intervention.

For every human red scribble, the robot places one short straight
black "stamp" line nearby at a quantized angle.  Human draws in RED,
robot draws in BLACK.

Controls:
    N       - Switch camera
    C       - Start/reset calibration (3 points)
    SPACE   - Stamp next unstamped scribble, then park
    R       - Reset stamped tracking (re-stamp all)
    WASD    - Manual robot adjustment
    Q / ESC - Quit (parks robot)
"""

import cv2 as cv
import numpy as np
import sys
import os
import math
import json
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from camera import Camera, list_available_cameras, select_camera
from processing import ScribbleProcessor
from analysis import ScribbleAnalyzer
from calibration import PaperCalibration
from robot import SerialConnection, RobotProtocol

# Files
ALIGNMENT_FILE = "config/alignment.json"
ROBOT_CAL_FILE = "config/robot_calibration.json"

# Calibration requires at least 3 click-to-servo point pairs; more = more accurate
NUM_CALIBRATION_POINTS = 3


class PixelToRobotTransform:
    """Transforms pixel coordinates to robot servo values using calibration points."""

    def __init__(self):
        self.pixel_points = []
        self.robot_points = []
        self.calibrated = False
        self.transform_base = None
        self.transform_elbow = None

    def add_point(self, pixel: tuple, robot: tuple):
        self.pixel_points.append(pixel)
        self.robot_points.append(robot)
        if len(self.pixel_points) >= 3:
            self._compute_transform()

    def _compute_transform(self):
        if len(self.pixel_points) < 3:
            return
        n = len(self.pixel_points)
        src = np.array(self.pixel_points[:n], dtype=np.float32)
        dst_base = np.array([[p[0]] for p in self.robot_points[:n]], dtype=np.float32)
        dst_elbow = np.array([[p[1]] for p in self.robot_points[:n]], dtype=np.float32)
        src_aug = np.hstack([src, np.ones((n, 1))])
        self.transform_base, _, _, _ = np.linalg.lstsq(src_aug, dst_base, rcond=None)
        self.transform_elbow, _, _, _ = np.linalg.lstsq(src_aug, dst_elbow, rcond=None)
        self.calibrated = True
        self._validate_calibration()

    def _validate_calibration(self):
        if not self.calibrated:
            return
        for i, (px, py) in enumerate(self.pixel_points):
            base_us, elbow_us = self.pixel_to_robot(px, py)
            expected_base, expected_elbow = self.robot_points[i]
            err_b = abs(base_us - expected_base)
            err_e = abs(elbow_us - expected_elbow)
            if err_b > 50 or err_e > 50:
                print(f"  WARNING: cal point {i+1} roundtrip error: "
                      f"B={err_b} E={err_e}")
        cx = np.mean([p[0] for p in self.pixel_points])
        cy = np.mean([p[1] for p in self.pixel_points])
        b, e = self.pixel_to_robot(cx, cy)
        if b <= 400 or b >= 2600 or e <= 400 or e >= 2600:
            print(f"  WARNING: centroid ({cx:.0f},{cy:.0f}) -> ({b},{e}) near limits!")
        else:
            print(f"  Calibration OK — centroid -> B={b} E={e}")

    def pixel_to_robot(self, px: float, py: float) -> tuple:
        if not self.calibrated:
            return (1550, 1600)
        pt = np.array([[px, py, 1]], dtype=np.float32).T
        base_us = int(np.dot(self.transform_base.T, pt)[0, 0])
        elbow_us = int(np.dot(self.transform_elbow.T, pt)[0, 0])
        base_us = max(400, min(2600, base_us))
        elbow_us = max(400, min(2600, elbow_us))
        return (base_us, elbow_us)

    def is_reachable(self, px: float, py: float, tolerance: int = 80) -> bool:
        if not self.calibrated:
            return False
        pt = np.array([[px, py, 1]], dtype=np.float32).T
        base_us = int(np.dot(self.transform_base.T, pt)[0, 0])
        elbow_us = int(np.dot(self.transform_elbow.T, pt)[0, 0])
        return (400 - tolerance <= base_us <= 2600 + tolerance and
                400 - tolerance <= elbow_us <= 2600 + tolerance)

    def save(self, filepath: str):
        data = {
            "pixel_points": self.pixel_points,
            "robot_points": self.robot_points,
            "transform_base": self.transform_base.tolist() if self.transform_base is not None else None,
            "transform_elbow": self.transform_elbow.tolist() if self.transform_elbow is not None else None,
        }
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

    def load(self, filepath: str) -> bool:
        try:
            with open(filepath) as f:
                data = json.load(f)
            self.pixel_points = [tuple(p) for p in data.get("pixel_points", [])]
            self.robot_points = [tuple(p) for p in data.get("robot_points", [])]
            if data.get("transform_base"):
                self.transform_base = np.array(data["transform_base"])
                self.transform_elbow = np.array(data["transform_elbow"])
                self.calibrated = True
            return self.calibrated
        except Exception:
            return False

    def reset(self):
        self.pixel_points = []
        self.robot_points = []
        self.calibrated = False
        self.transform_base = None
        self.transform_elbow = None


class RobotAlignmentApp:
    """Live analysis with robot line continuation."""

    WINDOW_NAME = "Robot Alignment - Live Analysis"

    def __init__(self):
        # Camera
        # Camera — interactive selection at startup
        selected_id = select_camera()
        self.available_cameras = list_available_cameras()
        if selected_id in self.available_cameras:
            self.camera_index = self.available_cameras.index(selected_id)
        else:
            self.camera_index = 0
        self.camera: Camera = None

        # Vision — tuned for live camera
        self.processor = ScribbleProcessor(
            blur_kernel=(5, 5),
            adaptive_block_size=25,
            adaptive_c=4,
            morph_kernel_size=3,
            min_component_area=30,
        )
        self.analyzer = ScribbleAnalyzer()
        self.paper_cal = PaperCalibration(output_size=(800, 600))

        # Robot
        self.conn: SerialConnection = None
        self.protocol: RobotProtocol = None
        self.robot_connected = False
        self.current_base = 1550
        self.current_elbow = 1600

        # Pixel-to-robot transform
        self.transform = PixelToRobotTransform()

        # State
        self.mode = "live"  # live, calibrating, continuing
        self.cal_point_index = 0
        self.last_endpoints = []
        self.last_skeleton = None

        # Temporal smoothing to reduce flickering
        self.clean_accum = None  # accumulator for the binary image
        self.smooth_alpha = 0.15  # EMA decay (lower = more smoothing, less flicker)

        # Click-based calibration
        self.mouse_click = None  # (x, y) of last click in display coords

        # Planned robot draw path (shown as overlay while continuing)
        self.planned_line = None  # ((x1,y1), (x2,y2)) or None

        # Straightener state
        self.stamped_centroids = []  # centroids already stamped
        self.stamped_rects = []     # bounding rects (x,y,w,h) of stamped scribbles
        self.last_scribbles = []     # latest detected red scribbles
        self.show_red_mask = False   # toggle with M key

        # Load robot calibration for servo limits
        self.robot_cal = self._load_robot_cal()

    def _mouse_callback(self, event, x, y, flags, param):
        """Capture mouse clicks for click-based calibration."""
        if event == cv.EVENT_LBUTTONDOWN:
            self.mouse_click = (x, y)

    def _load_robot_cal(self) -> dict:
        """Load robot calibration."""
        try:
            with open(ROBOT_CAL_FILE) as f:
                return json.load(f)
        except:
            return {
                "base_center": 1550,
                "elbow_center": 1600,
                "lift_up": 1800,
                "lift_down": 2450,
            }

    def start_camera(self) -> bool:
        """Start camera."""
        device_id = self.available_cameras[self.camera_index]
        self.camera = Camera(device_id=device_id, width=1280, height=720)
        return self.camera.start()

    def switch_camera(self):
        """Switch to next camera."""
        if len(self.available_cameras) <= 1:
            print("No other cameras")
            return
        if self.camera:
            self.camera.stop()
        self.camera_index = (self.camera_index + 1) % len(self.available_cameras)
        self.camera = Camera(device_id=self.available_cameras[self.camera_index], width=1280, height=720)
        self.camera.start()
        print(f"Switched to camera {self.available_cameras[self.camera_index]}")

    def connect_robot(self) -> bool:
        """Connect to robot."""
        print("Connecting to robot...")
        port = SerialConnection.find_esp32()
        if not port:
            print("ESP32 not found")
            return False

        self.conn = SerialConnection(port)
        if not self.conn.connect():
            print("Connection failed")
            return False

        self.protocol = RobotProtocol(self.conn)
        self.robot_connected = True

        # Get current position (best-effort)
        try:
            resp = self.protocol.get_position()
            if resp.success:
                self.current_base = resp.get("B", 1550)
                self.current_elbow = resp.get("E", 1600)
        except Exception:
            pass

        # Show ESP32 calibration (best-effort)
        try:
            self.conn.flush_input()
            cal_resp = self.protocol.get_calibration()
            if cal_resp.success:
                print(f"  ESP32 cal: lift_up={cal_resp.get('LU')} "
                      f"lift_down={cal_resp.get('LD')} "
                      f"park=({cal_resp.get('PB')},{cal_resp.get('PE')})")
        except Exception:
            pass

        # Sync park values from JSON → ESP32 EEPROM
        try:
            pb = self.robot_cal.get("park_base")
            pe = self.robot_cal.get("park_elbow")
            if pb is not None and pe is not None:
                self.conn.flush_input()
                time.sleep(0.05)
                self.conn.send(f"CAL PARK_BASE {pb}")
                time.sleep(0.05)
                self.conn.flush_input()
                self.conn.send(f"CAL PARK_ELBOW {pe}")
                time.sleep(0.05)
                self.conn.flush_input()
                self.conn.send("SAVE")
                print(f"  Synced park to ESP32: B={pb} E={pe}")
        except Exception as e:
            print(f"  Park sync warning: {e}")

        self.conn.flush_input()
        print(f"Robot connected at {port}")
        return True

    def move_robot_to(self, base_us: int, elbow_us: int, duration_ms: int = 500) -> bool:
        """Smooth interpolated move — blocks until ESP32 completes."""
        if not self.robot_connected:
            return False
        # Clear stale data, then give extra timeout for long moves
        self.conn.flush_input()
        old_timeout = self.conn._serial.timeout
        self.conn._serial.timeout = max(3.0, duration_ms / 1000.0 + 1.5)
        try:
            resp = self.protocol.move(base_us, elbow_us, duration_ms)
        except Exception as e:
            print(f"MOVE exception: {e}")
            resp = type('R', (), {'success': False, 'error': str(e)})()
        finally:
            self.conn._serial.timeout = old_timeout
        self.current_base = base_us
        self.current_elbow = elbow_us
        if not resp.success:
            print(f"MOVE warning: {resp.error}")
        return resp.success

    def set_servo_direct(self, channel: int, us: int):
        """Instant servo set — fire-and-forget, zero latency (for WASD)."""
        if not self.robot_connected:
            return
        us = max(400, min(2600, us))  # clamp to valid servo range
        self.conn.send_nowait(f"SERVO {channel} {us}")
        if channel == 0:
            self.current_base = us
        elif channel == 1:
            self.current_elbow = us

    def pen_up(self):
        """Lift pen (fire-and-forget — instant on ESP32)."""
        if self.robot_connected:
            self.conn.send_nowait("LIFT UP")

    def pen_down(self):
        """Lower pen (fire-and-forget — instant on ESP32)."""
        if self.robot_connected:
            self.conn.send_nowait("LIFT DOWN")

    def process_frame(self, frame: np.ndarray) -> dict:
        """Process frame with temporal smoothing and arm filtering."""
        processed = self.processor.process(frame)

        # --- Temporal smoothing on the binary clean image ---
        clean = processed['clean']
        clean_f = clean.astype(np.float32)
        if (self.clean_accum is None
                or self.clean_accum.shape != clean_f.shape):
            self.clean_accum = clean_f.copy()
        else:
            cv.accumulateWeighted(clean_f, self.clean_accum, self.smooth_alpha)
        stable = (self.clean_accum > 128).astype(np.uint8) * 255

        # --- Filter out border-touching blobs (robot arm) ---
        h, w = stable.shape
        border = 6
        num_labels, labels, stats, _ = cv.connectedComponentsWithStats(
            stable, connectivity=8)
        for i in range(1, num_labels):
            x0 = stats[i, cv.CC_STAT_LEFT]
            y0 = stats[i, cv.CC_STAT_TOP]
            bw = stats[i, cv.CC_STAT_WIDTH]
            bh = stats[i, cv.CC_STAT_HEIGHT]
            if x0 <= border or y0 <= border or x0 + bw >= w - border or y0 + bh >= h - border:
                stable[labels == i] = 0

        # Recompute skeleton and contours from the stabilised image
        skeleton = cv.ximgproc.thinning(stable)
        contours, _ = cv.findContours(
            stable, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        processed['clean'] = stable
        processed['skeleton'] = skeleton
        processed['contours'] = list(contours)

        metrics = self.analyzer.analyze(processed)

        self.last_endpoints = metrics.endpoints
        self.last_skeleton = processed.get('skeleton')

        return {
            'skeleton': processed.get('skeleton'),
            'contours': processed.get('contours'),
            'endpoints': metrics.endpoints,
            'junctions': metrics.junctions,
            'orientation': metrics.dominant_orientation_degrees,
        }

    def _trace_skeleton_direction(self, skeleton, endpoint, trace_len=25):
        """Follow the skeleton from an endpoint to get the local tangent."""
        ex, ey = endpoint
        h, w = skeleton.shape

        visited = set()
        visited.add((ex, ey))
        path = [(ex, ey)]
        current = (ex, ey)

        for _ in range(trace_len):
            cx, cy = current
            neighbors = []
            for dx in range(-1, 2):
                for dy in range(-1, 2):
                    if dx == 0 and dy == 0:
                        continue
                    nx, ny = cx + dx, cy + dy
                    if ((nx, ny) not in visited
                            and 0 <= nx < w and 0 <= ny < h
                            and skeleton[ny, nx] > 0):
                        neighbors.append((nx, ny))
            if not neighbors:
                break
            # Prefer continuing in the same direction
            if len(path) >= 2:
                prev = path[-2]
                dx0 = cx - prev[0]
                dy0 = cy - prev[1]
                best = max(neighbors,
                           key=lambda n: (n[0] - cx) * dx0 + (n[1] - cy) * dy0)
            else:
                best = neighbors[0]
            visited.add(best)
            path.append(best)
            current = best

        if len(path) < 3:
            return None

        far = path[-1]
        dx = ex - far[0]
        dy = ey - far[1]
        return math.degrees(math.atan2(dy, dx))

    # ------------------------------------------------------------------
    # Straightener: red scribble detection
    # ------------------------------------------------------------------

    def detect_red_scribbles(self, frame):
        """Detect red scribbles on the paper (human draws in red)."""
        hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)

        # Red wraps around in HSV — wide range to catch various red pens
        mask1 = cv.inRange(hsv, np.array([0, 40, 40]), np.array([15, 255, 255]))
        mask2 = cv.inRange(hsv, np.array([155, 40, 40]), np.array([180, 255, 255]))
        red_mask = mask1 | mask2

        # Only CLOSE (bridge gaps in thin strokes) — no OPEN (kills thin lines)
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
        red_mask = cv.morphologyEx(red_mask, cv.MORPH_CLOSE, kernel)

        # Remove border-touching blobs (arm, edge noise)
        h, w = red_mask.shape
        border = 8
        num_labels, labels, stats, _ = cv.connectedComponentsWithStats(
            red_mask, connectivity=8)
        for i in range(1, num_labels):
            x0 = stats[i, cv.CC_STAT_LEFT]
            y0 = stats[i, cv.CC_STAT_TOP]
            bw = stats[i, cv.CC_STAT_WIDTH]
            bh = stats[i, cv.CC_STAT_HEIGHT]
            if (x0 <= border or y0 <= border
                    or x0 + bw >= w - border or y0 + bh >= h - border):
                red_mask[labels == i] = 0

        contours, _ = cv.findContours(
            red_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

        scribbles = []
        for cnt in contours:
            area = cv.contourArea(cnt)
            if area < 50:
                continue
            M = cv.moments(cnt)
            if M["m00"] == 0:
                continue
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            bx, by, bw, bh = cv.boundingRect(cnt)

            # Check if this scribble overlaps with any already-stamped region
            already_stamped = False
            for sx, sy, sw, sh in self.stamped_rects:
                # Expand stamped rect by 30px margin for robustness
                margin = 30
                if (bx < sx + sw + margin and bx + bw > sx - margin and
                        by < sy + sh + margin and by + bh > sy - margin):
                    already_stamped = True
                    break
            if not already_stamped:
                already_stamped = any(
                    math.hypot(cx - scx, cy - scy) < max(80, math.sqrt(area))
                    for scx, scy in self.stamped_centroids
                )

            # Dominant direction from central moments
            mu20, mu02, mu11 = M['mu20'], M['mu02'], M['mu11']
            angle_rad = 0.5 * math.atan2(2 * mu11, mu20 - mu02)
            angle_deg = math.degrees(angle_rad)
            if angle_deg < 0:
                angle_deg += 180
            angle_deg = self._quantize_angle(angle_deg)

            scribbles.append({
                'centroid': (cx, cy),
                'contour': cnt,
                'area': area,
                'angle': angle_deg,
                'stamped': already_stamped,
            })

        return scribbles, red_mask

    @staticmethod
    def _quantize_angle(angle_deg):
        """Snap angle to nearest approved value: 0, 45, 90, 135."""
        approved = [0, 45, 90, 135]
        angle_deg = angle_deg % 180
        return min(approved,
                   key=lambda a: min(abs(angle_deg - a),
                                     180 - abs(angle_deg - a)))

    # ------------------------------------------------------------------
    # Straightener: overlay
    # ------------------------------------------------------------------

    def draw_straightener_overlay(self, display, scribbles, red_mask):
        """Draw detected red scribbles with stamp indicators."""
        h, w = display.shape[:2]

        for scr in scribbles:
            cnt = scr['contour']
            cx, cy = scr['centroid']
            angle = scr['angle']

            if scr['stamped']:
                cv.drawContours(display, [cnt], -1, (128, 128, 128), 2)
                cv.circle(display, (cx, cy), 5, (128, 128, 128), -1)
            elif (self.transform.calibrated and
                  not self.transform.is_reachable(cx, cy)):
                # Unreachable: red X marker
                cv.drawContours(display, [cnt], -1, (0, 0, 180), 2)
                cv.drawMarker(display, (cx, cy), (0, 0, 255),
                              cv.MARKER_TILTED_CROSS, 16, 2)
            else:
                # Unstamped: bright cyan outline + direction arrow
                cv.drawContours(display, [cnt], -1, (255, 255, 0), 3)
                cv.circle(display, (cx, cy), 7, (0, 255, 255), -1)
                arrow_len = 30
                dir_rad = math.radians(angle)
                ax = int(cx + arrow_len * math.cos(dir_rad))
                ay = int(cy + arrow_len * math.sin(dir_rad))
                cv.arrowedLine(display, (cx, cy), (ax, ay),
                               (0, 255, 255), 2)

        # Planned stamp line (brown/orange)
        if self.planned_line is not None:
            p1, p2 = self.planned_line
            cv.line(display, p1, p2, (0, 100, 200), 4)
            cv.circle(display, p1, 6, (0, 100, 200), -1)
            cv.circle(display, p2, 6, (0, 100, 200), -1)

        # Green check-marks on stamped centroids
        for sx, sy in self.stamped_centroids:
            cv.drawMarker(display, (sx, sy), (0, 180, 0),
                          cv.MARKER_TILTED_CROSS, 14, 2)

        n_total = len(scribbles)
        n_unstamped = sum(1 for s in scribbles if not s['stamped'])
        cv.putText(display, f"Scribbles: {n_total}  Unstamped: {n_unstamped}",
                   (10, h - 30), cv.FONT_HERSHEY_SIMPLEX, 0.45,
                   (200, 200, 200), 1)

    # ------------------------------------------------------------------
    # Straightener: stamp one scribble
    # ------------------------------------------------------------------

    def _draw_straight_line(self, start_px, end_px, duration_ms=1500):
        """Draw a straight line by interpolating in pixel (Cartesian) space.

        Generates waypoints along the straight line on paper, converts
        each to servo values — this produces a physically straight line
        instead of the arc you get from joint-space interpolation.
        """
        sx, sy = start_px
        ex, ey = end_px
        segments = 10
        seg_dur = duration_ms // segments
        for i in range(1, segments + 1):
            t = i / segments
            px = sx + (ex - sx) * t
            py = sy + (ey - sy) * t
            b, e = self.transform.pixel_to_robot(px, py)
            self.conn.send_nowait(f"MOVE {b} {e} {seg_dur}")
            time.sleep(seg_dur / 1000.0)
        # Lift pen IMMEDIATELY after last segment
        self.conn.send_nowait("LIFT UP")
        b_end, e_end = self.transform.pixel_to_robot(ex, ey)
        self.current_base = b_end
        self.current_elbow = e_end

    def stamp_scribble(self, scribble):
        """Draw ONE short straight stamp near a scribble."""
        if not self.robot_connected or not self.transform.calibrated:
            print("Not ready")
            return

        cx, cy = scribble['centroid']
        angle = scribble['angle']
        area = scribble['area']

        # Stamp length proportional to scribble size, with generous minimum
        scribble_size_px = math.sqrt(area)
        stamp_len_px = max(100, min(200, scribble_size_px * 1.5))

        # Stamp centered on the scribble centroid
        half = stamp_len_px / 2
        dir_rad = math.radians(angle)
        s_px = int(cx - half * math.cos(dir_rad))
        s_py = int(cy - half * math.sin(dir_rad))
        e_px = int(cx + half * math.cos(dir_rad))
        e_py = int(cy + half * math.sin(dir_rad))

        self.planned_line = ((s_px, s_py), (e_px, e_py))
        self._refresh_display()
        time.sleep(0.5)

        # Check reachability BEFORE attempting move
        if not self.transform.is_reachable(s_px, s_py) or \
           not self.transform.is_reachable(e_px, e_py):
            bs, es = self.transform.pixel_to_robot(s_px, s_py)
            be, ee = self.transform.pixel_to_robot(e_px, e_py)
            print(f"[stamp] SKIP — ({cx},{cy}) unreachable "
                  f"start=B{bs}/E{es} end=B{be}/E{ee}")
            self.stamped_centroids.append((cx, cy))
            bx, by, bw, bh = cv.boundingRect(scribble['contour'])
            self.stamped_rects.append((bx, by, bw, bh))
            self.planned_line = None
            self.mode = "live"
            return

        base_s, elbow_s = self.transform.pixel_to_robot(s_px, s_py)
        base_e, elbow_e = self.transform.pixel_to_robot(e_px, e_py)

        print(f"[stamp] centroid=({cx},{cy}) area={area:.0f} "
              f"stamp_len={stamp_len_px:.0f}px angle={angle} "
              f"servo start=B{base_s}/E{elbow_s} end=B{base_e}/E{elbow_e}")

        self.mode = "stamping"

        # Pen up, then glide to start position (2s, cosine-eased)
        self.conn.flush_input()
        self.pen_up()
        time.sleep(0.2)
        if not self.move_robot_to(base_s, elbow_s, 2000):
            print("[stamp] ABORT — move failed")
            self.pen_up()
            self.mode = "live"
            return
        time.sleep(0.15)

        # Lower pen and draw in Cartesian space (lift-up at end)
        self.pen_down()
        time.sleep(0.3)
        self._draw_straight_line((s_px, s_py), (e_px, e_py), 1500)
        time.sleep(0.1)

        self.stamped_centroids.append((cx, cy))
        bx, by, bw, bh = cv.boundingRect(scribble['contour'])
        self.stamped_rects.append((bx, by, bw, bh))
        self.planned_line = None
        print(f"[stamp] done at ({cx},{cy})")
        self.mode = "live"

    def _park_robot(self):
        """Smoothly return to park position (pen up, slow interpolated move)."""
        if not self.robot_connected:
            return

        # Aggressively drain serial buffer — fire-and-forget commands
        # from _draw_straight_line leave many unread "OK" responses
        self.pen_up()
        time.sleep(0.3)
        for _ in range(3):
            self.conn.flush_input()
            time.sleep(0.1)

        # Read park position from calibration JSON
        pb = self.robot_cal.get("park_base", 670)
        pe = self.robot_cal.get("park_elbow", 950)

        # Also drain any remaining bytes directly
        if self.conn._serial.in_waiting:
            self.conn._serial.read(self.conn._serial.in_waiting)

        # Glide to park (2s = gentle, cosine-eased)
        print(f"[park] moving to B={pb} E={pe}")
        self.move_robot_to(pb, pe, 2000)
        print("[park] done")

    def find_longest_line(self, endpoints: list, skeleton=None) -> dict:
        """Find the longest line between endpoints.

        If a skeleton is provided, the continuation direction is the local
        tangent at the chosen endpoint (follows curves).  Otherwise falls
        back to the global direction between the two farthest endpoints.
        """
        if len(endpoints) < 2:
            return None

        max_dist = 0
        best_pair = None

        for i in range(len(endpoints)):
            for j in range(i + 1, len(endpoints)):
                p1, p2 = endpoints[i], endpoints[j]
                dist = math.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)
                if dist > max_dist:
                    max_dist = dist
                    best_pair = (p1, p2)

        if best_pair is None or max_dist < 20:
            return None

        p1, p2 = best_pair

        # Direction from p1 to p2
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        direction = math.degrees(math.atan2(dy, dx))

        # Choose the "end" point (rightmost, or bottommost if equal)
        if p2[0] > p1[0] or (p2[0] == p1[0] and p2[1] > p1[1]):
            endpoint = p2
            cont_direction = direction
        else:
            endpoint = p1
            cont_direction = (direction + 180) % 360 - 180

        # Use local skeleton tangent at the endpoint (follows curves)
        if skeleton is not None:
            local_dir = self._trace_skeleton_direction(skeleton, endpoint)
            if local_dir is not None:
                cont_direction = local_dir

        return {
            'start': p1,
            'end': p2,
            'length': max_dist,
            'endpoint': endpoint,  # Point to continue from
            'direction': cont_direction,  # Direction to continue
        }

    def draw_analysis_overlay(self, display: np.ndarray, features: dict):
        """Draw live analysis overlay (matches reference style)."""
        h, w = display.shape[:2]

        # Draw detected strokes (contours) — thick bright green
        if features.get('contours'):
            cv.drawContours(display, features['contours'], -1, (0, 255, 0), 3)

        # Draw skeleton in blue (thin overlay)
        if features.get('skeleton') is not None:
            skeleton = features['skeleton']
            blue_skel = np.zeros_like(display)
            blue_skel[skeleton > 0] = (255, 100, 0)
            display[:] = cv.addWeighted(display, 1.0, blue_skel, 0.7, 0)

        # Draw junctions as small yellow dots
        for jp in features.get('junctions', []):
            cv.circle(display, jp, 4, (0, 255, 255), -1)

        # Draw endpoints as small red dots
        for ep in features.get('endpoints', []):
            cv.circle(display, ep, 5, (0, 0, 255), -1)

        # Store line_info for SPACE key (but don't draw distracting markers)
        line_info = self.find_longest_line(
            features.get('endpoints', []), features.get('skeleton'))

        # Draw planned robot line (brown/orange) — persists after SPACE
        if self.planned_line is not None:
            p1, p2 = self.planned_line
            cv.line(display, p1, p2, (0, 100, 200), 4)
            cv.circle(display, p1, 8, (0, 100, 200), -1)
            cv.circle(display, p2, 8, (0, 100, 200), -1)

        # Stroke count at bottom
        n_strokes = len(features.get('contours', []))
        n_ep = len(features.get('endpoints', []))
        cv.putText(display, f"Strokes: {n_strokes}  Endpoints: {n_ep}",
                   (10, h - 30), cv.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

        return line_info

    def draw_ui(self, display: np.ndarray, line_info: dict):
        """Draw UI overlay."""
        h, w = display.shape[:2]

        # Semi-transparent header
        overlay = display.copy()
        cv.rectangle(overlay, (0, 0), (w, 100), (0, 0, 0), -1)
        cv.addWeighted(overlay, 0.6, display, 0.4, 0, display)

        # Mode-specific UI
        if self.mode == "live":
            cv.putText(display, "THE STRAIGHTENER - Draw in RED, press SPACE to stamp",
                       (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            n_unstamped = sum(1 for s in self.last_scribbles if not s.get('stamped'))
            if n_unstamped:
                cv.putText(display, f"{n_unstamped} scribble(s) waiting for stamp",
                           (10, 60), cv.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            if not self.transform.calibrated:
                cv.putText(display, "!! Press C to calibrate pixel-to-robot mapping first !!",
                           (10, 90), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            else:
                cv.putText(display, "Calibrated  |  R = reset stamps",
                           (10, 90), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        elif self.mode == "calibrating":
            idx = self.cal_point_index
            total = NUM_CALIBRATION_POINTS
            cv.putText(display, f"CALIBRATION - Point {idx + 1}/{total}",
                       (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv.putText(display, "1) WASD move arm  2) Click pen tip  3) ENTER",
                       (10, 60), cv.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            cv.putText(display, f"Robot: Base={self.current_base} Elbow={self.current_elbow}",
                       (10, 90), cv.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            # Show click position if user has clicked
            if self.mouse_click:
                cx, cy = self.mouse_click
                cv.drawMarker(display, (cx, cy), (0, 255, 0),
                              cv.MARKER_CROSS, 24, 2)
                cv.circle(display, (cx, cy), 14, (0, 255, 0), 2)

        elif self.mode == "stamping":
            cv.putText(display, "STAMPING - Robot placing order...",
                       (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Footer
        cv.putText(display, "N=camera C=calibrate SPACE=stamp R=reset M=mask Q=quit | WASD=move",
                   (10, h - 10), cv.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)

    def _refresh_display(self):
        """Grab one frame, draw overlays, and push to screen."""
        frame = self.camera.get_frame()
        if frame is None:
            return
        if self.paper_cal.is_calibrated():
            display = self.paper_cal.apply(frame)
        else:
            display = frame.copy()
        scribbles, red_mask = self.detect_red_scribbles(display)
        self.draw_straightener_overlay(display, scribbles, red_mask)
        self.draw_ui(display, None)
        cv.imshow(self.WINDOW_NAME, display)
        cv.waitKey(1)

    def continue_line(self, line_info: dict):
        """Move robot to line endpoint and continue drawing (~4cm)."""
        if not self.robot_connected:
            print("Robot not connected")
            return

        if not self.transform.calibrated:
            print("Not calibrated! Press C to calibrate first.")
            return

        if line_info is None:
            print("No line detected")
            return

        self.mode = "continuing"

        # Get endpoint in pixels
        px, py = line_info['endpoint']
        direction = line_info['direction']

        # Compute the planned draw path (pixel coordinates)
        draw_px = 120
        dir_rad = math.radians(direction)
        end_px = int(px + draw_px * math.cos(dir_rad))
        end_py = int(py + draw_px * math.sin(dir_rad))

        # Show planned line on screen immediately (brown/orange)
        self.planned_line = ((int(px), int(py)), (end_px, end_py))

        # Force display update so viewer sees the plan before robot moves
        self._refresh_display()

        # Convert to robot coordinates
        base_us, elbow_us = self.transform.pixel_to_robot(px, py)
        end_base, end_elbow = self.transform.pixel_to_robot(end_px, end_py)

        if base_us <= 400 or base_us >= 2600 or elbow_us <= 400 or elbow_us >= 2600:
            print(f"WARNING: pixel ({px},{py}) maps to B={base_us} E={elbow_us}"
                  " — hitting limits! Recalibrate.")

        print(f"[continue] travel to ({px},{py}) B={base_us} E={elbow_us}"
              f"  dir={direction:.0f}°")

        # Travel to start position (pen up)
        self.pen_up()
        time.sleep(0.3)
        if not self.move_robot_to(base_us, elbow_us, 800):
            print("[continue] ABORT — move to start failed")
            self.pen_up()
            self.mode = "live"
            return
        time.sleep(0.5)

        # Lower pen to draw
        print("[continue] pen down")
        self.pen_down()
        time.sleep(0.3)

        print(f"[continue] drawing to ({end_px},{end_py})"
              f" B={end_base} E={end_elbow}")

        if not self.move_robot_to(end_base, end_elbow, 1500):
            print("[continue] draw move failed — lifting pen")

        time.sleep(0.3)

        # Always lift pen at the end
        self.pen_up()
        time.sleep(0.2)

        print("[continue] done")
        self.mode = "live"

    def handle_key(self, key: int) -> bool:
        """Handle keyboard input. Returns False to quit."""

        if key == ord('q') or key == ord('Q') or key == 27:
            return False

        if key == ord('n') or key == ord('N'):
            self.switch_camera()

        elif key == ord('c') or key == ord('C'):
            if self.mode == "live":
                # Start calibration
                if not self.robot_connected:
                    print("Connect robot first...")
                    self.connect_robot()

                if self.robot_connected:
                    self.transform.reset()
                    self.cal_point_index = 0
                    self.mode = "calibrating"
                    print("Starting calibration. Move arm with WASD, click pen tip, ENTER.")

        elif key == ord(' '):  # SPACE — stamp next unstamped scribble
            if self.mode == "live":
                if not self.robot_connected:
                    self.connect_robot()

                if self.transform.calibrated and self.robot_connected:
                    unstamped = [s for s in self.last_scribbles
                                 if not s['stamped']
                                 and self.transform.is_reachable(
                                     s['centroid'][0], s['centroid'][1])]
                    if unstamped:
                        target = max(unstamped, key=lambda s: s['area'])
                        self.stamp_scribble(target)
                        self._park_robot()
                    else:
                        print("No reachable unstamped scribbles. Draw in RED!")
                else:
                    print("Calibrate first (press C)")

        elif key == ord('r') or key == ord('R'):
            self.stamped_centroids = []
            self.stamped_rects = []
            self.planned_line = None
            print("Stamped tracking reset")

        elif key == ord('m') or key == ord('M'):
            self.show_red_mask = not self.show_red_mask
            print(f"Red mask debug: {'ON' if self.show_red_mask else 'OFF'}")

        elif key == 13:  # ENTER
            if self.mode == "calibrating":
                if self.mouse_click is None:
                    print("Click on the pen tip position first!")
                else:
                    px, py = self.mouse_click
                    self.mouse_click = None

                    idx = self.cal_point_index
                    self.transform.add_point(
                        (px, py), (self.current_base, self.current_elbow))
                    print(f"Point {idx + 1} recorded: pixel ({px}, {py})"
                          f" -> robot ({self.current_base}, {self.current_elbow})")

                    self.cal_point_index += 1

                    if self.cal_point_index >= NUM_CALIBRATION_POINTS:
                        self.transform.save(ALIGNMENT_FILE)
                        print(f"Calibration saved to {ALIGNMENT_FILE}")
                        self.mode = "live"
                        print("Parking arm...")
                        self._park_robot()

        # WASD for robot movement — direct servo set, no interpolation delay
        step = 30
        if key == ord('w') or key == ord('W'):
            self.set_servo_direct(1, self.current_elbow - step)
        elif key == ord('s') or key == ord('S'):
            self.set_servo_direct(1, self.current_elbow + step)
        elif key == ord('a') or key == ord('A'):
            self.set_servo_direct(0, self.current_base + step)
        elif key == ord('d') or key == ord('D'):
            self.set_servo_direct(0, self.current_base - step)

        return True

    def run(self):
        """Main loop."""
        print("=" * 50)
        print("ROBOT ALIGNMENT - Live Analysis")
        print("=" * 50)

        if not self.start_camera():
            print("Failed to start camera")
            return

        # Load paper calibration
        if self.paper_cal.load():
            print("Loaded paper calibration")
        else:
            print("No paper calibration. Run calibrate.py first or press C here.")

        # Try to load existing alignment
        if self.transform.load(ALIGNMENT_FILE):
            print("Loaded existing alignment calibration")

        # Try to connect robot
        self.connect_robot()

        cv.namedWindow(self.WINDOW_NAME, cv.WINDOW_NORMAL)
        cv.setMouseCallback(self.WINDOW_NAME, self._mouse_callback)

        print("\nControls:")
        print("  N = Switch camera")
        print("  C = Calibrate (click 3 pen-tip positions)")
        print("  SPACE = Stamp next unstamped scribble")
        print("  R = Reset stamped tracking")
        print("  WASD = Move robot manually")
        print("  Q = Quit")

        try:
            while True:
                frame = self.camera.get_frame()
                if frame is None:
                    continue

                # Apply paper calibration
                if self.paper_cal.is_calibrated():
                    display = self.paper_cal.apply(frame)
                else:
                    display = frame.copy()

                # Only show analysis overlay in live mode;
                # calibration mode gets a clean camera view.
                line_info = None
                if self.mode == "live":
                    scribbles, red_mask = self.detect_red_scribbles(display)
                    self.last_scribbles = scribbles
                    self.draw_straightener_overlay(display, scribbles, red_mask)
                    if self.show_red_mask:
                        cv.imshow("Red Mask", red_mask)
                    else:
                        try:
                            cv.destroyWindow("Red Mask")
                        except Exception:
                            pass

                # Draw UI
                self.draw_ui(display, line_info)

                cv.imshow(self.WINDOW_NAME, display)

                key = cv.waitKey(30) & 0xFF
                if key != 255:
                    if not self.handle_key(key):
                        break

        finally:
            if self.robot_connected:
                print("Parking robot...")
                self._park_robot()
                self.conn.disconnect()

            if self.camera:
                self.camera.stop()

            cv.destroyAllWindows()


def main():
    app = RobotAlignmentApp()
    app.run()


if __name__ == "__main__":
    main()
