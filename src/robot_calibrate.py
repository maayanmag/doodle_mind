#!/usr/bin/env python3
"""Interactive servo calibration for BrachioGraph robot arm.

This script guides you through calibrating:
1. LIFT servo (pen up/down positions)
2. BASE servo (center position)
3. ELBOW servo (center position)
4. PARK position (safe position outside drawing area)
"""

import cv2 as cv
import numpy as np
import json
import sys
import os

# Add src to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from robot import SerialConnection, RobotProtocol

# Calibration file
CALIBRATION_FILE = "config/robot_calibration.json"

# Servo adjustment steps
STEP_SMALL = 10    # Fine adjustment
STEP_LARGE = 50    # Coarse adjustment

# Key codes (using letters as fallback for cross-platform compatibility)
# Arrow keys vary by platform, so we also support WASD/IJKL
KEY_ESC = 27

# Arrow key detection helper
def is_up_key(key):
    return key in [ord('w'), ord('W'), ord('i'), ord('I'), 0, 82, 63232]

def is_down_key(key):
    return key in [ord('s'), ord('S'), ord('k'), ord('K'), 1, 84, 63233]

def is_left_key(key):
    return key in [ord('a'), ord('A'), ord('j'), ord('J'), 2, 81, 63234]

def is_right_key(key):
    return key in [ord('d'), ord('D'), ord('l'), ord('L'), 3, 83, 63235]


class RobotCalibrator:
    """Interactive robot calibration wizard."""

    def __init__(self):
        self.conn: SerialConnection = None
        self.protocol: RobotProtocol = None

        # Current calibration values
        self.calibration = {
            "base_center": 1550,
            "elbow_center": 1600,
            "lift_up": 1800,
            "lift_down": 2450,
            "park_base": 1200,
            "park_elbow": 1200,
        }

        # Current servo positions
        self.current_base = 1550
        self.current_elbow = 1600
        self.current_lift = 1800

        # Calibration stage
        self.stage = 0
        self.stages = [
            "connect",
            "lift_up",
            "lift_down",
            "base_center",
            "elbow_center",
            "park",
            "save"
        ]

    def connect(self) -> bool:
        """Connect to ESP32."""
        print("\n" + "=" * 50)
        print("SEARCHING FOR ESP32...")
        print("=" * 50)

        port = SerialConnection.find_esp32()
        if port:
            print(f"Found: {port}")
        else:
            print("No ESP32 found. Available ports:")
            for p in SerialConnection.list_ports():
                print(f"  - {p}")
            return False

        self.conn = SerialConnection(port)
        print("Connecting...")

        if not self.conn.connect():
            print("Connection failed!")
            return False

        self.protocol = RobotProtocol(self.conn)

        # Get firmware info
        resp = self.protocol.info()
        if resp.success:
            print(f"Connected! Firmware: {resp.get('VERSION', 'unknown')}")
        else:
            print("Connected (no version info)")

        # Enter calibration mode
        resp = self.protocol.mode_calibrate()
        if not resp.success:
            print(f"Warning: Could not enter calibration mode: {resp.error}")

        # Load existing calibration from ESP32
        resp = self.protocol.get_calibration()
        if resp.success:
            self.calibration = {
                "base_center": resp.get("BC", 1550),
                "elbow_center": resp.get("EC", 1600),
                "lift_up": resp.get("LU", 1800),
                "lift_down": resp.get("LD", 2450),
                "park_base": resp.get("PB", 1200),
                "park_elbow": resp.get("PE", 1200),
            }
            print("Loaded calibration from ESP32")

        # Get current positions
        resp = self.protocol.get_position()
        if resp.success:
            self.current_base = resp.get("B", 1550)
            self.current_elbow = resp.get("E", 1600)
            self.current_lift = resp.get("L", 1800)

        return True

    def adjust_servo(self, channel: int, delta: int) -> int:
        """Adjust servo by delta and return new position."""
        if channel == 0:
            self.current_base += delta
            self.current_base = max(500, min(2500, self.current_base))
            self.protocol.set_base(self.current_base)
            return self.current_base
        elif channel == 1:
            self.current_elbow += delta
            self.current_elbow = max(500, min(2500, self.current_elbow))
            self.protocol.set_elbow(self.current_elbow)
            return self.current_elbow
        elif channel == 2:
            self.current_lift += delta
            self.current_lift = max(500, min(2500, self.current_lift))
            self.protocol.set_lift_servo(self.current_lift)
            return self.current_lift
        return 0

    def draw_stage(self, display: np.ndarray) -> None:
        """Draw current calibration stage UI."""
        h, w = display.shape[:2]

        # Background
        display[:] = (40, 40, 40)

        # Title
        stage_name = self.stages[self.stage]
        title = f"SERVO CALIBRATION - Step {self.stage}/{len(self.stages) - 1}: {stage_name.upper()}"
        cv.putText(display, title, (20, 40),
                   cv.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

        y = 100

        if stage_name == "lift_up":
            self._draw_lift_up_stage(display, y)
        elif stage_name == "lift_down":
            self._draw_lift_down_stage(display, y)
        elif stage_name == "base_center":
            self._draw_base_stage(display, y)
        elif stage_name == "elbow_center":
            self._draw_elbow_stage(display, y)
        elif stage_name == "park":
            self._draw_park_stage(display, y)
        elif stage_name == "save":
            self._draw_save_stage(display, y)

        # Common footer
        self._draw_footer(display, h)

    def _draw_lift_up_stage(self, display: np.ndarray, y: int) -> None:
        """Draw LIFT UP calibration UI."""
        instructions = [
            "Find the PEN UP position (highest safe position).",
            "",
            "Controls:",
            "  W/I or UP: Move lift up (-10 us)",
            "  S/K or DOWN: Move lift down (+10 us)",
            "",
            "  U: Mark current position as LIFT_UP",
            "  ENTER: Accept and continue",
            "",
            f"Current LIFT position: {self.current_lift} us",
            f"Saved LIFT_UP: {self.calibration['lift_up']} us",
        ]
        self._draw_instructions(display, y, instructions)

        # Draw servo bar
        self._draw_servo_bar(display, 500, self.current_lift, 2500, 500)

    def _draw_lift_down_stage(self, display: np.ndarray, y: int) -> None:
        """Draw LIFT DOWN calibration UI."""
        instructions = [
            "Find the PEN DOWN position (drawing height).",
            "",
            "Controls:",
            "  W/I or UP: Move lift up (-10 us)",
            "  S/K or DOWN: Move lift down (+10 us)",
            "",
            "  M: Mark current position as LIFT_DOWN",
            "  ENTER: Accept and continue",
            "",
            f"Current LIFT position: {self.current_lift} us",
            f"Saved LIFT_DOWN: {self.calibration['lift_down']} us",
        ]
        self._draw_instructions(display, y, instructions)
        self._draw_servo_bar(display, 500, self.current_lift, 2500, 500)

    def _draw_base_stage(self, display: np.ndarray, y: int) -> None:
        """Draw BASE CENTER calibration UI."""
        instructions = [
            "Find the BASE CENTER position (arm points straight forward).",
            "",
            "Controls:",
            "  A/J or LEFT: Rotate base left (-10 us)",
            "  D/L or RIGHT: Rotate base right (+10 us)",
            "",
            "  C: Mark current position as BASE_CENTER",
            "  ENTER: Accept and continue",
            "",
            f"Current BASE position: {self.current_base} us",
            f"Saved BASE_CENTER: {self.calibration['base_center']} us",
        ]
        self._draw_instructions(display, y, instructions)
        self._draw_servo_bar(display, 500, self.current_base, 2500, 500)

    def _draw_elbow_stage(self, display: np.ndarray, y: int) -> None:
        """Draw ELBOW CENTER calibration UI."""
        instructions = [
            "Find the ELBOW CENTER position (forearm at 90 degrees).",
            "",
            "Controls:",
            "  W/I or UP: Move elbow up (-10 us)",
            "  S/K or DOWN: Move elbow down (+10 us)",
            "",
            "  C: Mark current position as ELBOW_CENTER",
            "  ENTER: Accept and continue",
            "",
            f"Current ELBOW position: {self.current_elbow} us",
            f"Saved ELBOW_CENTER: {self.calibration['elbow_center']} us",
        ]
        self._draw_instructions(display, y, instructions)
        self._draw_servo_bar(display, 500, self.current_elbow, 2500, 500)

    def _draw_park_stage(self, display: np.ndarray, y: int) -> None:
        """Draw PARK position calibration UI."""
        instructions = [
            "Find a safe PARK position (arm outside drawing area).",
            "",
            "Controls:",
            "  A/J: Rotate base left | D/L: Rotate base right",
            "  W/I: Move elbow up | S/K: Move elbow down",
            "",
            "  P: Mark current position as PARK",
            "  ENTER: Accept and continue",
            "",
            f"Current BASE: {self.current_base} us, ELBOW: {self.current_elbow} us",
            f"Saved PARK: base={self.calibration['park_base']}, elbow={self.calibration['park_elbow']}",
        ]
        self._draw_instructions(display, y, instructions)

    def _draw_save_stage(self, display: np.ndarray, y: int) -> None:
        """Draw save confirmation UI."""
        instructions = [
            "CALIBRATION COMPLETE!",
            "",
            "Current calibration values:",
            f"  BASE_CENTER:  {self.calibration['base_center']} us",
            f"  ELBOW_CENTER: {self.calibration['elbow_center']} us",
            f"  LIFT_UP:      {self.calibration['lift_up']} us",
            f"  LIFT_DOWN:    {self.calibration['lift_down']} us",
            f"  PARK_BASE:    {self.calibration['park_base']} us",
            f"  PARK_ELBOW:   {self.calibration['park_elbow']} us",
            "",
            "Options:",
            "  S: Save to ESP32 EEPROM and JSON file",
            "  R: Restart calibration",
            "  Q: Quit without saving",
        ]
        self._draw_instructions(display, y, instructions)

    def _draw_instructions(self, display: np.ndarray, y: int, lines: list) -> None:
        """Draw instruction text."""
        for line in lines:
            cv.putText(display, line, (30, y),
                       cv.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            y += 30

    def _draw_servo_bar(self, display: np.ndarray, min_val: int, current: int,
                        max_val: int, y: int) -> None:
        """Draw a visual servo position bar."""
        bar_x = 30
        bar_w = 540
        bar_h = 30

        # Background
        cv.rectangle(display, (bar_x, y), (bar_x + bar_w, y + bar_h),
                     (80, 80, 80), -1)
        cv.rectangle(display, (bar_x, y), (bar_x + bar_w, y + bar_h),
                     (150, 150, 150), 1)

        # Position indicator
        pos = int((current - min_val) / (max_val - min_val) * bar_w)
        cv.rectangle(display, (bar_x + pos - 2, y), (bar_x + pos + 2, y + bar_h),
                     (0, 255, 0), -1)

        # Labels
        cv.putText(display, str(min_val), (bar_x, y + bar_h + 20),
                   cv.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
        cv.putText(display, str(max_val), (bar_x + bar_w - 40, y + bar_h + 20),
                   cv.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
        cv.putText(display, str(current), (bar_x + pos - 20, y - 5),
                   cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    def _draw_footer(self, display: np.ndarray, h: int) -> None:
        """Draw footer with navigation info."""
        footer_y = h - 30
        cv.line(display, (0, footer_y - 20), (display.shape[1], footer_y - 20),
                (100, 100, 100), 1)
        cv.putText(display, "ESC: Emergency stop & quit | BACKSPACE: Previous step",
                   (20, footer_y),
                   cv.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

    def handle_key(self, key: int, shift: bool) -> str:
        """Handle key press. Returns action: 'next', 'prev', 'quit', 'continue'."""
        step = STEP_LARGE if shift else STEP_SMALL
        stage_name = self.stages[self.stage]

        # Emergency stop
        if key == KEY_ESC:
            if self.protocol:
                self.protocol.stop()
            return "quit"

        # Previous stage
        if key == 8:  # Backspace
            if self.stage > 1:  # Can't go before connect
                self.stage -= 1
            return "continue"

        # Stage-specific handling
        if stage_name == "lift_up":
            if is_up_key(key):
                self.adjust_servo(2, -step)
            elif is_down_key(key):
                self.adjust_servo(2, step)
            elif key == ord('u') or key == ord('U'):
                self.calibration["lift_up"] = self.current_lift
                self.protocol.set_calibration("LIFT_UP", self.current_lift)
                print(f"LIFT_UP set to {self.current_lift}")
            elif key == 13:  # Enter
                return "next"

        elif stage_name == "lift_down":
            if is_up_key(key):
                self.adjust_servo(2, -step)
            elif is_down_key(key):
                self.adjust_servo(2, step)
            elif key == ord('m') or key == ord('M'):  # M for Mark
                self.calibration["lift_down"] = self.current_lift
                self.protocol.set_calibration("LIFT_DOWN", self.current_lift)
                print(f"LIFT_DOWN set to {self.current_lift}")
            elif key == 13:
                return "next"

        elif stage_name == "base_center":
            if is_left_key(key):
                self.adjust_servo(0, -step)
            elif is_right_key(key):
                self.adjust_servo(0, step)
            elif key == ord('c') or key == ord('C'):
                self.calibration["base_center"] = self.current_base
                self.protocol.set_calibration("BASE_CENTER", self.current_base)
                print(f"BASE_CENTER set to {self.current_base}")
            elif key == 13:
                return "next"

        elif stage_name == "elbow_center":
            if is_up_key(key):
                self.adjust_servo(1, -step)
            elif is_down_key(key):
                self.adjust_servo(1, step)
            elif key == ord('c') or key == ord('C'):
                self.calibration["elbow_center"] = self.current_elbow
                self.protocol.set_calibration("ELBOW_CENTER", self.current_elbow)
                print(f"ELBOW_CENTER set to {self.current_elbow}")
            elif key == 13:
                return "next"

        elif stage_name == "park":
            if is_left_key(key):
                self.adjust_servo(0, -step)
            elif is_right_key(key):
                self.adjust_servo(0, step)
            elif is_up_key(key):
                self.adjust_servo(1, -step)
            elif is_down_key(key):
                self.adjust_servo(1, step)
            elif key == ord('p') or key == ord('P'):
                self.calibration["park_base"] = self.current_base
                self.calibration["park_elbow"] = self.current_elbow
                self.protocol.set_calibration("PARK_BASE", self.current_base)
                self.protocol.set_calibration("PARK_ELBOW", self.current_elbow)
                print(f"PARK set to base={self.current_base}, elbow={self.current_elbow}")
            elif key == 13:
                return "next"

        elif stage_name == "save":
            if key == ord('s') or key == ord('S'):
                self.save_calibration()
                return "next"
            elif key == ord('r') or key == ord('R'):
                self.stage = 1
                return "continue"
            elif key == ord('q') or key == ord('Q'):
                return "quit"

        return "continue"

    def save_calibration(self) -> None:
        """Save calibration to ESP32 and JSON file."""
        # Save to ESP32 EEPROM
        resp = self.protocol.save_calibration()
        if resp.success:
            print("Saved to ESP32 EEPROM")
        else:
            print(f"Warning: ESP32 save failed: {resp.error}")

        # Save to JSON file
        with open(CALIBRATION_FILE, 'w') as f:
            json.dump(self.calibration, f, indent=2)
        print(f"Saved to {CALIBRATION_FILE}")

    def run(self) -> None:
        """Run the calibration wizard."""
        # Connect first
        if not self.connect():
            print("Failed to connect to robot. Exiting.")
            return

        self.stage = 1  # Skip connect stage

        # Create window
        window_name = "Robot Calibration"
        cv.namedWindow(window_name, cv.WINDOW_NORMAL)
        cv.resizeWindow(window_name, 600, 600)

        # Create display buffer
        display = np.zeros((600, 600, 3), dtype=np.uint8)

        print("\nStarting calibration. Press ESC for emergency stop.")

        while True:
            # Draw current stage
            self.draw_stage(display)
            cv.imshow(window_name, display)

            # Handle input
            key = cv.waitKey(50) & 0xFF
            if key == 255:  # No key pressed
                continue

            # Check for shift
            # Note: cv.waitKey doesn't directly give modifier state,
            # but we can check with getWindowProperty or approximate
            shift = False  # Simplified - user can use different keys for fine/coarse

            action = self.handle_key(key, shift)

            if action == "quit":
                break
            elif action == "next":
                self.stage += 1
                if self.stage >= len(self.stages):
                    print("\nCalibration complete!")
                    break

        # Cleanup
        cv.destroyAllWindows()
        if self.conn:
            self.protocol.mode_idle()
            self.conn.disconnect()


def main():
    """Main entry point."""
    print("=" * 50)
    print("ROBOT SERVO CALIBRATION")
    print("=" * 50)

    calibrator = RobotCalibrator()
    calibrator.run()


if __name__ == "__main__":
    main()
