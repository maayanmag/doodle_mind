"""High-level arm control with safety and coordination."""

from typing import Tuple, Optional, List
import json
import os

from .protocol import RobotProtocol
from .kinematics import BrachioGraphKinematics, ArmGeometry


class RobotArm:
    """High-level control for BrachioGraph-style 2-servo arm with lift."""

    # Default calibration file
    CALIBRATION_FILE = "config/robot_calibration.json"

    def __init__(self, protocol: RobotProtocol):
        """Initialize arm controller.

        Args:
            protocol: RobotProtocol instance for communication.
        """
        self.protocol = protocol
        self._pen_down = False

        # Load geometry from calibration file if it exists
        self.geometry = self._load_geometry()
        self.kinematics = BrachioGraphKinematics(self.geometry)

    def _load_geometry(self) -> ArmGeometry:
        """Load arm geometry from calibration file."""
        geom = ArmGeometry()

        if os.path.exists(self.CALIBRATION_FILE):
            try:
                with open(self.CALIBRATION_FILE) as f:
                    data = json.load(f)

                # Update geometry with calibration values
                if "base_center" in data:
                    geom.base_center_us = data["base_center"]
                if "elbow_center" in data:
                    geom.elbow_center_us = data["elbow_center"]

                # Load arm dimensions if present
                if "inner_arm_mm" in data:
                    geom.inner_arm_mm = data["inner_arm_mm"]
                if "outer_arm_mm" in data:
                    geom.outer_arm_mm = data["outer_arm_mm"]

                # Load servo response if present
                if "base_us_per_degree" in data:
                    geom.base_us_per_degree = data["base_us_per_degree"]
                if "elbow_us_per_degree" in data:
                    geom.elbow_us_per_degree = data["elbow_us_per_degree"]

            except (json.JSONDecodeError, IOError):
                pass  # Use defaults

        return geom

    def reload_calibration(self) -> None:
        """Reload calibration from file and ESP32."""
        # Reload from file
        self.geometry = self._load_geometry()
        self.kinematics = BrachioGraphKinematics(self.geometry)

        # Also get latest from ESP32
        resp = self.protocol.get_calibration()
        if resp.success:
            self.geometry.base_center_us = resp.get("BC", self.geometry.base_center_us)
            self.geometry.elbow_center_us = resp.get("EC", self.geometry.elbow_center_us)

    @property
    def pen_is_down(self) -> bool:
        """Check if pen is currently down."""
        return self._pen_down

    def connect(self) -> bool:
        """Initialize and verify connection.

        Returns:
            True if connected and ready.
        """
        if not self.protocol.ping():
            return False

        # Set to execute mode
        resp = self.protocol.set_mode("EXECUTE")
        return resp.success

    # ============== Pen Control ==============

    def pen_up(self) -> bool:
        """Lift pen.

        Returns:
            True if successful.
        """
        resp = self.protocol.pen_up()
        if resp.success:
            self._pen_down = False
        return resp.success

    def pen_down(self) -> bool:
        """Lower pen.

        Returns:
            True if successful.
        """
        resp = self.protocol.pen_down()
        if resp.success:
            self._pen_down = True
        return resp.success

    # ============== Low-Level Motion ==============

    def move_servos(self, base_us: int, elbow_us: int,
                    duration_ms: int = 500) -> bool:
        """Move to servo positions directly.

        Args:
            base_us: Base servo pulse width.
            elbow_us: Elbow servo pulse width.
            duration_ms: Move duration.

        Returns:
            True if successful.
        """
        resp = self.protocol.move(base_us, elbow_us, duration_ms)
        return resp.success

    def get_servo_position(self) -> Tuple[int, int, int]:
        """Get current servo positions.

        Returns:
            Tuple of (base_us, elbow_us, lift_us).
        """
        return self.protocol.position

    # ============== High-Level Motion (XY) ==============

    def move_to_xy(self, x_mm: float, y_mm: float,
                   duration_ms: int = 500) -> bool:
        """Move to XY position (pen stays at current height).

        Args:
            x_mm: X position in mm from shoulder.
            y_mm: Y position in mm from shoulder.
            duration_ms: Move duration.

        Returns:
            True if successful.

        Raises:
            ValueError: If position is unreachable.
        """
        base_us, elbow_us = self.kinematics.xy_to_servos(x_mm, y_mm)
        return self.move_servos(base_us, elbow_us, duration_ms)

    def draw_to_xy(self, x_mm: float, y_mm: float,
                   duration_ms: int = 500) -> bool:
        """Lower pen and move to position (drawing stroke).

        Args:
            x_mm: X position in mm.
            y_mm: Y position in mm.
            duration_ms: Move duration.

        Returns:
            True if successful.
        """
        if not self._pen_down:
            if not self.pen_down():
                return False

        return self.move_to_xy(x_mm, y_mm, duration_ms)

    def travel_to_xy(self, x_mm: float, y_mm: float,
                     duration_ms: int = 500) -> bool:
        """Lift pen and move to position (travel without drawing).

        Args:
            x_mm: X position in mm.
            y_mm: Y position in mm.
            duration_ms: Move duration.

        Returns:
            True if successful.
        """
        if self._pen_down:
            if not self.pen_up():
                return False

        return self.move_to_xy(x_mm, y_mm, duration_ms)

    def get_xy_position(self) -> Tuple[float, float]:
        """Get current XY position estimate.

        Returns:
            Tuple of (x_mm, y_mm).
        """
        base_us, elbow_us, _ = self.get_servo_position()
        return self.kinematics.servos_to_xy(base_us, elbow_us)

    # ============== Preset Positions ==============

    def park(self) -> bool:
        """Lift pen and move to park position.

        Returns:
            True if successful.
        """
        self.pen_up()
        resp = self.protocol.park()
        return resp.success

    def home(self) -> bool:
        """Move to calibrated home/center position.

        Returns:
            True if successful.
        """
        self.pen_up()
        resp = self.protocol.home()
        return resp.success

    def center(self) -> bool:
        """Move to center (same as home).

        Returns:
            True if successful.
        """
        return self.home()

    # ============== Safety ==============

    def emergency_stop(self) -> bool:
        """Immediately stop all motion and lift pen.

        Returns:
            True if command sent successfully.
        """
        self._pen_down = False
        resp = self.protocol.stop()
        return resp.success

    def is_reachable(self, x_mm: float, y_mm: float) -> bool:
        """Check if a position is reachable.

        Args:
            x_mm: X position.
            y_mm: Y position.

        Returns:
            True if position is within workspace.
        """
        return self.kinematics.is_reachable(x_mm, y_mm)

    def get_workspace(self) -> dict:
        """Get workspace bounds.

        Returns:
            Dictionary with x_min, x_max, y_min, y_max.
        """
        return self.kinematics.get_workspace_bounds()

    # ============== Path Execution ==============

    def draw_path(self, points: List[Tuple[float, float]],
                  speed_mm_per_sec: float = 20.0) -> bool:
        """Draw a path through a list of XY points.

        Args:
            points: List of (x_mm, y_mm) points.
            speed_mm_per_sec: Drawing speed.

        Returns:
            True if all moves successful.
        """
        if not points:
            return True

        # Travel to first point
        x, y = points[0]
        if not self.travel_to_xy(x, y):
            return False

        # Draw through remaining points
        prev_x, prev_y = x, y
        for x, y in points[1:]:
            # Calculate duration based on distance
            import math
            dist = math.sqrt((x - prev_x)**2 + (y - prev_y)**2)
            duration_ms = int(dist / speed_mm_per_sec * 1000)
            duration_ms = max(50, min(5000, duration_ms))

            if not self.draw_to_xy(x, y, duration_ms):
                return False

            prev_x, prev_y = x, y

        return True

    def draw_line(self, x1: float, y1: float, x2: float, y2: float,
                  speed_mm_per_sec: float = 20.0) -> bool:
        """Draw a line from (x1, y1) to (x2, y2).

        Args:
            x1, y1: Start point.
            x2, y2: End point.
            speed_mm_per_sec: Drawing speed.

        Returns:
            True if successful.
        """
        return self.draw_path([(x1, y1), (x2, y2)], speed_mm_per_sec)
