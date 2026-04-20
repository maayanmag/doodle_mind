"""BrachioGraph inverse kinematics: XY to servo angles.

This module implements the kinematics for a 2-link planar arm
(shoulder + elbow) typical of BrachioGraph-style plotters.

Coordinate system:
- Origin at shoulder pivot
- X positive to the right
- Y positive forward (away from shoulder)
"""

import math
from dataclasses import dataclass
from typing import Tuple, Optional


@dataclass
class ArmGeometry:
    """Physical dimensions and calibration of the arm."""

    # Arm segment lengths in mm
    inner_arm_mm: float = 80.0   # Shoulder to elbow
    outer_arm_mm: float = 80.0   # Elbow to pen tip

    # Servo calibration
    base_center_us: int = 1550   # Base servo center position
    elbow_center_us: int = 1600  # Elbow servo center position

    # Servo response (approximate, needs calibration)
    # Positive us_per_degree means increasing pulse moves counterclockwise
    base_us_per_degree: float = 10.0
    elbow_us_per_degree: float = 10.0

    # Servo direction (1 or -1)
    base_direction: int = 1
    elbow_direction: int = 1


class BrachioGraphKinematics:
    """Inverse and forward kinematics for BrachioGraph-style arm."""

    def __init__(self, geometry: Optional[ArmGeometry] = None):
        """Initialize kinematics with arm geometry.

        Args:
            geometry: ArmGeometry instance. Uses defaults if None.
        """
        self.geom = geometry or ArmGeometry()

    def xy_to_angles(self, x_mm: float, y_mm: float) -> Tuple[float, float]:
        """Convert XY position to joint angles in degrees.

        Args:
            x_mm: X position in mm from shoulder.
            y_mm: Y position in mm from shoulder.

        Returns:
            Tuple of (shoulder_angle, elbow_angle) in degrees.
            Shoulder angle is measured from +X axis.
            Elbow angle is measured from the inner arm.

        Raises:
            ValueError: If position is unreachable.
        """
        L1 = self.geom.inner_arm_mm
        L2 = self.geom.outer_arm_mm

        # Distance from shoulder to target
        d = math.sqrt(x_mm**2 + y_mm**2)

        # Check reachability
        if d > L1 + L2:
            raise ValueError(
                f"Position ({x_mm:.1f}, {y_mm:.1f}) too far: "
                f"distance {d:.1f} > max reach {L1 + L2:.1f}"
            )
        if d < abs(L1 - L2):
            raise ValueError(
                f"Position ({x_mm:.1f}, {y_mm:.1f}) too close: "
                f"distance {d:.1f} < min reach {abs(L1 - L2):.1f}"
            )

        # Elbow angle using law of cosines
        # cos(elbow) = (L1^2 + L2^2 - d^2) / (2 * L1 * L2)
        cos_elbow = (L1**2 + L2**2 - d**2) / (2 * L1 * L2)
        cos_elbow = max(-1.0, min(1.0, cos_elbow))  # Clamp for numerical stability
        elbow_rad = math.acos(cos_elbow)

        # Shoulder angle
        # angle to target + angle offset due to arm geometry
        alpha = math.atan2(y_mm, x_mm)

        # beta = angle at shoulder in the triangle (shoulder, elbow, target)
        cos_beta = (L1**2 + d**2 - L2**2) / (2 * L1 * d)
        cos_beta = max(-1.0, min(1.0, cos_beta))
        beta = math.acos(cos_beta)

        shoulder_rad = alpha + beta

        return (math.degrees(shoulder_rad), math.degrees(elbow_rad))

    def xy_to_servos(self, x_mm: float, y_mm: float) -> Tuple[int, int]:
        """Convert XY position to servo pulse widths.

        Args:
            x_mm: X position in mm from shoulder.
            y_mm: Y position in mm from shoulder.

        Returns:
            Tuple of (base_us, elbow_us) pulse widths.

        Raises:
            ValueError: If position is unreachable.
        """
        shoulder_deg, elbow_deg = self.xy_to_angles(x_mm, y_mm)

        # Convert angles to servo commands
        # Shoulder at 90 degrees (pointing forward) = center
        # Elbow at 90 degrees (forearm perpendicular) = center
        shoulder_offset = shoulder_deg - 90.0
        elbow_offset = elbow_deg - 90.0

        base_us = int(
            self.geom.base_center_us +
            shoulder_offset * self.geom.base_us_per_degree * self.geom.base_direction
        )
        elbow_us = int(
            self.geom.elbow_center_us +
            elbow_offset * self.geom.elbow_us_per_degree * self.geom.elbow_direction
        )

        # Clamp to safe range
        base_us = max(500, min(2500, base_us))
        elbow_us = max(500, min(2500, elbow_us))

        return (base_us, elbow_us)

    def servos_to_angles(self, base_us: int, elbow_us: int) -> Tuple[float, float]:
        """Convert servo positions to joint angles.

        Args:
            base_us: Base servo pulse width.
            elbow_us: Elbow servo pulse width.

        Returns:
            Tuple of (shoulder_deg, elbow_deg).
        """
        shoulder_offset = (
            (base_us - self.geom.base_center_us) /
            (self.geom.base_us_per_degree * self.geom.base_direction)
        )
        elbow_offset = (
            (elbow_us - self.geom.elbow_center_us) /
            (self.geom.elbow_us_per_degree * self.geom.elbow_direction)
        )

        return (shoulder_offset + 90.0, elbow_offset + 90.0)

    def servos_to_xy(self, base_us: int, elbow_us: int) -> Tuple[float, float]:
        """Convert servo positions to XY coordinates (forward kinematics).

        Args:
            base_us: Base servo pulse width.
            elbow_us: Elbow servo pulse width.

        Returns:
            Tuple of (x_mm, y_mm).
        """
        shoulder_deg, elbow_deg = self.servos_to_angles(base_us, elbow_us)

        L1 = self.geom.inner_arm_mm
        L2 = self.geom.outer_arm_mm

        shoulder_rad = math.radians(shoulder_deg)
        elbow_rad = math.radians(elbow_deg)

        # Position of elbow
        elbow_x = L1 * math.cos(shoulder_rad)
        elbow_y = L1 * math.sin(shoulder_rad)

        # Position of pen tip
        # The elbow angle is relative to the inner arm direction
        pen_angle = shoulder_rad + elbow_rad - math.pi
        x = elbow_x + L2 * math.cos(pen_angle)
        y = elbow_y + L2 * math.sin(pen_angle)

        return (x, y)

    def get_workspace_bounds(self) -> dict:
        """Get approximate workspace bounds.

        Returns:
            Dictionary with x_min, x_max, y_min, y_max in mm.
        """
        L1 = self.geom.inner_arm_mm
        L2 = self.geom.outer_arm_mm

        max_reach = L1 + L2
        min_reach = abs(L1 - L2)

        return {
            "x_min": -max_reach,
            "x_max": max_reach,
            "y_min": min_reach,
            "y_max": max_reach,
        }

    def is_reachable(self, x_mm: float, y_mm: float) -> bool:
        """Check if a position is reachable.

        Args:
            x_mm: X position.
            y_mm: Y position.

        Returns:
            True if position is within workspace.
        """
        try:
            self.xy_to_angles(x_mm, y_mm)
            return True
        except ValueError:
            return False
