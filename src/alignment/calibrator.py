"""Vision-to-motion alignment calibrator.

This module handles the transformation between camera pixel coordinates
and robot workspace coordinates (in mm).
"""

import json
import math
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Tuple, Optional, List
import numpy as np


@dataclass
class AlignmentTransform:
    """Transformation between pixel and robot coordinates.

    The transformation is:
        robot_coords = (pixel_coords - pixel_origin) * scale + robot_origin

    With optional rotation applied before scaling.
    """

    # Origin in pixel coordinates (where robot origin maps to)
    pixel_origin_x: float = 400.0
    pixel_origin_y: float = 300.0

    # Robot origin in mm (shoulder position relative to paper)
    robot_origin_x: float = 0.0
    robot_origin_y: float = 100.0

    # Scale factor: mm per pixel
    scale: float = 0.1

    # Rotation from pixel to robot frame (degrees)
    rotation_deg: float = 0.0

    # Calibration timestamp
    calibrated_at: str = ""

    def pixel_to_robot(self, px: float, py: float) -> Tuple[float, float]:
        """Convert pixel coordinates to robot coordinates.

        Args:
            px, py: Pixel coordinates.

        Returns:
            Tuple of (robot_x_mm, robot_y_mm).
        """
        # Translate to origin
        dx = px - self.pixel_origin_x
        dy = py - self.pixel_origin_y

        # Apply rotation
        if self.rotation_deg != 0:
            angle_rad = math.radians(self.rotation_deg)
            cos_a = math.cos(angle_rad)
            sin_a = math.sin(angle_rad)
            dx, dy = dx * cos_a - dy * sin_a, dx * sin_a + dy * cos_a

        # Apply scale and translate to robot frame
        # Note: Pixel Y typically increases downward, robot Y increases forward
        # So we negate Y
        rx = dx * self.scale + self.robot_origin_x
        ry = -dy * self.scale + self.robot_origin_y

        return (rx, ry)

    def robot_to_pixel(self, rx: float, ry: float) -> Tuple[float, float]:
        """Convert robot coordinates to pixel coordinates.

        Args:
            rx, ry: Robot coordinates in mm.

        Returns:
            Tuple of (pixel_x, pixel_y).
        """
        # Reverse translation from robot frame
        dx = (rx - self.robot_origin_x) / self.scale
        dy = -(ry - self.robot_origin_y) / self.scale

        # Reverse rotation
        if self.rotation_deg != 0:
            angle_rad = -math.radians(self.rotation_deg)
            cos_a = math.cos(angle_rad)
            sin_a = math.sin(angle_rad)
            dx, dy = dx * cos_a - dy * sin_a, dx * sin_a + dy * cos_a

        # Translate back to pixel frame
        px = dx + self.pixel_origin_x
        py = dy + self.pixel_origin_y

        return (px, py)

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> 'AlignmentTransform':
        """Create from dictionary."""
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def save(self, filepath: str) -> None:
        """Save alignment to JSON file."""
        self.calibrated_at = datetime.now().isoformat()
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, filepath: str) -> 'AlignmentTransform':
        """Load alignment from JSON file."""
        with open(filepath) as f:
            data = json.load(f)
        return cls.from_dict(data)


class AlignmentCalibrator:
    """Interactive calibrator for vision-to-motion alignment.

    This class provides methods to:
    1. Detect the longest line in an image
    2. Get its endpoint and direction
    3. Compute alignment transformation from manual positioning
    """

    def __init__(self, transform: Optional[AlignmentTransform] = None):
        """Initialize calibrator.

        Args:
            transform: Initial transform. Creates default if None.
        """
        self.transform = transform or AlignmentTransform()

    def find_longest_line(
        self,
        endpoints: List[Tuple[int, int]],
        skeleton: np.ndarray
    ) -> Optional[dict]:
        """Find the longest line segment in the image.

        Uses the skeleton endpoints and traces between them to find
        the longest continuous line.

        Args:
            endpoints: List of (x, y) endpoint coordinates from analysis.
            skeleton: Binary skeleton image.

        Returns:
            Dictionary with:
                - start: (x, y) start point
                - end: (x, y) end point
                - length: Length in pixels
                - direction_deg: Direction angle in degrees
            Or None if no valid line found.
        """
        if len(endpoints) < 2:
            return None

        # Find the pair of endpoints with maximum distance
        max_dist = 0
        best_pair = None

        for i in range(len(endpoints)):
            for j in range(i + 1, len(endpoints)):
                p1 = endpoints[i]
                p2 = endpoints[j]
                dist = math.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)
                if dist > max_dist:
                    max_dist = dist
                    best_pair = (p1, p2)

        if best_pair is None or max_dist < 10:  # Minimum 10 pixels
            return None

        p1, p2 = best_pair

        # Determine direction (from p1 to p2)
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        direction_rad = math.atan2(dy, dx)
        direction_deg = math.degrees(direction_rad)

        # Normalize to 0-360
        if direction_deg < 0:
            direction_deg += 360

        return {
            "start": p1,
            "end": p2,
            "length": max_dist,
            "direction_deg": direction_deg,
        }

    def choose_continuation_endpoint(
        self,
        line_info: dict
    ) -> Tuple[Tuple[int, int], float]:
        """Choose the endpoint to continue from and the direction.

        For drawing continuation, we typically want to continue from
        the rightmost or bottommost endpoint in the drawing direction.

        Args:
            line_info: Dictionary from find_longest_line().

        Returns:
            Tuple of:
                - (x, y) endpoint to continue from
                - direction in degrees (direction TO continue drawing)
        """
        start = line_info["start"]
        end = line_info["end"]
        direction = line_info["direction_deg"]

        # Choose the endpoint that is "forward" in the drawing direction
        # This means the endpoint at the end of the line as drawn
        # We'll use the rightmost point, or bottommost if equal
        if end[0] > start[0] or (end[0] == start[0] and end[1] > start[1]):
            continuation_point = end
            continuation_dir = direction
        else:
            continuation_point = start
            # Reverse direction (continue from start in opposite direction)
            continuation_dir = (direction + 180) % 360

        return (continuation_point, continuation_dir)

    def estimate_transform_from_point(
        self,
        pixel_point: Tuple[float, float],
        robot_point: Tuple[float, float],
        known_scale: float = 0.1
    ) -> AlignmentTransform:
        """Estimate transform from a single point correspondence.

        This creates a transform where the pixel_point maps to robot_point,
        using the known scale.

        Args:
            pixel_point: (px, py) known pixel location.
            robot_point: (rx, ry) corresponding robot location in mm.
            known_scale: Scale factor (mm/pixel), defaults to 0.1.

        Returns:
            AlignmentTransform with estimated parameters.
        """
        px, py = pixel_point
        rx, ry = robot_point

        # The pixel origin is where robot origin (0, y_offset) would be
        # Given: rx = (px - pixel_origin_x) * scale + robot_origin_x
        # And:   ry = -(py - pixel_origin_y) * scale + robot_origin_y
        #
        # If we assume robot_origin_x = 0 and robot_origin_y = ry (current point):
        # Then: 0 = (px - pixel_origin_x) * scale
        # So: pixel_origin_x = px
        #
        # For Y (with negation): robot_origin_y = -(-scale * pixel_origin_y) + ry

        transform = AlignmentTransform(
            pixel_origin_x=px,
            pixel_origin_y=py,
            robot_origin_x=rx,
            robot_origin_y=ry,
            scale=known_scale,
            rotation_deg=0.0,
        )

        return transform

    def refine_transform_from_two_points(
        self,
        pixel_points: List[Tuple[float, float]],
        robot_points: List[Tuple[float, float]]
    ) -> AlignmentTransform:
        """Refine transform from two point correspondences.

        This allows estimating both scale and rotation.

        Args:
            pixel_points: List of 2 pixel coordinates.
            robot_points: List of 2 corresponding robot coordinates.

        Returns:
            AlignmentTransform with refined parameters.
        """
        if len(pixel_points) != 2 or len(robot_points) != 2:
            raise ValueError("Need exactly 2 point pairs")

        # Calculate distances in both coordinate systems
        px1, py1 = pixel_points[0]
        px2, py2 = pixel_points[1]
        rx1, ry1 = robot_points[0]
        rx2, ry2 = robot_points[1]

        pixel_dist = math.sqrt((px2 - px1)**2 + (py2 - py1)**2)
        robot_dist = math.sqrt((rx2 - rx1)**2 + (ry2 - ry1)**2)

        if pixel_dist < 1:
            raise ValueError("Pixel points too close together")

        # Scale
        scale = robot_dist / pixel_dist

        # Calculate angles
        pixel_angle = math.atan2(py2 - py1, px2 - px1)
        robot_angle = math.atan2(ry2 - ry1, rx2 - rx1)

        # Rotation needed (accounting for Y flip)
        rotation_rad = robot_angle + pixel_angle  # + because of Y flip
        rotation_deg = math.degrees(rotation_rad)

        # Use first point to establish origins
        # We'll compute what pixel origin gives the correct robot position
        cos_r = math.cos(rotation_rad)
        sin_r = math.sin(rotation_rad)

        # Trial transform with pixel origin at (0,0)
        # Then adjust based on first point
        dx = px1 * cos_r - py1 * sin_r
        dy = px1 * sin_r + py1 * cos_r

        # robot = (pixel - origin) * scale * rotation + robot_origin
        # rx1 = dx * scale + robot_origin_x => robot_origin_x = rx1 - dx * scale
        # But this gets complex with rotation...

        # Simpler: set pixel_origin to first pixel point, robot_origin to first robot point
        transform = AlignmentTransform(
            pixel_origin_x=px1,
            pixel_origin_y=py1,
            robot_origin_x=rx1,
            robot_origin_y=ry1,
            scale=scale,
            rotation_deg=rotation_deg,
        )

        return transform

    def compute_continuation_line(
        self,
        endpoint: Tuple[float, float],
        direction_deg: float,
        length_mm: float = 30.0
    ) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """Compute a continuation line from an endpoint.

        Args:
            endpoint: (x, y) starting point in robot coordinates (mm).
            direction_deg: Direction to draw in degrees.
            length_mm: Length of continuation line.

        Returns:
            Tuple of (start_point, end_point) in robot coordinates.
        """
        direction_rad = math.radians(direction_deg)

        start = endpoint
        end = (
            endpoint[0] + length_mm * math.cos(direction_rad),
            endpoint[1] + length_mm * math.sin(direction_rad),
        )

        return (start, end)
