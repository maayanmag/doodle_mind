"""Scribble characterization and metrics extraction."""

import json
from dataclasses import dataclass, asdict
import cv2 as cv
import numpy as np


@dataclass
class ScribbleMetrics:
    """Container for scribble characterization metrics."""
    total_contour_area: int
    num_stroke_components: int
    bounding_box: tuple[int, int, int, int]  # x, y, w, h
    num_endpoints: int
    num_junctions: int
    dominant_orientation_degrees: float
    total_skeleton_length: int
    endpoints: list[tuple[int, int]]
    junctions: list[tuple[int, int]]

    def to_dict(self) -> dict:
        d = asdict(self)
        # Convert numpy types to native Python types for JSON serialization
        for key, val in d.items():
            if hasattr(val, 'item'):  # numpy scalar
                d[key] = val.item()
            elif isinstance(val, (list, tuple)):
                d[key] = [
                    tuple(int(x) for x in item) if isinstance(item, tuple) else item
                    for item in val
                ]
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


class ScribbleAnalyzer:
    """Analyze processed scribble images to extract metrics."""

    def __init__(self, min_contour_area: int = 50):
        """Initialize analyzer.

        Args:
            min_contour_area: Minimum contour area to consider as a stroke
        """
        self.min_contour_area = min_contour_area

    def analyze(self, processed: dict) -> ScribbleMetrics:
        """Analyze processed scribble data.

        Args:
            processed: Dictionary from ScribbleProcessor.process()

        Returns:
            ScribbleMetrics object with all characterization data
        """
        skeleton = processed['skeleton']
        contours = processed['contours']

        # Filter contours by minimum area
        valid_contours = [
            c for c in contours if cv.contourArea(c) >= self.min_contour_area
        ]

        # Total contour area
        total_area = sum(cv.contourArea(c) for c in valid_contours)

        # Number of stroke components
        num_components = len(valid_contours)

        # Combined bounding box
        if valid_contours:
            all_points = np.vstack(valid_contours)
            x, y, w, h = cv.boundingRect(all_points)
            bounding_box = (x, y, w, h)
        else:
            bounding_box = (0, 0, 0, 0)

        # Find endpoints and junctions from skeleton
        endpoints, junctions = self._find_skeleton_features(skeleton)

        # Dominant orientation using PCA on skeleton points
        orientation = self._compute_orientation(skeleton)

        # Total skeleton length (count of skeleton pixels)
        skeleton_length = int(np.sum(skeleton > 0))

        return ScribbleMetrics(
            total_contour_area=int(total_area),
            num_stroke_components=num_components,
            bounding_box=bounding_box,
            num_endpoints=len(endpoints),
            num_junctions=len(junctions),
            dominant_orientation_degrees=orientation,
            total_skeleton_length=skeleton_length,
            endpoints=endpoints,
            junctions=junctions
        )

    def _find_skeleton_features(
        self, skeleton: np.ndarray
    ) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        """Find endpoints and junctions in skeleton image.

        Endpoints: pixels with exactly 1 neighbor
        Junctions: pixels with 3+ neighbors

        Args:
            skeleton: Binary skeleton image

        Returns:
            Tuple of (endpoints, junctions) as lists of (x, y) coordinates
        """
        endpoints = []
        junctions = []

        # Pad to avoid boundary issues
        padded = np.pad(skeleton, 1, mode='constant', constant_values=0)

        # Find all skeleton pixels
        skel_points = np.argwhere(padded > 0)

        for y, x in skel_points:
            # Count 8-connected neighbors
            neighborhood = padded[y-1:y+2, x-1:x+2]
            neighbor_count = np.sum(neighborhood > 0) - 1  # Subtract self

            # Adjust coordinates for padding
            real_x, real_y = x - 1, y - 1

            if neighbor_count == 1:
                endpoints.append((real_x, real_y))
            elif neighbor_count >= 3:
                junctions.append((real_x, real_y))

        return endpoints, junctions

    def _compute_orientation(self, skeleton: np.ndarray) -> float:
        """Compute dominant orientation of skeleton using PCA.

        Args:
            skeleton: Binary skeleton image

        Returns:
            Dominant orientation in degrees (0-180)
        """
        points = np.argwhere(skeleton > 0)
        if len(points) < 2:
            return 0.0

        # PCA to find principal direction
        mean = np.mean(points, axis=0)
        centered = points - mean
        cov = np.cov(centered.T)

        if cov.shape == ():
            return 0.0

        eigenvalues, eigenvectors = np.linalg.eig(cov)
        principal_idx = np.argmax(eigenvalues)
        principal_vec = eigenvectors[:, principal_idx]

        # Convert to angle (note: y comes first in argwhere)
        angle_rad = np.arctan2(principal_vec[1], principal_vec[0])
        angle_deg = np.degrees(angle_rad)

        # Normalize to 0-180 range
        if angle_deg < 0:
            angle_deg += 180

        return round(angle_deg, 1)

    def print_summary(self, metrics: ScribbleMetrics):
        """Print a human-readable summary of metrics."""
        print("\n" + "=" * 50)
        print("SCRIBBLE ANALYSIS")
        print("=" * 50)
        print(f"Total contour area:     {metrics.total_contour_area:,} pixels")
        print(f"Stroke components:      {metrics.num_stroke_components}")
        x, y, w, h = metrics.bounding_box
        print(f"Bounding box:           ({x}, {y}) {w}x{h}")
        print(f"Endpoints:              {metrics.num_endpoints}")
        print(f"Junctions:              {metrics.num_junctions}")
        print(f"Dominant orientation:   {metrics.dominant_orientation_degrees}°")
        print(f"Skeleton length:        {metrics.total_skeleton_length:,} pixels")
        print("=" * 50 + "\n")
