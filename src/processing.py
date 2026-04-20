"""OpenCV scribble processing pipeline."""

import cv2 as cv
import numpy as np


class ScribbleProcessor:
    """Process scribble images to extract skeleton and contours."""

    def __init__(
        self,
        blur_kernel: tuple[int, int] = (5, 5),
        adaptive_block_size: int = 11,
        adaptive_c: int = 2,
        morph_kernel_size: int = 3,
        min_component_area: int = 0,
    ):
        """Initialize processing parameters.

        Args:
            blur_kernel: Gaussian blur kernel size
            adaptive_block_size: Block size for adaptive thresholding
            adaptive_c: Constant subtracted from mean in adaptive threshold
            morph_kernel_size: Kernel size for morphological operations
            min_component_area: Remove connected components smaller than this
        """
        self.blur_kernel = blur_kernel
        self.adaptive_block_size = adaptive_block_size
        self.adaptive_c = adaptive_c
        self.min_component_area = min_component_area
        self.morph_kernel = np.ones(
            (morph_kernel_size, morph_kernel_size), np.uint8
        )

    def process(self, img: np.ndarray) -> dict:
        """Run the full processing pipeline on an image.

        Args:
            img: BGR image as numpy array

        Returns:
            Dictionary containing:
                - 'gray': Grayscale image
                - 'thresh': Binary threshold image
                - 'clean': Morphologically cleaned image
                - 'skeleton': Skeletonized image
                - 'contours': List of contours
        """
        gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
        blur = cv.GaussianBlur(gray, self.blur_kernel, 0)
        thresh = cv.adaptiveThreshold(
            blur, 255,
            cv.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv.THRESH_BINARY_INV,
            self.adaptive_block_size,
            self.adaptive_c
        )
        clean = cv.morphologyEx(thresh, cv.MORPH_CLOSE, self.morph_kernel)

        # Remove small connected components (noise blobs)
        if self.min_component_area > 0:
            num_labels, labels, stats, _ = cv.connectedComponentsWithStats(
                clean, connectivity=8
            )
            for i in range(1, num_labels):
                if stats[i, cv.CC_STAT_AREA] < self.min_component_area:
                    clean[labels == i] = 0

        skeleton = cv.ximgproc.thinning(clean)
        contours, _ = cv.findContours(
            clean, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
        )
        return {
            'gray': gray,
            'thresh': thresh,
            'clean': clean,
            'skeleton': skeleton,
            'contours': list(contours)
        }

    def create_visualization(
        self,
        img: np.ndarray,
        processed: dict,
        endpoints: list[tuple[int, int]] | None = None,
        junctions: list[tuple[int, int]] | None = None
    ) -> np.ndarray:
        """Create a visualization overlay showing processing results.

        Args:
            img: Original BGR image
            processed: Dictionary from process() method
            endpoints: List of (x, y) endpoint coordinates
            junctions: List of (x, y) junction coordinates

        Returns:
            Visualization image with overlays
        """
        vis = img.copy()

        # Draw contours in green
        cv.drawContours(vis, processed['contours'], -1, (0, 255, 0), 1)

        # Overlay skeleton in blue
        skeleton_rgb = cv.cvtColor(processed['skeleton'], cv.COLOR_GRAY2BGR)
        skeleton_mask = processed['skeleton'] > 0
        vis[skeleton_mask] = [255, 100, 0]  # Blue for skeleton

        # Draw endpoints as red circles
        if endpoints:
            for x, y in endpoints:
                cv.circle(vis, (x, y), 5, (0, 0, 255), -1)

        # Draw junctions as yellow circles
        if junctions:
            for x, y in junctions:
                cv.circle(vis, (x, y), 5, (0, 255, 255), -1)

        return vis
