#!/usr/bin/env python3
"""
Doodle Analysis Tool
Reads images from the 'doodles' folder and performs OpenCV analysis.
Run this to verify image reading and interpretation before camera integration.
"""

import cv2
import numpy as np
import os
from pathlib import Path


def load_image(image_path: str) -> tuple[np.ndarray | None, str]:
    """Load an image and return it with status message."""
    img = cv2.imread(image_path)
    if img is None:
        return None, f"Failed to load: {image_path}"
    return img, f"Loaded: {image_path} - Shape: {img.shape}"


def preprocess_doodle(img: np.ndarray) -> dict:
    """
    Preprocess a doodle image and return analysis data.
    Returns dict with processed images and metrics.
    """
    result = {}

    # Original
    result['original'] = img.copy()
    result['original_shape'] = img.shape

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    result['grayscale'] = gray

    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    result['blurred'] = blurred

    # Binary threshold (for white paper with dark drawings)
    _, binary = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY_INV)
    result['binary'] = binary

    # Adaptive threshold (better for varying lighting)
    adaptive = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 11, 2
    )
    result['adaptive'] = adaptive

    # Edge detection
    edges = cv2.Canny(blurred, 50, 150)
    result['edges'] = edges

    # Find contours on binary image
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    result['contour_count'] = len(contours)

    # Draw contours on copy
    contour_img = img.copy()
    cv2.drawContours(contour_img, contours, -1, (0, 255, 0), 2)
    result['contours'] = contour_img

    # Calculate coverage (how much of the image has drawing)
    white_pixels = np.sum(binary > 0)
    total_pixels = binary.shape[0] * binary.shape[1]
    result['coverage_percent'] = (white_pixels / total_pixels) * 100

    # Bounding box of all content
    if contours:
        all_points = np.vstack(contours)
        x, y, w, h = cv2.boundingRect(all_points)
        result['bounding_box'] = (x, y, w, h)
        bbox_img = img.copy()
        cv2.rectangle(bbox_img, (x, y), (x+w, y+h), (0, 0, 255), 2)
        result['bbox_image'] = bbox_img
    else:
        result['bounding_box'] = None
        result['bbox_image'] = img.copy()

    return result


def display_analysis(name: str, analysis: dict):
    """Display all analysis images in windows."""
    print(f"\n=== Analysis for: {name} ===")
    print(f"  Original shape: {analysis['original_shape']}")
    print(f"  Contours found: {analysis['contour_count']}")
    print(f"  Drawing coverage: {analysis['coverage_percent']:.2f}%")
    if analysis['bounding_box']:
        x, y, w, h = analysis['bounding_box']
        print(f"  Bounding box: x={x}, y={y}, w={w}, h={h}")

    # Create a combined view
    h, w = analysis['grayscale'].shape

    # Resize all to same size for display
    target_size = (300, 300)

    def resize_for_display(img):
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        return cv2.resize(img, target_size)

    # Create grid of images
    row1 = np.hstack([
        resize_for_display(analysis['original']),
        resize_for_display(analysis['grayscale']),
        resize_for_display(analysis['binary']),
    ])
    row2 = np.hstack([
        resize_for_display(analysis['adaptive']),
        resize_for_display(analysis['edges']),
        resize_for_display(analysis['contours']),
    ])

    grid = np.vstack([row1, row2])

    # Add labels
    font = cv2.FONT_HERSHEY_SIMPLEX
    labels = ['Original', 'Grayscale', 'Binary', 'Adaptive', 'Edges', 'Contours']
    positions = [(10, 25), (310, 25), (610, 25), (10, 325), (310, 325), (610, 325)]
    for label, pos in zip(labels, positions):
        cv2.putText(grid, label, pos, font, 0.6, (0, 255, 255), 2)

    return grid


def analyze_folder(doodles_path: str):
    """Analyze all images in the doodles folder."""
    doodles_dir = Path(doodles_path)

    if not doodles_dir.exists():
        print(f"Creating doodles folder at: {doodles_dir}")
        doodles_dir.mkdir(parents=True)
        print("Please add sample images to the 'doodles' folder and run again.")
        print("You can organize them in subfolders like:")
        print("  doodles/circles/")
        print("  doodles/lines/")
        print("  doodles/complex/")
        return

    # Collect all images
    image_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp'}
    images = []

    for root, dirs, files in os.walk(doodles_dir):
        for file in files:
            if Path(file).suffix.lower() in image_extensions:
                images.append(os.path.join(root, file))

    if not images:
        print(f"No images found in {doodles_dir}")
        print("Supported formats: PNG, JPG, JPEG, BMP, TIFF, WEBP")
        return

    print(f"Found {len(images)} images to analyze")
    print("Press any key to advance, 'q' to quit, 's' to save current analysis")

    # Create output folder for saved analyses
    output_dir = doodles_dir / "analysis_output"
    output_dir.mkdir(exist_ok=True)

    for i, image_path in enumerate(images):
        img, status = load_image(image_path)
        print(f"\n[{i+1}/{len(images)}] {status}")

        if img is None:
            continue

        # Get relative path for display
        rel_path = os.path.relpath(image_path, doodles_dir)

        # Perform analysis
        analysis = preprocess_doodle(img)

        # Display
        grid = display_analysis(rel_path, analysis)

        window_name = f"Doodle Analysis - {rel_path}"
        cv2.imshow(window_name, grid)

        key = cv2.waitKey(0) & 0xFF

        if key == ord('q'):
            print("Quitting...")
            break
        elif key == ord('s'):
            # Save the analysis grid
            save_name = Path(rel_path).stem + "_analysis.png"
            save_path = output_dir / save_name
            cv2.imwrite(str(save_path), grid)
            print(f"Saved analysis to: {save_path}")

        cv2.destroyWindow(window_name)

    cv2.destroyAllWindows()
    print("\n=== Analysis Complete ===")


def main():
    print("=" * 50)
    print("Doodle Mind - Image Analysis Tool")
    print("=" * 50)

    # Get the doodles folder path
    script_dir = Path(__file__).parent
    doodles_path = script_dir / "doodles"

    print(f"Looking for doodles in: {doodles_path}")

    analyze_folder(str(doodles_path))


if __name__ == "__main__":
    main()
