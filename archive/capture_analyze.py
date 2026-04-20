#!/usr/bin/env python3
"""Step 3: Capture doodles and analyze them - Fixed pipeline."""

import cv2 as cv
import numpy as np
import json
import time
import os
from datetime import datetime

CALIBRATION_FILE = "calibration.json"
OUTPUT_DIR = "captures"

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


def zhang_suen_thinning(img):
    """Zhang-Suen thinning algorithm for proper skeletonization."""
    # Ensure binary image (0 and 1)
    skeleton = (img > 0).astype(np.uint8)

    def neighbors(y, x, image):
        """Get 8-neighbors in clockwise order starting from top."""
        return [
            image[y-1, x],   # P2 (top)
            image[y-1, x+1], # P3
            image[y, x+1],   # P4 (right)
            image[y+1, x+1], # P5
            image[y+1, x],   # P6 (bottom)
            image[y+1, x-1], # P7
            image[y, x-1],   # P8 (left)
            image[y-1, x-1], # P9
        ]

    def transitions(neighbors):
        """Count 0->1 transitions in the sequence."""
        n = neighbors + [neighbors[0]]  # Wrap around
        return sum((n[i] == 0 and n[i+1] == 1) for i in range(8))

    changing = True
    while changing:
        changing = False

        # Step 1
        to_delete = []
        for y in range(1, skeleton.shape[0] - 1):
            for x in range(1, skeleton.shape[1] - 1):
                if skeleton[y, x] == 0:
                    continue
                n = neighbors(y, x, skeleton)
                n_count = sum(n)
                if 2 <= n_count <= 6:
                    if transitions(n) == 1:
                        # P2 * P4 * P6 = 0
                        if n[0] * n[2] * n[4] == 0:
                            # P4 * P6 * P8 = 0
                            if n[2] * n[4] * n[6] == 0:
                                to_delete.append((y, x))

        for y, x in to_delete:
            skeleton[y, x] = 0
            changing = True

        # Step 2
        to_delete = []
        for y in range(1, skeleton.shape[0] - 1):
            for x in range(1, skeleton.shape[1] - 1):
                if skeleton[y, x] == 0:
                    continue
                n = neighbors(y, x, skeleton)
                n_count = sum(n)
                if 2 <= n_count <= 6:
                    if transitions(n) == 1:
                        # P2 * P4 * P8 = 0
                        if n[0] * n[2] * n[6] == 0:
                            # P2 * P6 * P8 = 0
                            if n[0] * n[4] * n[6] == 0:
                                to_delete.append((y, x))

        for y, x in to_delete:
            skeleton[y, x] = 0
            changing = True

    return skeleton * 255


def process_image(img):
    """Process image to extract scribble features."""
    print("  Converting to grayscale...")
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

    print("  Applying Gaussian blur...")
    blur = cv.GaussianBlur(gray, (5, 5), 0)

    print("  Thresholding (Otsu)...")
    # Use Otsu's method for cleaner binarization
    _, thresh = cv.threshold(blur, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)

    print("  Removing border noise...")
    # Clear border pixels to avoid edge artifacts
    border = 5
    thresh[:border, :] = 0
    thresh[-border:, :] = 0
    thresh[:, :border] = 0
    thresh[:, -border:] = 0

    print("  Morphological cleanup...")
    # Small opening to remove noise, then closing to fill small gaps
    kernel_small = np.ones((2, 2), np.uint8)
    kernel_med = np.ones((3, 3), np.uint8)
    clean = cv.morphologyEx(thresh, cv.MORPH_OPEN, kernel_small)
    clean = cv.morphologyEx(clean, cv.MORPH_CLOSE, kernel_med)

    print("  Skeletonizing (Zhang-Suen)...")
    skeleton = zhang_suen_thinning(clean)

    print("  Finding contours...")
    contours, _ = cv.findContours(clean, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    print(f"  Found {len(contours)} raw contours")

    return {
        'gray': gray,
        'thresh': thresh,
        'clean': clean,
        'skeleton': skeleton,
        'contours': list(contours)
    }


def find_endpoints_and_junctions(skeleton, min_distance=8):
    """Find endpoints and junctions in skeleton with proper branch validation."""
    h, w = skeleton.shape
    endpoints = []
    junction_candidates = []

    # Neighbor offsets for 8-connectivity (in order around the pixel)
    offsets = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]

    # Find all skeleton points
    skel_points = np.where(skeleton > 0)

    for py, px in zip(skel_points[0], skel_points[1]):
        # Skip points too close to border
        if py < 5 or py >= h - 5 or px < 5 or px >= w - 5:
            continue

        # Get neighbor pattern (which of 8 neighbors are on)
        neighbors = []
        for i, (dy, dx) in enumerate(offsets):
            if skeleton[py + dy, px + dx] > 0:
                neighbors.append(i)

        neighbor_count = len(neighbors)

        if neighbor_count == 1:
            endpoints.append((int(px), int(py)))
        elif neighbor_count >= 3:
            # Potential junction - but verify it's a real branch point
            # Count transitions from 0->1 going around the pixel
            # A true junction has multiple separate branches (multiple transitions)
            pattern = [1 if skeleton[py + dy, px + dx] > 0 else 0
                       for dy, dx in offsets]
            pattern.append(pattern[0])  # wrap around

            transitions = sum(1 for i in range(8) if pattern[i] == 0 and pattern[i+1] == 1)

            # True junction needs at least 3 separate branches (3+ transitions)
            if transitions >= 3:
                junction_candidates.append((int(px), int(py), transitions))

    # Filter points that are too close to each other
    def filter_close_points(points, min_dist):
        if not points:
            return []
        filtered = [points[0]]
        for p in points[1:]:
            too_close = False
            for existing in filtered:
                dist = np.sqrt((p[0] - existing[0])**2 + (p[1] - existing[1])**2)
                if dist < min_dist:
                    too_close = True
                    break
            if not too_close:
                filtered.append(p)
        return filtered

    endpoints = filter_close_points(endpoints, min_distance)

    # For junctions, also validate by checking branch directions
    validated_junctions = []
    for jx, jy, trans in junction_candidates:
        # Trace each branch direction and check angles between them
        branch_dirs = []
        trace_len = 5  # pixels to trace along each branch

        for dy, dx in offsets:
            if skeleton[jy + dy, jx + dx] > 0:
                # Trace this branch
                cy, cx = jy + dy, jx + dx
                for _ in range(trace_len):
                    # Find next pixel (not going back)
                    found_next = False
                    for ndy, ndx in offsets:
                        ny, nx = cy + ndy, cx + ndx
                        if (ny, nx) != (jy, jx) and 0 <= ny < h and 0 <= nx < w:
                            if skeleton[ny, nx] > 0:
                                cy, cx = ny, nx
                                found_next = True
                                break
                    if not found_next:
                        break

                # Direction vector from junction to traced point
                dir_x, dir_y = cx - jx, cy - jy
                if dir_x != 0 or dir_y != 0:
                    # Normalize
                    length = np.sqrt(dir_x**2 + dir_y**2)
                    branch_dirs.append((dir_x / length, dir_y / length))

        # Check if branches diverge significantly (angle > 30 degrees between any pair)
        if len(branch_dirs) >= 3:
            is_real_junction = False
            min_angle_threshold = np.cos(np.radians(30))  # ~0.866

            for i in range(len(branch_dirs)):
                for j in range(i + 1, len(branch_dirs)):
                    # Dot product gives cos(angle)
                    dot = branch_dirs[i][0] * branch_dirs[j][0] + branch_dirs[i][1] * branch_dirs[j][1]
                    # If angle > 30 degrees, dot < 0.866
                    if dot < min_angle_threshold:
                        is_real_junction = True
                        break
                if is_real_junction:
                    break

            if is_real_junction:
                validated_junctions.append((jx, jy))

    junctions = filter_close_points(validated_junctions, min_distance)

    return endpoints, junctions


def analyze(processed):
    """Extract metrics from processed image."""
    contours = processed['contours']
    skeleton = processed['skeleton']

    # Filter small contours (noise)
    min_area = 100
    valid_contours = [c for c in contours if cv.contourArea(c) > min_area]
    print(f"  Valid contours (area>{min_area}): {len(valid_contours)}")

    if not valid_contours:
        return {
            'num_strokes': 0,
            'total_area': 0,
            'bounding_box': None,
            'endpoints': [],
            'junctions': [],
            'skeleton_length': 0,
            'num_endpoints': 0,
            'num_junctions': 0
        }

    # Bounding box
    all_points = np.vstack(valid_contours)
    x, y, w, h = cv.boundingRect(all_points)

    # Total area
    total_area = sum(cv.contourArea(c) for c in valid_contours)

    # Skeleton length
    skeleton_length = np.count_nonzero(skeleton)
    print(f"  Skeleton length: {skeleton_length} px")

    # Find endpoints and junctions
    print("  Finding endpoints and junctions...")
    endpoints, junctions = find_endpoints_and_junctions(skeleton)
    print(f"  Endpoints: {len(endpoints)}, Junctions: {len(junctions)}")

    return {
        'num_strokes': len(valid_contours),
        'total_area': int(total_area),
        'bounding_box': [int(x), int(y), int(w), int(h)],
        'endpoints': endpoints,
        'junctions': junctions,
        'skeleton_length': int(skeleton_length),
        'num_endpoints': len(endpoints),
        'num_junctions': len(junctions)
    }


def create_visualization(original, processed, metrics):
    """Create visualization overlay."""
    vis = original.copy()

    # Draw contours in green
    valid_contours = [c for c in processed['contours'] if cv.contourArea(c) > 100]
    if valid_contours:
        cv.drawContours(vis, valid_contours, -1, (0, 255, 0), 2)

    # Overlay skeleton in blue
    skeleton_mask = processed['skeleton'] > 0
    vis[skeleton_mask] = [255, 100, 0]

    # Draw endpoints as red circles with labels
    for i, (x, y) in enumerate(metrics.get('endpoints', [])):
        cv.circle(vis, (x, y), 8, (0, 0, 255), -1)
        cv.circle(vis, (x, y), 8, (255, 255, 255), 2)

    # Draw junctions as yellow circles
    for (x, y) in metrics.get('junctions', []):
        cv.circle(vis, (x, y), 6, (0, 255, 255), -1)
        cv.circle(vis, (x, y), 6, (255, 255, 255), 2)

    # Draw bounding box
    if metrics.get('bounding_box'):
        bx, by, bw, bh = metrics['bounding_box']
        cv.rectangle(vis, (bx, by), (bx+bw, by+bh), (255, 0, 255), 2)

    # Add text summary
    cv.putText(vis, f"Strokes: {metrics['num_strokes']}", (10, 30),
               cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv.putText(vis, f"Endpoints: {metrics['num_endpoints']} (red)", (10, 60),
               cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv.putText(vis, f"Junctions: {metrics['num_junctions']} (yellow)", (10, 90),
               cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    return vis


def main():
    print("="*50)
    print("CAPTURE & ANALYZE")
    print("="*50)

    # Load calibration
    matrix, output_size = load_calibration()
    if matrix is None:
        print("ERROR: No calibration found. Run calibrate.py first.")
        return

    print(f"Calibration loaded. Output size: {output_size}")

    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Find session number
    existing = [d for d in os.listdir(OUTPUT_DIR) if d.startswith("session_")]
    session_num = len(existing) + 1
    session_dir = os.path.join(OUTPUT_DIR, f"session_{session_num:03d}")
    os.makedirs(session_dir, exist_ok=True)
    print(f"Session: {session_dir}")

    # Find camera - try harder
    cap = None
    print("Searching for camera...")
    for i in range(3):  # Only try 0, 1, 2
        print(f"  Trying camera {i}...", end=" ")
        test_cap = cv.VideoCapture(i)
        if test_cap.isOpened():
            # Wait longer for camera to initialize
            time.sleep(1.0)
            # Try multiple reads
            for attempt in range(10):
                ret, frame = test_cap.read()
                if ret and frame is not None:
                    print(f"OK!")
                    cap = test_cap
                    break
                time.sleep(0.1)
            if cap:
                print(f"Using camera {i}")
                break
            else:
                print("no frames")
                test_cap.release()
        else:
            print("not found")

    if cap is None:
        print("\nNo camera found! Try:")
        print("  1. Reconnect USB cable")
        print("  2. Check System Settings > Privacy > Camera")
        return

    cap.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, 720)
    time.sleep(0.5)

    print("\nKeys: SPACE=capture, Q=quit")
    print("="*50)

    window_name = "Live View (SPACE to capture)"
    cv.namedWindow(window_name, cv.WINDOW_NORMAL)

    capture_count = 0

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        # Apply calibration
        rectified = cv.warpPerspective(frame, matrix, output_size)

        # Show live view
        display = rectified.copy()
        cv.putText(display, "SPACE=capture Q=quit", (10, 30),
                   cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv.imshow(window_name, display)

        key = cv.waitKey(30) & 0xFF

        if key == ord('q') or key == 27:
            break
        elif key == ord(' '):
            capture_count += 1
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            base_name = f"scribble_{timestamp}"

            print(f"\n{'='*40}")
            print(f"CAPTURE {capture_count}")
            print(f"{'='*40}")

            # Save raw
            raw_path = os.path.join(session_dir, f"{base_name}.png")
            cv.imwrite(raw_path, rectified)
            print(f"Saved raw: {raw_path}")

            try:
                # Process
                print("Processing...")
                processed = process_image(rectified)

                # Analyze
                print("Analyzing...")
                metrics = analyze(processed)

                # Save metrics
                metrics_path = os.path.join(session_dir, f"{base_name}_analysis.json")
                with open(metrics_path, 'w') as f:
                    json.dump(metrics, f, indent=2)
                print(f"Saved metrics: {metrics_path}")

                # Create and save visualization
                print("Creating visualization...")
                vis = create_visualization(rectified, processed, metrics)
                vis_path = os.path.join(session_dir, f"{base_name}_processed.png")
                cv.imwrite(vis_path, vis)
                print(f"Saved visualization: {vis_path}")

                # Show visualization
                cv.imshow("Analysis Result", vis)
                print("Done!")

            except Exception as e:
                print(f"ERROR during processing: {e}")
                import traceback
                traceback.print_exc()

    cap.release()
    cv.destroyAllWindows()
    print(f"\nSession complete. {capture_count} captures in {session_dir}")


if __name__ == "__main__":
    main()
