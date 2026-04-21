# Subconscious Scribble Collaborator

Therapeutic / collaborative robotic continuation of free human scribbling

## One-line Goal

A robotic BrachioGraph-style arm continues a human's free, expressive scribble (in a different color) in a way that feels supportive, coherent and meaningful — as if helping complete an unconscious / emotional expression.

## Hardware Setup

- **Computer**: MacBook Pro 14" 2023 – Apple M3 – 16 GB – macOS 15.2 (or later)
- **Camera**: Intel RealSense F200 (front RGB only) – connected via USB  
  Model ID: UVC Camera, VendorID_32902 ProductID_2662
- **Controller**: Arduino Mega 2560
- **PWM driver**: PCA9685 (16-channel)
- **Servos**: 3 × hobby servos (MG996R or similar) in classic BrachioGraph geometry  
  (two shoulder joints + pen lift)

## Core Interaction Loop (high level)

1. Human draws freely with one pen color
2. Human signals end-of-turn (`DONE` via serial monitor, later physical button)
3. System captures image → analyzes scribble → finds continuation candidates
4. Robot continues drawing (other color) from one or more logical starting points
5. After defined amount / command (`STOP` / timeout / enough added length) → pen up + park arm safely
6. Human may add more → repeat

## Development Phases – Strict Order

### Phase 0 – Camera & Basic Capture  
**(FIRST & MOST IMPORTANT PHASE – MUST BE STABLE BEFORE ANYTHING ELSE)**

**Objective**  
Prove that the camera sees the paper correctly and that OpenCV can reliably detect + characterize the current scribble.

**Deliverables**

- Live preview window showing the RGB stream from RealSense F200
- Button / key press:
  - saves a clean, high-resolution still image (PNG) to dedicated folder  
    Example path: `./captures/session_001/scribble_20260203_1751.png`
  - runs basic OpenCV processing pipeline on the saved image
  - creates and saves a second processed image showing the result clearly  
    (contours / skeleton / endpoints highlighted)
  - prints / logs a short characterization of the detected scribble

**Minimum Scribble Characterization** (printed & optionally saved to txt/json per capture)

- total contour area (pixels)
- number of separate stroke components (after reasonable morphological closing)
- approximate bounding box (x, y, w, h)
- number of detected endpoints (skeleton tips)
- number of detected junctions / branch points
- dominant direction(s) / orientation angle(s) of longest strokes (simple PCA or Hough)
- total approximate length of skeletonized strokes (in pixels)

**Recommended initial OpenCV pipeline** (to be tuned later)

```python
import cv2 as cv
import numpy as np

# rough skeleton
gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
blur = cv.GaussianBlur(gray, (5,5), 0)
thresh = cv.adaptiveThreshold(blur, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C,
                              cv.THRESH_BINARY_INV, 11, 2)
clean = cv.morphologyEx(thresh, cv.MORPH_CLOSE, np.ones((3,3), np.uint8))
skeleton = cv.ximgproc.thinning(clean)   # or skimage.morphology.skeletonize

# contours
contours, _ = cv.findContours(clean, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
if contours:
    main_contour = max(contours, key=cv.contourArea)
    # etc.

### Success criteria

- Point camera at paper with random scribble
- Press key → two files saved:
  - raw capture (high-resolution PNG)
  - processed visualization (contours / skeleton / endpoints highlighted)
- Console shows reasonable numbers:
  - contour area
  - number of endpoints
  - approximate stroke length
  - (and other basic metrics defined in the main spec)
- Works consistently under normal desk lighting (no extreme shadows / overexposure)

## Phase 1 – Arm movement & coordinate system basics

- Arduino + PCA9685 receives simple serial commands  
  Examples: `M x y`, `U`, `D`, `H`, …
- Python sends commands → robot moves reasonably (visually believable motion)
- Manual calibration of real-world coordinates → servo angles mapping  
  (paper plane → servo pulse values table or function)
- Simple `move_to_mm(x, y)` function implemented (pen-up movement)

## Phase 2 – Scribble → continuation candidates

- Find 3–8 strongest / most promising continuation starting points (endpoints)
- Sort or rank them by heuristic, examples:
  - curvature just before the endpoint
  - length of the stroke leading to the point
  - distance from image/paper center
  - direction consistency with nearby strokes
  - (other rules to be defined)

## Phase 3 – Simple continuation strategies  
(ordered from simplest to more expressive)

- straight line (constant direction extrapolation)
- quadratic / cubic fit (smooth polynomial continuation)
- mirror / symmetry (reflective continuation across detected axes)
- gentle random walk (organic, small perturbations)

## Phase 4 – Full loop & safety

- `DONE` received → capture image → analyze scribble → choose strategy → draw for 5–30 seconds (configurable)
- `STOP` command / max drawing time / max added stroke length reached →  
  immediately lift pen + move arm to safe/park position