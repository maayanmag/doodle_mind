# Closed-Loop Robotic Drawing Integration

You are now extending the existing interactive computer-vision drawing system we built so far into a closed physical loop with a real robotic plotter.

## Current system state
- A working OpenCV camera analysis pipeline already exists (you built it earlier).
- The system detects hand-drawn lines and performs live visual analysis.
- We now want to connect this analysis to a physical drawing robot.

## Physical robot
- Robot type: BrachioGraph-style 2-servo plotter arm + lift servo.
- Controller: ESP32 Dev Module connected via USB serial  
  Device path: `/dev/cu.usbserial-0001`
- Servo driver: PCA9685 over I2C.
- Servo channel mapping:  
  - `0` → BASE rotation  
  - `1` → ELBOW joint  
  - `2` → LIFT (pen up/down)

## Existing firmware reference
- A minimal working firmware already exists and can move the arm in smooth continuous motion.  
- It is stored in the project under the sub folder "firmware/". 


### Key known calibration values from experiments
- BASE_CENTER ≈ 1550 µs  
- ELBOW_CENTER ≈ 1600 µs  
- LIFT_DOWN ≈ 2400–2450 µs  
- PCA9685 frequency: 50 Hz  
- Motion smoothing uses cosine easing interpolation.  
- The arm is physically capable of drawing continuous curves on paper.

## What you must implement now

### 1. ESP32 integration
- Detect the ESP32 serial device.
- Provide a reliable way to:
- compile
- flash
- send runtime commands over serial
- Treat the ESP32 as the real-time motion executor.

### 2. Full servo calibration workflow
Create a guided calibration mode that determines:
- true center for BASE and ELBOW
- precise LIFT_UP and LIFT_DOWN
- a PARK position where the pen exits the drawing frame

Calibration must be:
- interactive
- repeatable
- physically safe for the arm

### 3. Vision-to-motion alignment calibration
Design an initial calibration experience that:
- places the pen tip on the end of the longest detected line from the OpenCV analysis
- continues drawing in the exact same direction as that line
- verifies spatial agreement between:
- camera coordinates
- robot XY workspace

This is the first step toward closed-loop drawing continuation.

### 4. Architectural direction (important)
From this point forward:
- The camera becomes the perceptual input.
- The ESP32 + arm becomes the physical actuator.

The system should evolve toward:
vision → geometric interpretation → motion planning → serial commands → physical drawing.


Design clean abstractions for this pipeline.

## Constraints
- Keep firmware simple and deterministic.
- Keep calibration tools clear and human-guided.
- Prefer small verifiable steps over large rewrites.
- Do not jump to SVG plotting yet — focus on calibration and alignment first.

## First concrete deliverable
Produce:
1. A serial protocol design between host (Python/OpenCV) and ESP32.
2. A calibration firmware mode for the ESP32.
3. A host-side calibration script that:
   - communicates with the ESP32
   - uses camera feedback
   - confirms alignment

Stop after this milestone.

If anything is unclear, ask focused technical questions before coding.

