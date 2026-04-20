#!/usr/bin/env python3
"""Web-based capture application using Flask.

Usage:
    python src/web_capture.py

Then open http://localhost:5000 in your browser.
"""

import sys
import json
from datetime import datetime
from pathlib import Path
from threading import Lock
import cv2 as cv
import numpy as np
from flask import Flask, Response, render_template_string, request, jsonify

from camera import Camera, list_available_cameras
from calibration import PaperCalibration
from processing import ScribbleProcessor
from analysis import ScribbleAnalyzer

app = Flask(__name__)

# Global state
camera: Camera | None = None
calibration: PaperCalibration | None = None
processor: ScribbleProcessor | None = None
analyzer: ScribbleAnalyzer | None = None
frame_lock = Lock()
latest_frame = None
calibration_clicks = []
project_root: Path | None = None

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Scribble Capture</title>
    <style>
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: #1a1a2e;
            color: #eee;
            margin: 0;
            padding: 20px;
        }
        h1 { color: #00d4ff; margin-bottom: 10px; }
        .container { display: flex; gap: 20px; flex-wrap: wrap; }
        .video-container {
            position: relative;
            border: 2px solid #333;
            border-radius: 8px;
            overflow: hidden;
        }
        #video { cursor: crosshair; display: block; }
        .controls {
            display: flex;
            gap: 10px;
            margin: 15px 0;
            flex-wrap: wrap;
        }
        button {
            padding: 12px 24px;
            font-size: 16px;
            border: none;
            border-radius: 6px;
            cursor: pointer;
            transition: all 0.2s;
        }
        .btn-capture { background: #00d4ff; color: #000; }
        .btn-calibrate { background: #ff6b6b; color: #fff; }
        .btn-reset { background: #666; color: #fff; }
        button:hover { transform: scale(1.05); }
        button:disabled { opacity: 0.5; cursor: not-allowed; transform: none; }
        .status {
            padding: 10px 15px;
            border-radius: 6px;
            margin: 10px 0;
            font-family: monospace;
        }
        .status-ok { background: #2a5a2a; }
        .status-warn { background: #5a5a2a; }
        .status-info { background: #2a2a5a; }
        #log {
            background: #0a0a15;
            border: 1px solid #333;
            border-radius: 6px;
            padding: 15px;
            max-height: 200px;
            overflow-y: auto;
            font-family: monospace;
            font-size: 13px;
        }
        .log-entry { margin: 3px 0; }
        .sidebar { min-width: 300px; }
        #calibration-hint {
            display: none;
            position: absolute;
            top: 10px;
            left: 10px;
            background: rgba(255,107,107,0.9);
            color: #fff;
            padding: 10px 15px;
            border-radius: 6px;
            font-weight: bold;
        }
    </style>
</head>
<body>
    <h1>Scribble Capture</h1>

    <div class="container">
        <div>
            <div class="video-container">
                <img id="video" src="/video_feed" width="800" height="600" onclick="handleClick(event)">
                <div id="calibration-hint">Click corner <span id="corner-num">1</span>/4</div>
            </div>
            <div class="controls">
                <button class="btn-capture" onclick="capture()">📷 Capture (Space)</button>
                <button class="btn-calibrate" onclick="startCalibration()">📐 Calibrate (C)</button>
                <button class="btn-reset" onclick="resetCalibration()">🔄 Reset (R)</button>
            </div>
        </div>

        <div class="sidebar">
            <div id="status" class="status status-info">Loading...</div>
            <h3>Log</h3>
            <div id="log"></div>
        </div>
    </div>

    <script>
        let calibrating = false;
        let calibrationClicks = [];

        function log(msg) {
            const logDiv = document.getElementById('log');
            const entry = document.createElement('div');
            entry.className = 'log-entry';
            entry.textContent = `[${new Date().toLocaleTimeString()}] ${msg}`;
            logDiv.appendChild(entry);
            logDiv.scrollTop = logDiv.scrollHeight;
        }

        function updateStatus() {
            fetch('/status').then(r => r.json()).then(data => {
                const el = document.getElementById('status');
                if (data.calibrated) {
                    el.textContent = '✅ Calibrated - Ready to capture';
                    el.className = 'status status-ok';
                } else {
                    el.textContent = '⚠️ Not calibrated - Press C to calibrate';
                    el.className = 'status status-warn';
                }
            });
        }

        function startCalibration() {
            calibrating = true;
            calibrationClicks = [];
            document.getElementById('calibration-hint').style.display = 'block';
            document.getElementById('corner-num').textContent = '1';
            fetch('/calibration/start', {method: 'POST'});
            log('Calibration started - click 4 corners (TL, TR, BR, BL)');
        }

        function resetCalibration() {
            calibrating = false;
            calibrationClicks = [];
            document.getElementById('calibration-hint').style.display = 'none';
            fetch('/calibration/reset', {method: 'POST'}).then(() => {
                log('Calibration reset');
                updateStatus();
            });
        }

        function handleClick(event) {
            if (!calibrating) return;

            const rect = event.target.getBoundingClientRect();
            const x = Math.round((event.clientX - rect.left) * (event.target.naturalWidth / rect.width));
            const y = Math.round((event.clientY - rect.top) * (event.target.naturalHeight / rect.height));

            calibrationClicks.push([x, y]);
            log(`Corner ${calibrationClicks.length}: (${x}, ${y})`);
            document.getElementById('corner-num').textContent = calibrationClicks.length + 1;

            if (calibrationClicks.length >= 4) {
                fetch('/calibration/set', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({corners: calibrationClicks})
                }).then(r => r.json()).then(data => {
                    if (data.success) {
                        log('Calibration complete!');
                    } else {
                        log('Calibration failed: ' + data.error);
                    }
                    calibrating = false;
                    document.getElementById('calibration-hint').style.display = 'none';
                    updateStatus();
                });
            }
        }

        function capture() {
            log('Capturing...');
            fetch('/capture', {method: 'POST'}).then(r => r.json()).then(data => {
                if (data.success) {
                    log('Saved: ' + data.files.join(', '));
                    if (data.metrics) {
                        log(`Analysis: ${data.metrics.num_strokes} strokes, ${data.metrics.total_length}px total`);
                    }
                } else {
                    log('Capture failed: ' + data.error);
                }
            });
        }

        document.addEventListener('keydown', (e) => {
            if (e.code === 'Space') { e.preventDefault(); capture(); }
            else if (e.code === 'KeyC') { startCalibration(); }
            else if (e.code === 'KeyR') { resetCalibration(); }
        });

        updateStatus();
        setInterval(updateStatus, 5000);
        log('Ready');
    </script>
</body>
</html>
"""


def generate_frames():
    """Generate MJPEG frames for streaming."""
    global latest_frame
    while True:
        if camera is None:
            continue
        frame = camera.get_frame()
        if frame is None:
            continue

        with frame_lock:
            latest_frame = frame.copy()

        # Apply calibration for display
        if calibration and calibration.is_calibrated():
            display = calibration.apply(frame)
        else:
            display = frame

        # Draw calibration corners if set
        if calibration and calibration.corners:
            for i, (x, y) in enumerate(calibration.corners):
                cv.circle(display if not calibration.is_calibrated() else frame,
                         (x, y), 8, (0, 255, 0), -1)
                cv.putText(display if not calibration.is_calibrated() else frame,
                          str(i+1), (x+10, y-10), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Encode frame
        ret, buffer = cv.imencode('.jpg', display, [cv.IMWRITE_JPEG_QUALITY, 80])
        if not ret:
            continue

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')


@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/status')
def status():
    return jsonify({
        'calibrated': calibration.is_calibrated() if calibration else False
    })


@app.route('/calibration/start', methods=['POST'])
def calibration_start():
    calibration.reset()
    return jsonify({'success': True})


@app.route('/calibration/reset', methods=['POST'])
def calibration_reset():
    calibration.reset()
    return jsonify({'success': True})


@app.route('/calibration/set', methods=['POST'])
def calibration_set():
    data = request.json
    corners = data.get('corners', [])
    if len(corners) != 4:
        return jsonify({'success': False, 'error': 'Need 4 corners'})

    calibration.corners = [tuple(c) for c in corners]
    calibration._compute_transform()

    if calibration.is_calibrated():
        calibration.save(project_root)
        return jsonify({'success': True})
    return jsonify({'success': False, 'error': 'Transform failed'})


@app.route('/capture', methods=['POST'])
def capture():
    global latest_frame

    with frame_lock:
        if latest_frame is None:
            return jsonify({'success': False, 'error': 'No frame available'})
        frame = latest_frame.copy()

    # Apply calibration
    if calibration and calibration.is_calibrated():
        img = calibration.apply(frame)
    else:
        img = frame

    # Process
    processed = processor.process(img)
    metrics = analyzer.analyze(processed)

    # Create visualization
    vis = processor.create_visualization(img, processed, metrics.endpoints, metrics.junctions)

    # Save
    captures_dir = project_root / "captures"
    captures_dir.mkdir(exist_ok=True)

    # Find session number
    existing = list(captures_dir.glob("session_*"))
    session_num = 1
    if existing:
        nums = [int(d.name.split("_")[1]) for d in existing if d.name.split("_")[1].isdigit()]
        if nums:
            session_num = max(nums) + 1

    session_dir = captures_dir / f"session_{session_num:03d}"
    session_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = f"scribble_{timestamp}"

    raw_path = session_dir / f"{base_name}.png"
    vis_path = session_dir / f"{base_name}_processed.png"
    json_path = session_dir / f"{base_name}_analysis.json"

    cv.imwrite(str(raw_path), img)
    cv.imwrite(str(vis_path), vis)
    with open(json_path, "w") as f:
        f.write(metrics.to_json())

    return jsonify({
        'success': True,
        'files': [raw_path.name, vis_path.name, json_path.name],
        'metrics': {
            'num_strokes': metrics.num_strokes,
            'total_length': round(metrics.total_length, 1)
        }
    })


def main():
    global camera, calibration, processor, analyzer, project_root

    script_dir = Path(__file__).parent
    project_root = script_dir.parent

    print("\n" + "=" * 50)
    print("SCRIBBLE CAPTURE - Web Interface")
    print("=" * 50)

    # Find cameras
    available = list_available_cameras()
    print(f"\nAvailable cameras: {available}")
    device_id = available[0] if available else 0

    # Initialize
    camera = Camera(device_id=device_id, width=1280, height=720)
    calibration = PaperCalibration(output_size=(800, 600))
    processor = ScribbleProcessor()
    analyzer = ScribbleAnalyzer()

    # Load calibration
    if calibration.load(project_root):
        print("[Calibration] Loaded from file")

    # Start camera
    if not camera.start():
        print("[Error] Could not start camera")
        return 1

    print("\nOpen http://localhost:5000 in your browser")
    print("Press Ctrl+C to stop\n")

    try:
        app.run(host='0.0.0.0', port=5000, threaded=True)
    finally:
        camera.stop()

    return 0


if __name__ == "__main__":
    sys.exit(main())
