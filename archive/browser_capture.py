#!/usr/bin/env python3
"""Browser-based capture using WebRTC.

The browser handles camera access (with proper permission dialogs).
Frames are sent to the server for processing.

Usage:
    python src/browser_capture.py

Then open http://localhost:5000 in your browser.
"""

import sys
import json
import base64
from datetime import datetime
from pathlib import Path
import cv2 as cv
import numpy as np
from flask import Flask, render_template_string, request, jsonify

from calibration import PaperCalibration
from processing import ScribbleProcessor
from analysis import ScribbleAnalyzer

app = Flask(__name__)

# Global state
calibration: PaperCalibration | None = None
processor: ScribbleProcessor | None = None
analyzer: ScribbleAnalyzer | None = None
project_root: Path | None = None

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Scribble Capture</title>
    <style>
        * { box-sizing: border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: #1a1a2e;
            color: #eee;
            margin: 0;
            padding: 20px;
        }
        h1 { color: #00d4ff; margin-bottom: 5px; }
        .subtitle { color: #888; margin-bottom: 20px; }
        .container { display: flex; gap: 20px; flex-wrap: wrap; }
        .video-section { flex: 1; min-width: 400px; }
        .video-wrapper {
            position: relative;
            background: #000;
            border-radius: 8px;
            overflow: hidden;
            min-width: 640px;
            min-height: 480px;
        }
        video, canvas {
            display: block;
            width: 100%;
            height: auto;
            cursor: crosshair;
        }
        video {
            min-height: 300px;
            background: #222;
        }
        #overlay {
            position: absolute;
            top: 0;
            left: 0;
            pointer-events: none;
        }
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
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .btn-primary { background: #00d4ff; color: #000; font-weight: 600; }
        .btn-secondary { background: #ff6b6b; color: #fff; }
        .btn-tertiary { background: #444; color: #fff; }
        button:hover { transform: scale(1.03); filter: brightness(1.1); }
        button:disabled { opacity: 0.5; cursor: not-allowed; transform: none; filter: none; }
        .status {
            padding: 12px 16px;
            border-radius: 6px;
            margin: 10px 0;
            font-family: monospace;
        }
        .status-ok { background: #1a3a1a; border: 1px solid #2a5a2a; }
        .status-warn { background: #3a3a1a; border: 1px solid #5a5a2a; }
        .status-info { background: #1a1a3a; border: 1px solid #2a2a5a; }
        .sidebar { min-width: 320px; max-width: 400px; }
        #log {
            background: #0a0a15;
            border: 1px solid #333;
            border-radius: 6px;
            padding: 15px;
            height: 250px;
            overflow-y: auto;
            font-family: monospace;
            font-size: 13px;
        }
        .log-entry { margin: 4px 0; line-height: 1.4; }
        .log-success { color: #4ade80; }
        .log-error { color: #f87171; }
        .log-info { color: #60a5fa; }
        #calibration-hint {
            position: absolute;
            top: 10px;
            left: 10px;
            background: rgba(255,107,107,0.95);
            color: #fff;
            padding: 12px 18px;
            border-radius: 8px;
            font-weight: 600;
            display: none;
            z-index: 10;
        }
        .corner-marker {
            position: absolute;
            width: 16px;
            height: 16px;
            background: #00ff00;
            border: 2px solid #fff;
            border-radius: 50%;
            transform: translate(-50%, -50%);
            z-index: 5;
        }
        .result-preview {
            margin-top: 15px;
            display: none;
        }
        .result-preview img {
            max-width: 100%;
            border-radius: 6px;
            border: 1px solid #333;
        }
        .result-preview h4 { margin: 10px 0 5px 0; color: #888; }
        .metrics {
            background: #0a0a15;
            padding: 12px;
            border-radius: 6px;
            font-family: monospace;
            font-size: 13px;
        }
        kbd {
            background: #333;
            padding: 2px 6px;
            border-radius: 3px;
            font-size: 12px;
        }
    </style>
</head>
<body>
    <h1>Scribble Capture</h1>
    <p class="subtitle">Point camera at paper, calibrate corners, then capture</p>

    <div class="container">
        <div class="video-section">
            <div class="video-wrapper" id="video-wrapper">
                <video id="video" autoplay playsinline></video>
                <canvas id="overlay"></canvas>
                <div id="calibration-hint">Click corner <span id="corner-num">1</span>/4</div>
            </div>
            <div class="controls">
                <button class="btn-primary" onclick="capture()" id="captureBtn" disabled>
                    <span>📷</span> Capture <kbd>Space</kbd>
                </button>
                <button class="btn-secondary" onclick="startCalibration()" id="calibrateBtn">
                    <span>📐</span> Calibrate <kbd>C</kbd>
                </button>
                <button class="btn-tertiary" onclick="resetCalibration()">
                    <span>🔄</span> Reset <kbd>R</kbd>
                </button>
            </div>

            <div class="result-preview" id="result-preview">
                <h4>Last Capture</h4>
                <img id="result-img" src="">
                <div class="metrics" id="result-metrics"></div>
            </div>
        </div>

        <div class="sidebar">
            <div id="status" class="status status-info">Initializing camera...</div>
            <h3>Instructions</h3>
            <ol style="line-height: 1.8; padding-left: 20px;">
                <li>Allow camera access when prompted</li>
                <li>Position paper in view</li>
                <li>Press <kbd>C</kbd> and click 4 corners</li>
                <li>Press <kbd>Space</kbd> to capture</li>
            </ol>
            <h3>Log</h3>
            <div id="log"></div>
        </div>
    </div>

    <script>
        const video = document.getElementById('video');
        const overlay = document.getElementById('overlay');
        const ctx = overlay.getContext('2d');
        let calibrating = false;
        let calibrationCorners = [];
        let isCalibrated = false;

        function log(msg, type = '') {
            const logDiv = document.getElementById('log');
            const entry = document.createElement('div');
            entry.className = 'log-entry' + (type ? ' log-' + type : '');
            entry.textContent = `[${new Date().toLocaleTimeString()}] ${msg}`;
            logDiv.appendChild(entry);
            logDiv.scrollTop = logDiv.scrollHeight;
        }

        function updateStatus(calibrated) {
            isCalibrated = calibrated;
            const el = document.getElementById('status');
            const captureBtn = document.getElementById('captureBtn');
            if (calibrated) {
                el.textContent = '✅ Calibrated - Ready to capture';
                el.className = 'status status-ok';
                captureBtn.disabled = false;
            } else {
                el.textContent = '⚠️ Not calibrated - Press C to calibrate';
                el.className = 'status status-warn';
                captureBtn.disabled = true;
            }
        }

        async function initCamera() {
            try {
                log('Requesting camera access...', 'info');
                const stream = await navigator.mediaDevices.getUserMedia({
                    video: {
                        width: { ideal: 1280 },
                        height: { ideal: 720 },
                        facingMode: 'environment'  // Prefer back camera on mobile
                    }
                });

                // Check that we have video tracks
                const videoTracks = stream.getVideoTracks();
                if (videoTracks.length === 0) {
                    throw new Error('No video tracks in stream');
                }
                log('Got video track: ' + videoTracks[0].label, 'info');

                video.srcObject = stream;

                // Wait for video metadata to load before accessing dimensions
                await new Promise((resolve, reject) => {
                    const timeout = setTimeout(() => {
                        reject(new Error('Video metadata load timeout'));
                    }, 10000);

                    video.onloadedmetadata = () => {
                        clearTimeout(timeout);
                        resolve();
                    };
                    video.onerror = (e) => {
                        clearTimeout(timeout);
                        reject(new Error('Video error: ' + (e.message || 'unknown')));
                    };
                    // If already loaded, resolve immediately
                    if (video.readyState >= 1) {
                        clearTimeout(timeout);
                        resolve();
                    }
                });

                await video.play();

                // Set overlay size to match video
                overlay.width = video.videoWidth || 1280;
                overlay.height = video.videoHeight || 720;

                console.log('Video dimensions:', video.videoWidth, 'x', video.videoHeight);
                log('Camera ready (' + video.videoWidth + 'x' + video.videoHeight + ')', 'success');

                // Check calibration status
                const resp = await fetch('/status');
                const data = await resp.json();
                updateStatus(data.calibrated);
                if (data.calibrated && data.corners) {
                    calibrationCorners = data.corners;
                    drawCorners();
                }
            } catch (err) {
                console.error('Camera error:', err);
                log('Camera error: ' + err.message, 'error');
                document.getElementById('status').textContent = '❌ Camera error: ' + err.message;
                document.getElementById('status').className = 'status status-warn';
            }
        }

        function drawCorners() {
            ctx.clearRect(0, 0, overlay.width, overlay.height);
            if (calibrationCorners.length === 0) return;

            // Scale corners from capture resolution to display resolution
            const scaleX = overlay.width / 1280;
            const scaleY = overlay.height / 720;

            ctx.strokeStyle = '#00ff00';
            ctx.lineWidth = 2;
            ctx.fillStyle = '#00ff00';

            calibrationCorners.forEach((corner, i) => {
                const x = corner[0] * scaleX;
                const y = corner[1] * scaleY;

                ctx.beginPath();
                ctx.arc(x, y, 8, 0, Math.PI * 2);
                ctx.fill();

                ctx.fillStyle = '#fff';
                ctx.font = 'bold 14px sans-serif';
                ctx.fillText(String(i + 1), x + 12, y - 8);
                ctx.fillStyle = '#00ff00';
            });

            // Draw lines
            if (calibrationCorners.length >= 2) {
                ctx.beginPath();
                ctx.moveTo(calibrationCorners[0][0] * scaleX, calibrationCorners[0][1] * scaleY);
                for (let i = 1; i < calibrationCorners.length; i++) {
                    ctx.lineTo(calibrationCorners[i][0] * scaleX, calibrationCorners[i][1] * scaleY);
                }
                if (calibrationCorners.length === 4) {
                    ctx.lineTo(calibrationCorners[0][0] * scaleX, calibrationCorners[0][1] * scaleY);
                }
                ctx.stroke();
            }
        }

        function startCalibration() {
            calibrating = true;
            calibrationCorners = [];
            ctx.clearRect(0, 0, overlay.width, overlay.height);
            document.getElementById('calibration-hint').style.display = 'block';
            document.getElementById('corner-num').textContent = '1';
            log('Click 4 corners: Top-Left, Top-Right, Bottom-Right, Bottom-Left', 'info');
        }

        function resetCalibration() {
            calibrating = false;
            calibrationCorners = [];
            ctx.clearRect(0, 0, overlay.width, overlay.height);
            document.getElementById('calibration-hint').style.display = 'none';
            fetch('/calibration/reset', { method: 'POST' }).then(() => {
                log('Calibration reset');
                updateStatus(false);
            });
        }

        document.getElementById('video-wrapper').addEventListener('click', async (e) => {
            if (!calibrating) return;

            const rect = video.getBoundingClientRect();
            const scaleX = 1280 / rect.width;
            const scaleY = 720 / rect.height;
            const x = Math.round((e.clientX - rect.left) * scaleX);
            const y = Math.round((e.clientY - rect.top) * scaleY);

            calibrationCorners.push([x, y]);
            log(`Corner ${calibrationCorners.length}: (${x}, ${y})`);
            document.getElementById('corner-num').textContent = calibrationCorners.length + 1;
            drawCorners();

            if (calibrationCorners.length >= 4) {
                calibrating = false;
                document.getElementById('calibration-hint').style.display = 'none';

                const resp = await fetch('/calibration/set', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ corners: calibrationCorners })
                });
                const data = await resp.json();

                if (data.success) {
                    log('Calibration complete!', 'success');
                    updateStatus(true);
                } else {
                    log('Calibration failed: ' + data.error, 'error');
                    updateStatus(false);
                }
            }
        });

        async function capture() {
            if (!isCalibrated) {
                log('Please calibrate first', 'error');
                return;
            }

            log('Capturing...');

            // Create canvas and capture frame
            const canvas = document.createElement('canvas');
            canvas.width = 1280;
            canvas.height = 720;
            const tempCtx = canvas.getContext('2d');
            tempCtx.drawImage(video, 0, 0, 1280, 720);

            const imageData = canvas.toDataURL('image/jpeg', 0.95);

            try {
                const resp = await fetch('/capture', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ image: imageData })
                });
                const data = await resp.json();

                if (data.success) {
                    log('Saved: ' + data.files.join(', '), 'success');

                    // Show preview
                    document.getElementById('result-preview').style.display = 'block';
                    document.getElementById('result-img').src = data.preview;
                    document.getElementById('result-metrics').innerHTML =
                        `Strokes: ${data.metrics.num_strokes} | ` +
                        `Length: ${data.metrics.total_length}px | ` +
                        `Endpoints: ${data.metrics.num_endpoints} | ` +
                        `Junctions: ${data.metrics.num_junctions}`;
                } else {
                    log('Capture failed: ' + data.error, 'error');
                }
            } catch (err) {
                log('Capture error: ' + err.message, 'error');
            }
        }

        document.addEventListener('keydown', (e) => {
            if (e.target.tagName === 'INPUT') return;
            if (e.code === 'Space') { e.preventDefault(); capture(); }
            else if (e.code === 'KeyC') { startCalibration(); }
            else if (e.code === 'KeyR') { resetCalibration(); }
        });

        initCamera();
    </script>
</body>
</html>
"""


@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route('/status')
def status():
    corners = calibration.corners if calibration else []
    return jsonify({
        'calibrated': calibration.is_calibrated() if calibration else False,
        'corners': corners
    })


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
    return jsonify({'success': False, 'error': 'Transform computation failed'})


@app.route('/capture', methods=['POST'])
def capture():
    data = request.json
    image_data = data.get('image', '')

    if not image_data:
        return jsonify({'success': False, 'error': 'No image data'})

    # Decode base64 image
    try:
        header, encoded = image_data.split(',', 1)
        img_bytes = base64.b64decode(encoded)
        nparr = np.frombuffer(img_bytes, np.uint8)
        frame = cv.imdecode(nparr, cv.IMREAD_COLOR)
    except Exception as e:
        return jsonify({'success': False, 'error': f'Image decode failed: {e}'})

    # Apply calibration
    if calibration and calibration.is_calibrated():
        img = calibration.apply(frame)
    else:
        return jsonify({'success': False, 'error': 'Not calibrated'})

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

    # Create preview
    _, preview_buffer = cv.imencode('.jpg', vis, [cv.IMWRITE_JPEG_QUALITY, 80])
    preview_b64 = 'data:image/jpeg;base64,' + base64.b64encode(preview_buffer).decode('utf-8')

    return jsonify({
        'success': True,
        'files': [raw_path.name, vis_path.name, json_path.name],
        'preview': preview_b64,
        'metrics': {
            'num_strokes': metrics.num_strokes,
            'total_length': round(metrics.total_length, 1),
            'num_endpoints': len(metrics.endpoints),
            'num_junctions': len(metrics.junctions)
        }
    })


def main():
    global calibration, processor, analyzer, project_root

    script_dir = Path(__file__).parent
    project_root = script_dir.parent

    print("\n" + "=" * 50)
    print("SCRIBBLE CAPTURE - Browser-Based")
    print("=" * 50)

    # Initialize
    calibration = PaperCalibration(output_size=(800, 600))
    processor = ScribbleProcessor()
    analyzer = ScribbleAnalyzer()

    # Load calibration
    if calibration.load(project_root):
        print("[Calibration] Loaded from file")

    print("\n>>> Open http://localhost:5001 in your browser <<<")
    print(">>> Allow camera access when prompted <<<")
    print("\nPress Ctrl+C to stop\n")

    app.run(host='0.0.0.0', port=5001, threaded=True, debug=False)

    return 0


if __name__ == "__main__":
    sys.exit(main())
