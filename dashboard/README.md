# SmartCap Dashboard

Run (no installs): `python server.py --demo` then open http://localhost:8000
Real mode: `python server.py` and have the gateway POST JSON to `http://<laptop-ip>:8000/ingest`.

Gateway side (a few lines):
```python
import requests
requests.post("http://localhost:8000/ingest", json={
  "state": "DROWSY", "confidence": 0.91, "risk_score": 0.78,
  "ear": 0.17, "mar": 0.2, "perclos": 0.4,
  "pitch_deg": -22.1, "roll_deg": 1.4, "nodding_score": 0.6, "motion_energy": 0.1,
  "head_down_duration_ms": 900, "imu_status": "OK", "camera_status": "OK",
  "calibration_status": "CALIBRATED", "imu_quality": 1.0}, timeout=1)
```
All fields are optional. Missing ones show "-". A sensor failure should send `"state": "UNKNOWN"`.
No data for 3 s: the dashboard itself shows UNKNOWN.
Samples (1/s) and state-change events are saved in smartcap.db; "Export CSV" downloads the current session.

## Connecting the real cap (dashboard_bridge.py)
1. Copy `dashboard_bridge.py` next to `gateway_receiver.py` (it finds `vision_worker.py` in `../edge_ai/vision/src`, or pass `--vision-dir`).
2. Laptop on the `SmartCap-CAM` Wi-Fi, Arduino on USB. Download `face_landmarker.task` BEFORE joining that Wi-Fi (no internet there).
3. Terminal 1: `python server.py`   Terminal 2: `python dashboard_bridge.py --port COM5 --camera-url http://192.168.4.1/stream --show`
4. No hardware test: `python dashboard_bridge.py --sim-imu --camera-url 0 --show` (webcam + fake IMU).
- One process only: close the browser stream tab, the Arduino serial monitor, gateway_receiver.py and vision_worker.py.
- The state comes from simple rules (placeholder v0, thresholds untuned, flags like `--perclos-warn`). Replace `Rules` with your fusion model later.
- `--console` keeps the manual vibration test (`v 1`, `q`).

## Model (live_img.py) -> dashboard
Copy `dashboard_post.py` next to `live_img.py`, then three small edits in `live_img.py`:
```python
from dashboard_post import DashboardPoster                      # with the other imports
p.add_argument("--dashboard", default=None, help="e.g. http://localhost:8000")   # in main(), with the other arguments
poster = DashboardPoster(args.dashboard) if args.dashboard else None             # after `log = ...`
# first line inside handle(msg, t):
    if poster: poster.send(msg)
```
Run: `python server.py` then `python src/live_img.py --model models/img_cnn.pt --camera 1 --dashboard http://localhost:8000`
The dashboard shows the model states (ATTENTIVE / DROWSINESS_SUSPECTED / HIGH_RISK / UNKNOWN), risk level, evidence and the class probabilities.
The ESP32 stream takes one client: with `--camera esp32` nothing else may read the stream.



