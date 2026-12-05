# SmartCap Dashboard

Local web dashboard: live driver state, risk, sensor health, timeline, event log, CSV export.
Standard library only (Python 3.9+), no installs.

## Files
| File | Goes to |
|---|---|
| `server.py`, `index.html`, `README.md` | `dashboard/` |
| `dashboard_bridge.py`, `cnn_hook.py` | next to `gateway_receiver.py` (`gateway/receiver/`) |
| `dashboard_post.py` | next to `live_img.py` (`smartcap_ai/src/`) |
| `gateway_receiver.py` (patched) | replaces the one in `gateway/receiver/` (lines marked `# DASHBOARD`) |

## Run
```
python dashboard/server.py --demo        # fake data, to try the page
python dashboard/server.py               # real data; open http://localhost:8000
```

## Real data, option 1: the gateway (IMU + camera + vision)
```
python gateway_receiver.py --vision --show --dashboard http://localhost:8000
```
The gateway owns the IMU (HTTP /imu) and the ESP32 stream, so nothing else may read the stream
(close the browser tab; do not run live_img.py or vision_worker.py at the same time).
`--tilt-down-deg` (default 30, a placeholder) = tilt counted as head down; use the cap's own threshold.
The state comes from simple rules (placeholder v0, untuned) until the fusion model exists.

## Real data, option 1b: the CNN model inside the gateway (CNN + IMU)
```
python gateway_receiver.py --cnn --show --dashboard http://localhost:8000
```
Runs the image CNN (`smartcap_ai/src/live_img.py` code) on the gateway's own flipped frames, plus the IMU. Optional model path: `--cnn D:\path\img_cnn.pt` (default `smartcap_ai/models/img_cnn.pt`). Use `--cnn` alone: adding `--vision` runs a second face detector on every frame.
State = CNN state + IMU head-down cue (rule v0): head down for >= 2 s means HIGH_RISK; CNN ATTENTIVE with the IMU down means UNKNOWN.

## Real data, option 2: the CNN model on its own
```
python src/live_img.py --model models/img_cnn.pt --camera 0 --dashboard http://localhost:8000
```
Vision only (no IMU). Note: the gateway flips the ESP32 image vertically before vision; live_img.py does not.

## Notes
- No data for 3 s: the dashboard itself shows UNKNOWN. A sensor that is down never becomes ATTENTIVE.
- Samples (1/s) and state changes are stored in `smartcap.db` (not tracked by git); "Export CSV" downloads the session.
- Only numbers and states are sent; camera images never leave the gateway.
- Posting from another program: `POST /ingest` with JSON (`state`, `risk_score`, ...). All fields are optional.
