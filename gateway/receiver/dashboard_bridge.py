#!/usr/bin/env python3
"""SmartCap dashboard bridge: IMU (gateway_receiver) + vision (vision_worker) -> dashboard.

ONE process owns both sensors, because the ESP32 stream accepts a single client and the
Arduino serial port can be opened by one program only. So do NOT run gateway_receiver.py or
vision_worker.py at the same time (close the browser tab with the stream and the serial monitor too).

Copy this file next to gateway_receiver.py. Then:
  python server.py                                   # terminal 1 (dashboard)
  python dashboard_bridge.py --port COM5 --camera-url http://192.168.4.1/stream --show
  python dashboard_bridge.py --sim-imu --camera-url 0 --show     # test: webcam + fake IMU

Options it does not know (--camera-url, --show, --flip, --no-calibration, ...) go to vision_worker.

State = RULE BASELINE v0 (placeholder until your fusion model exists). Thresholds are NOT tuned:
  UNKNOWN    a sensor is down / no face / calibrating, and no danger cue is visible
  ATTENTIVE  both sensors healthy and no cue
  DISTRACTED head turned away for a while
  DROWSY     high-ish PERCLOS, prolonged yawn, or nodding
  CRITICAL   prolonged eye closure, head down for long, or very high PERCLOS
Missing data never becomes ATTENTIVE. A danger cue from a healthy sensor still counts.
"""
import _thread, argparse, json, sys, threading, time, urllib.request
from datetime import datetime
from pathlib import Path


def now_ms():
    return int(time.time() * 1000)


class Rules:
    def __init__(self, a):
        self.a, self.yaw_since = a, None

    def evaluate(self, v, i, imu_ok, vision_ok):
        a, now = self.a, time.time()
        closure = v.get("closure_duration_s", 0) if vision_ok else 0
        perclos = v.get("perclos", 0) if vision_ok else 0
        yaw = v.get("head_yaw_ratio", 0) if vision_ok else 0
        head_down = i.get("head_down_duration_ms", 0) if imu_ok else 0
        nod = i.get("nodding_score", 0) if imu_ok else 0
        if abs(yaw) > a.yaw_limit:
            self.yaw_since = self.yaw_since or now
        else:
            self.yaw_since = None
        crit, warn = [], []
        if vision_ok and v.get("prolonged_eye_closure"): crit.append("prolonged eye closure")
        if head_down >= a.head_down_ms: crit.append("head down")
        if perclos >= a.perclos_crit: crit.append("very high PERCLOS")
        if perclos >= a.perclos_warn: warn.append("high PERCLOS")
        if vision_ok and v.get("prolonged_yawn"): warn.append("yawn")
        if nod >= a.nod_warn: warn.append("nodding")
        turned = self.yaw_since is not None and now - self.yaw_since >= a.yaw_hold_s
        risk = max(closure / 1.5, perclos / a.perclos_crit, head_down / a.head_down_ms, nod)
        risk = round(max(0.0, min(1.0, risk)), 2)
        if crit: return "CRITICAL", crit, risk
        if warn: return "DROWSY", warn, risk
        if turned: return "DISTRACTED", ["head turned"], risk
        missing = (["IMU"] if not imu_ok else []) + (["vision"] if not vision_ok else [])
        if missing: return "UNKNOWN", [m + " unavailable" for m in missing], risk
        return "ATTENTIVE", [], risk


def build_payload(vs, il, imu_rx_ms, seq, rules, a):
    now = now_ms()
    started = bool(vs)
    fresh = started and now - vs.get("timestamp_ms", 0) <= a.vision_stale_ms
    vstatus = vs.get("vision_status", "WAITING_CAMERA") if fresh else (
        "CAMERA_DISCONNECTED" if started else "WAITING_CAMERA")
    vision_ok = fresh and vstatus in ("OK", "DEGRADED") and vs.get("face_detected", False)
    il = il or {}
    imu_fresh = imu_rx_ms is not None and now - imu_rx_ms <= a.imu_timeout_ms
    imu_ok = (imu_fresh and str(il.get("imu_status")).upper() in ("OK", "DEGRADED")
              and str(il.get("calibration_status")).upper() == "CALIBRATED")
    state, reasons, risk = rules.evaluate(vs if fresh else {}, il if imu_fresh else {}, imu_ok, vision_ok)
    quals = [vs.get("vision_quality", 0) if vision_ok else 0.0, il.get("imu_quality", 0) if imu_ok else 0.0]
    g = lambda d, k, ok: d.get(k) if ok else None
    return {
        "type": "fused", "device_id": il.get("device_id", "smartcap_01"), "sequence_id": seq,
        "state": state, "state_source": "rule_baseline_v0", "state_reasons": ", ".join(reasons),
        "sensor_quality": round(min(quals), 2),   # worst sensor quality, NOT a model probability
        "risk_score": risk,
        "ear": g(vs, "ear_smooth", vision_ok), "mar": g(vs, "mar_smooth", vision_ok),
        "perclos": g(vs, "perclos", vision_ok), "eye_state": g(vs, "eye_state", fresh),
        "closure_duration_s": g(vs, "closure_duration_s", vision_ok),
        "blink_rate_per_min": g(vs, "blink_rate_per_min", vision_ok),
        "yawn_count": g(vs, "yawn_count", fresh), "head_yaw_ratio": g(vs, "head_yaw_ratio", vision_ok),
        "vision_status": vstatus, "vision_quality": g(vs, "vision_quality", fresh),
        "processing_fps": g(vs, "processing_fps", fresh),
        "camera_status": "OK" if fresh and vstatus not in ("WAITING_CAMERA", "CAMERA_DISCONNECTED")
        else ("WAITING" if not started else "DISCONNECTED"),
        "imu_status": il.get("imu_status") if imu_fresh else ("WAITING" if imu_rx_ms is None else "DISCONNECTED"),
        "calibration_status": il.get("calibration_status"), "imu_quality": g(il, "imu_quality", imu_ok),
        "pitch_deg": g(il, "pitch_deg", imu_ok), "roll_deg": g(il, "roll_deg", imu_ok),
        "nodding_score": g(il, "nodding_score", imu_ok), "motion_energy": g(il, "motion_energy", imu_ok),
        "head_down_duration_ms": g(il, "head_down_duration_ms", imu_ok),
    }


def post(url, payload):
    req = urllib.request.Request(url + "/ingest", json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=1).read()


def poster(a, shared, vision, rules):
    seq, last_warn = 0, 0.0
    while not shared.quit.is_set():
        time.sleep(1.0 / a.rate)
        seq += 1
        with shared.lock:
            il = dict(shared.imu["last"]) if shared.imu["last"] else None
            rx = shared.imu["last_rx_ms"]
        try:
            post(a.dashboard, build_payload(dict(vision.state or {}), il, rx, seq, rules, a))
        except OSError as e:
            if time.time() - last_warn > 10:
                last_warn = time.time()
                print(f"Dashboard not reachable at {a.dashboard}: {e}")
    _thread.interrupt_main()   # console 'q' -> stop the vision loop cleanly


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dashboard", default="http://localhost:8000")
    p.add_argument("--port", default=None, help="IMU serial port, e.g. COM5 (auto-detect if omitted)")
    p.add_argument("--baud", type=int, default=230400)
    p.add_argument("--sim-imu", action="store_true")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--console", action="store_true", help="manual vibration console (v <0-3>, q)")
    p.add_argument("--rate", type=float, default=4.0, help="updates per second to the dashboard")
    p.add_argument("--gateway-dir", default=None, help="folder with gateway_receiver.py")
    p.add_argument("--vision-dir", default=None, help="folder with vision_worker.py")
    p.add_argument("--imu-timeout-ms", type=int, default=500)
    p.add_argument("--vision-stale-ms", type=int, default=3000)
    p.add_argument("--perclos-warn", type=float, default=0.15)
    p.add_argument("--perclos-crit", type=float, default=0.30)
    p.add_argument("--head-down-ms", type=int, default=2000)
    p.add_argument("--nod-warn", type=float, default=0.6)
    p.add_argument("--yaw-limit", type=float, default=0.35)
    p.add_argument("--yaw-hold-s", type=float, default=1.5)
    a, rest = p.parse_known_args()

    here = Path(__file__).resolve().parent
    for d in (a.gateway_dir or here, a.vision_dir or here.parent / "edge_ai" / "vision" / "src", here):
        sys.path.insert(0, str(d))
    import gateway_receiver as gw
    import vision_worker as vw
    if not a.sim_imu:
        try:
            import serial  # noqa: F401
        except ImportError:
            sys.exit("pyserial is missing: pip install pyserial")

    vargs = vw.build_parser().parse_args(rest)
    out = Path(vargs.outdir); out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    shared = gw.Shared()
    imu_log = gw.CsvLog(out / f"gateway_imu_{stamp}.csv")
    imu = gw.ImuWorker(shared, a, imu_log)
    imu.start()
    if a.console:
        imu.cmd_log = gw.CsvLog(out / f"gateway_commands_{stamp}.csv")
        threading.Thread(target=gw.command_console, args=(imu, shared), daemon=True).start()
    vision = vw.VisionWorker(vargs)
    threading.Thread(target=poster, args=(a, shared, vision, Rules(a)), daemon=True).start()
    print(f"Bridge running -> {a.dashboard}  (open it in a browser)")
    try:
        vision.run()
    finally:
        shared.quit.set()
        imu_log.close()


if __name__ == "__main__":
    main()
