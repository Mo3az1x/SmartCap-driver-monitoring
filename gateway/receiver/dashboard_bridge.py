"""Dashboard publisher used by gateway_receiver.py (run the gateway with --dashboard URL).
Not a program of its own any more: the gateway already owns the IMU (HTTP) and the camera + vision.
Put this file next to gateway_receiver.py.

State = RULE BASELINE v0 (placeholder until the fusion model exists; thresholds are NOT tuned):
  UNKNOWN    a sensor is down / no face / not ready, and no danger cue is visible
  ATTENTIVE  both sensors healthy and no cue
  DISTRACTED head turned away for a while
  DROWSY     high-ish PERCLOS, prolonged yawn, or nodding
  CRITICAL   prolonged eye closure, head tilted down for long, or very high PERCLOS
Missing data never becomes ATTENTIVE. A danger cue from a healthy sensor still counts.
The firmware gives one tilt angle (tilt_angle_deg) and no head-down timer, so the head-down
time is measured here: how long the tilt stays >= tilt_down_deg.
"""
import json
import time
import urllib.request
from types import SimpleNamespace


def now_ms():
    return int(time.time() * 1000)


def default_args(**overrides):
    a = SimpleNamespace(dashboard="http://localhost:8000", rate=4.0, imu_timeout_ms=500, vision_stale_ms=3000,
                        perclos_warn=0.15, perclos_crit=0.30, head_down_ms=2000, nod_warn=0.6,
                        yaw_limit=0.35, yaw_hold_s=1.5, tilt_down_deg=30.0)
    a.__dict__.update(overrides)
    return a


class Rules:
    def __init__(self, a):
        self.a, self.yaw_since, self.down_since = a, None, None

    def head_down(self, il):
        t = il.get("tilt_angle_deg")
        if isinstance(t, (int, float)) and il.get("orientation_ready") and t >= self.a.tilt_down_deg:
            self.down_since = self.down_since or time.time()
            return int((time.time() - self.down_since) * 1000)
        self.down_since = None
        return 0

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


def cnn_decide(cs, imu_ok, head_down_ms, a):
    """State from the image CNN (live_img.py states) + the IMU head-down cue. Rule baseline v0, untuned."""
    fresh = bool(cs) and now_ms() - cs.get("timestamp_ms", 0) <= a.vision_stale_ms
    down = imu_ok and head_down_ms >= a.head_down_ms
    if not fresh:
        return ("HIGH_RISK", ["head down"], 1.0) if down else ("UNKNOWN", ["CNN unavailable"], None)
    state, reasons, risk = cs.get("state", "UNKNOWN"), list(cs.get("evidence") or []), cs.get("risk_score")
    if down:
        return "HIGH_RISK", reasons + ["head down"], 1.0
    if state == "ATTENTIVE" and not imu_ok:
        return "UNKNOWN", ["IMU unavailable"], risk
    return state, reasons, risk


def build_payload(vs, il, imu_rx_ms, seq, rules, a, cam_status=None, cs=None):
    now = now_ms()
    started = bool(vs)
    fresh = started and now - vs.get("timestamp_ms", 0) <= a.vision_stale_ms
    vstatus = vs.get("vision_status", "WAITING_CAMERA") if fresh else (
        "CAMERA_DISCONNECTED" if started else "WAITING_CAMERA")
    vision_ok = fresh and vstatus in ("OK", "DEGRADED") and vs.get("face_detected", False)
    il = dict(il or {})
    imu_fresh = imu_rx_ms is not None and now - imu_rx_ms <= a.imu_timeout_ms
    status = str(il.get("imu_status")).upper()
    ready = (str(il.get("calibration_status")).upper() == "CALIBRATED" or il.get("orientation_ready") is True
             or status == "SIMULATED")
    imu_ok = imu_fresh and status in ("OK", "DEGRADED", "SIMULATED") and ready
    if imu_ok and "head_down_duration_ms" not in il:
        il["head_down_duration_ms"] = rules.head_down(il)
    elif not imu_ok:
        rules.down_since = None
    cnn_fresh = cs is not None and bool(cs) and now_ms() - cs.get("timestamp_ms", 0) <= a.vision_stale_ms
    if cs is not None:
        state, reasons, risk = cnn_decide(cs, imu_ok, il.get("head_down_duration_ms", 0), a)
        quals = [1.0 if cnn_fresh else 0.0, il.get("imu_quality", 0) if imu_ok else 0.0]
    else:
        state, reasons, risk = rules.evaluate(vs if fresh else {}, il if imu_fresh else {}, imu_ok, vision_ok)
        quals = [vs.get("vision_quality", 0) if vision_ok else 0.0, il.get("imu_quality", 0) if imu_ok else 0.0]
    g = lambda d, k, ok: d.get(k) if ok else None
    payload = {
        "type": "fused", "device_id": il.get("device_id", "smartcap_01"), "sequence_id": seq,
        "state": state, "state_source": "cnn_v0+imu" if cs is not None else "rule_baseline_v0", "state_reasons": ", ".join(reasons),
        "sensor_quality": round(min(quals), 2),   # worst sensor quality, NOT a model probability
        "risk_score": risk,
        "ear": g(vs, "ear_smooth", vision_ok), "mar": g(vs, "mar_smooth", vision_ok),
        "perclos": g(vs, "perclos", vision_ok), "eye_state": g(vs, "eye_state", fresh),
        "closure_duration_s": g(vs, "closure_duration_s", vision_ok),
        "blink_rate_per_min": g(vs, "blink_rate_per_min", vision_ok),
        "yawn_count": g(vs, "yawn_count", fresh), "head_yaw_ratio": g(vs, "head_yaw_ratio", vision_ok),
        "vision_status": vstatus, "vision_quality": g(vs, "vision_quality", fresh),
        "processing_fps": g(vs, "processing_fps", fresh),
        "camera_status": cam_status or ("OK" if fresh and vstatus not in ("WAITING_CAMERA", "CAMERA_DISCONNECTED")
                                        else ("WAITING" if not started else "DISCONNECTED")),
        "imu_status": il.get("imu_status") if imu_fresh else ("WAITING" if imu_rx_ms is None else "DISCONNECTED"),
        "calibration_status": il.get("calibration_status"), "imu_quality": g(il, "imu_quality", imu_ok),
        "tilt_angle_deg": g(il, "tilt_angle_deg", imu_ok),
        "orientation_ready": il.get("orientation_ready") if imu_fresh else None,
        "head_down_duration_ms": g(il, "head_down_duration_ms", imu_ok),
        "nodding_score": g(il, "nodding_score", imu_ok),
        "haptic_level": il.get("haptic_level") if imu_fresh else None,   # only if the firmware sends it
    }
    if cnn_fresh:
        payload.update(probs=cs.get("probs"), risk_level=cs.get("risk_level"),
                       confidence=cs.get("confidence"), evidence=cs.get("evidence"))
        if cam_status is None:
            payload["camera_status"] = "OK"
    return payload


def post(url, payload):
    req = urllib.request.Request(url.rstrip("/") + "/ingest", json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=1).read()


def poster(a, shared, vision, rules, cnn=None):
    """Thread body: every 1/rate s read the gateway's shared state and send it to the dashboard."""
    seq, last_warn = 0, 0.0
    while not shared.quit.is_set():
        shared.quit.wait(1.0 / a.rate)
        seq += 1
        with shared.lock:
            il = dict(shared.imu["last"]) if shared.imu["last"] else None
            rx = shared.imu["last_rx_ms"]
            cam_rx = shared.cam["last_rx_ms"]
        cam = "WAITING" if cam_rx is None else ("OK" if now_ms() - cam_rx <= 2000 else "DISCONNECTED")
        vs = dict(vision.state or {}) if vision is not None else {}
        cs = None if cnn is None else dict(cnn.state or {})
        try:
            post(a.dashboard, build_payload(vs, il, rx, seq, rules, a, cam_status=cam, cs=cs))
        except OSError as e:
            if time.time() - last_warn > 10:
                last_warn = time.time()
                print(f"[DASHBOARD] not reachable at {a.dashboard}: {e}")
