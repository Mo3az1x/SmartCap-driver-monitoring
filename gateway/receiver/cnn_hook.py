"""Run the image CNN (smartcap_ai/src/live_img.py) on the gateway's own camera frames.
Put this file next to gateway_receiver.py. It reuses the CNN code exactly as live_img.py uses it:
face detector -> crop -> Predictor -> StateMachine (smoothing + rules). Nothing is retrained or changed.
"""
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]          # .../SmartCap-driver-monitoring
DEFAULT_SRC = REPO / "smartcap_ai" / "src"
DEFAULT_MODEL = REPO / "smartcap_ai" / "models" / "img_cnn.pt"


class CnnAnalyzer:
    def __init__(self, model_path=None, src_dir=None, landmarker=None, margin=1.0,
                 ema=0.5, min_conf=0.55, microsleep_s=2.0):
        src = Path(src_dir or DEFAULT_SRC)
        sys.path.insert(0, str(src))
        import live_img as li                        # Predictor, StateMachine, draw
        from capture_images import make_detector
        from landmarks import DEFAULT_MODEL as LANDMARKER
        self.li = li
        self.pred = li.Predictor(str(model_path or DEFAULT_MODEL))
        self.sm = li.StateMachine(self.pred.classes, ema, min_conf, microsleep_s)
        self.detect = make_detector(str(landmarker or LANDMARKER), margin=margin)
        self.state, self.box = {}, None
        self.fps, self._t = 0.0, None

    def process(self, frame):
        now = time.time()
        if self._t is not None:
            self.fps = 0.9 * self.fps + 0.1 / max(now - self._t, 1e-3)
        self._t = now
        box = self.detect(frame)
        probs = None
        if box is not None:
            x, y, w, h = box
            probs = self.pred(frame[y:y + h, x:x + w])
        msg = dict(self.sm.update(probs, now))
        msg["timestamp_ms"] = int(now * 1000)
        self.box, self.state = box, msg

    def draw(self, frame):
        if self.state:
            self.li.draw(frame, self.state, self.box, self.fps)
        return frame
