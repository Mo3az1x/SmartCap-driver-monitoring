"""Send the latest driver_state to the SmartCap dashboard.
Runs in its own thread, so a slow or missing dashboard can never stall the camera loop.
Put this file next to live_img.py.
"""
import json
import threading
import time
import urllib.request


class DashboardPoster:
    def __init__(self, url, rate_hz=4.0, device_id="smartcap_01"):
        self.url = url.rstrip("/") + "/ingest"
        self.dt, self.device_id = 1.0 / rate_hz, device_id
        self._msg, self._seq, self._warned = None, 0, 0.0
        self._lock = threading.Lock()
        threading.Thread(target=self._run, daemon=True).start()

    def send(self, msg):
        """Call it every frame; only the newest message is kept."""
        with self._lock:
            self._msg = msg

    def _run(self):
        while True:
            time.sleep(self.dt)
            with self._lock:
                m, self._msg = self._msg, None
            if m is None:            # nothing new (camera stalled/closed) -> dashboard goes stale -> UNKNOWN
                continue
            self._seq += 1
            payload = dict(m, type="driver_state", device_id=self.device_id,
                           sequence_id=self._seq, camera_status="OK")
            try:
                req = urllib.request.Request(self.url, json.dumps(payload).encode(),
                                             {"Content-Type": "application/json"})
                urllib.request.urlopen(req, timeout=1).read()
            except OSError as e:
                if time.time() - self._warned > 10:
                    self._warned = time.time()
                    print(f"Dashboard not reachable at {self.url}: {e}")
