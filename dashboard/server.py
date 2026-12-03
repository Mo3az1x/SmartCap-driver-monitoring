#!/usr/bin/env python3
"""SmartCap dashboard server. No installs needed (Python 3.9+ standard library).

  python server.py --demo     fake driver data, to try the dashboard
  python server.py            real mode: the gateway POSTs JSON to /ingest

Open http://localhost:8000
"""
import argparse, csv, io, json, queue, random, sqlite3, threading, time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).parent
SESSION = int(time.time())
lock = threading.Lock()
db = sqlite3.connect(ROOT / "smartcap.db", check_same_thread=False)
db.executescript("""
CREATE TABLE IF NOT EXISTS samples(session INT, t_ms INT, state TEXT, risk REAL, confidence REAL,
  ear REAL, mar REAL, perclos REAL, pitch REAL, roll REAL, nodding REAL, motion REAL,
  imu_status TEXT, camera_status TEXT);
CREATE TABLE IF NOT EXISTS events(session INT, t_ms INT, from_state TEXT, to_state TEXT);""")
recent, clients = deque(maxlen=600), []
last_state, last_saved = None, 0


def ingest(m):
    """Accepts one message from the gateway. Missing fields are fine."""
    global last_state, last_saved
    now = int(time.time() * 1000)
    m["state"] = str(m.get("state") or "UNKNOWN").upper()
    m["received_timestamp_ms"] = now
    with lock:
        recent.append(m)
        if now - last_saved >= 1000:  # store 1 sample per second
            last_saved = now
            db.execute("INSERT INTO samples VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                SESSION, now, m["state"], m.get("risk_score"), m.get("confidence"),
                m.get("ear"), m.get("mar"), m.get("perclos"), m.get("pitch_deg"),
                m.get("roll_deg"), m.get("nodding_score"), m.get("motion_energy"),
                m.get("imu_status"), m.get("camera_status")))
        if m["state"] != last_state:
            db.execute("INSERT INTO events VALUES(?,?,?,?)", (SESSION, now, last_state, m["state"]))
            last_state = m["state"]
        db.commit()
    data = json.dumps(m)
    for q in list(clients):
        try:
            q.put_nowait(data)
        except queue.Full:
            pass


def demo():
    """Fake driver: cycles through states; drops the camera for a few seconds every minute."""
    state, n = "ATTENTIVE", 0
    while True:
        n += 1
        if n % 50 == 0:
            state = random.choices(["ATTENTIVE", "DISTRACTED", "DROWSY", "CRITICAL"], [5, 2, 2, 1])[0]
        lost = (n % 300) > 280
        bad = state in ("DROWSY", "CRITICAL")
        ear = random.uniform(0.12, 0.2) if bad else random.uniform(0.26, 0.33)
        ingest({
            "type": "fused", "device_id": "smartcap_01", "sequence_id": n,
            "state": "UNKNOWN" if lost else state,
            "confidence": round(random.uniform(0.8, 0.99), 2),
            "risk_score": round({"ATTENTIVE": .1, "DISTRACTED": .45, "DROWSY": .75, "CRITICAL": .95}[state] + random.uniform(-.05, .05), 2),
            "ear": round(ear, 3), "mar": round(random.uniform(0.05, 0.6 if state == "DISTRACTED" else 0.3), 3),
            "perclos": round(random.uniform(0.3, 0.6) if bad else random.uniform(0, 0.1), 2),
            "pitch_deg": round(random.uniform(-35, -15) if bad else random.uniform(-6, 6), 1),
            "roll_deg": round(random.uniform(-5, 5), 1),
            "nodding_score": round(random.uniform(0.5, 0.9) if bad else random.uniform(0, 0.3), 2),
            "motion_energy": round(random.uniform(0, 0.5), 2),
            "imu_status": "OK", "camera_status": "LOST" if lost else "OK", "imu_quality": 1.0})
        time.sleep(0.2)


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, body, ctype="application/json", code=200, extra=None):
        b = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        p = urlparse(self.path).path
        if p == "/":
            self.reply((ROOT / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif p == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            q = queue.Queue(maxsize=200)
            clients.append(q)
            try:
                if recent:
                    self.wfile.write(f"data: {json.dumps(recent[-1])}\n\n".encode())
                while True:
                    try:
                        self.wfile.write(f"data: {q.get(timeout=10)}\n\n".encode())
                    except queue.Empty:
                        self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
            except OSError:
                pass
            finally:
                clients.remove(q)
        elif p == "/api/events":
            with lock:
                rows = db.execute("SELECT t_ms,from_state,to_state FROM events WHERE session=? "
                                  "ORDER BY t_ms DESC LIMIT 50", (SESSION,)).fetchall()
            self.reply(json.dumps(rows))
        elif p == "/export.csv":
            with lock:
                cur = db.execute("SELECT * FROM samples WHERE session=? ORDER BY t_ms", (SESSION,))
                head, rows = [c[0] for c in cur.description], cur.fetchall()
            out = io.StringIO()
            w = csv.writer(out)
            w.writerow(head)
            w.writerows(rows)
            self.reply(out.getvalue(), "text/csv",
                       extra={"Content-Disposition": f"attachment; filename=smartcap_{SESSION}.csv"})
        else:
            self.reply("not found", "text/plain", 404)

    def do_POST(self):
        if urlparse(self.path).path != "/ingest":
            return self.reply("not found", "text/plain", 404)
        try:
            data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            for m in (data if isinstance(data, list) else [data]):
                ingest(m)
            self.reply("", "text/plain", 204)
        except (ValueError, AttributeError):
            self.reply("bad json", "text/plain", 400)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    if a.demo:
        threading.Thread(target=demo, daemon=True).start()
    print(f"Dashboard: http://localhost:{a.port}   (ingest: POST /ingest)")
    ThreadingHTTPServer(("0.0.0.0", a.port), H).serve_forever()
