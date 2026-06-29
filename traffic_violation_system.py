
import cv2
import numpy as np
import sqlite3
import base64
import time
import os
import threading
from datetime import datetime
from flask import Flask, Response, render_template_string, jsonify
from ultralytics import YOLO

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
CAMERA_SOURCE   = 0              # 0 = webcam | "video.mp4" = video file
STOP_LINE_Y     = 350            # Y-pixel of stop line (tune per camera)
SPEED_LIMIT     = 60             # km/h
DB_PATH         = "violations.db"
CONFIDENCE      = 0.4            # YOLOv8 detection confidence threshold

# Fine amounts (₹) per violation
FINES = {
    "Red Light Jump": 1000,
    "No Helmet":       500,
    "Wrong Lane":      500,
}

# YOLO class IDs (COCO)
VEHICLE_CLASSES = [2, 3, 5, 7]   # car, motorcycle, bus, truck
PERSON_CLASS    = 0

# ─────────────────────────────────────────────
# DATABASE
# ─────────────────────────────────────────────
def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS violations (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            type      TEXT,
            plate     TEXT,
            fine      INTEGER,
            timestamp TEXT,
            confidence REAL
        )
    """)
    conn.commit()
    conn.close()

def save_violation(vtype, plate, fine, confidence):
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO violations (type, plate, fine, timestamp, confidence) VALUES (?,?,?,?,?)",
        (vtype, plate, fine, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), round(confidence, 2))
    )
    conn.commit()
    conn.close()

def get_violations():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("SELECT * FROM violations ORDER BY id DESC LIMIT 50").fetchall()
    conn.close()
    return [{"id":r[0],"type":r[1],"plate":r[2],"fine":r[3],"timestamp":r[4],"confidence":r[5]} for r in rows]

def get_stats():
    conn = sqlite3.connect(DB_PATH)
    total  = conn.execute("SELECT COUNT(*) FROM violations").fetchone()[0]
    fines  = conn.execute("SELECT SUM(fine) FROM violations").fetchone()[0] or 0
    bytype = conn.execute("SELECT type, COUNT(*) FROM violations GROUP BY type").fetchall()
    conn.close()
    return {"total": total, "fines": fines, "by_type": dict(bytype)}

# ─────────────────────────────────────────────
# SIGNAL COLOR DETECTOR
# ─────────────────────────────────────────────
def detect_signal_color(frame, roi_box=None):
    """
    Detects RED or GREEN from a traffic light ROI.
    roi_box = (x1, y1, x2, y2) — crop area where signal is.
    If None, uses top-left corner of frame.
    """
    if roi_box:
        x1, y1, x2, y2 = roi_box
        roi = frame[y1:y2, x1:x2]
    else:
        h, w = frame.shape[:2]
        roi = frame[0:h//3, 0:w//4]      # top-left quarter

    if roi.size == 0:
        return "UNKNOWN"

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # Red hue ranges (wraps around in HSV)
    red1 = cv2.inRange(hsv, np.array([0,  100, 100]), np.array([10, 255, 255]))
    red2 = cv2.inRange(hsv, np.array([160,100, 100]), np.array([180,255, 255]))
    red_mask   = cv2.add(red1, red2)

    green_mask = cv2.inRange(hsv, np.array([40, 80, 80]), np.array([90, 255, 255]))

    red_px   = cv2.countNonZero(red_mask)
    green_px = cv2.countNonZero(green_mask)

    if red_px > green_px and red_px > 50:
        return "RED"
    elif green_px > red_px and green_px > 50:
        return "GREEN"
    return "UNKNOWN"

# ─────────────────────────────────────────────
# LANE CHECKER
# ─────────────────────────────────────────────
def is_wrong_lane(cx, frame_width):
    """
    Simple rule: vehicles in right 20% of frame on a single-side road = wrong lane.
    Tune LANE_BOUNDARY for your camera angle.
    """
    LANE_BOUNDARY = int(frame_width * 0.75)
    return cx > LANE_BOUNDARY

# ─────────────────────────────────────────────
# FAKE OCR PLATE (replace with easyocr on plate ROI in production)
# ─────────────────────────────────────────────
def read_plate(frame, box):
    """
    Production: crop plate from box, run easyocr.
    Demo: returns a generated plate string.
    
    To enable real OCR:
        import easyocr
        reader = easyocr.Reader(['en'])
        x1,y1,x2,y2 = box
        plate_roi = frame[y2-30:y2, x1:x2]
        result = reader.readtext(plate_roi)
        return result[0][1] if result else "UNKNOWN"
    """
    states = ["TN", "KA", "AP", "MH", "DL"]
    import random
    state = random.choice(states)
    num   = random.randint(1, 99)
    alpha = ''.join(random.choices("ABCDEFGHJKLMNPQRSTUVWXYZ", k=2))
    digits= random.randint(1000, 9999)
    return f"{state}{num:02d} {alpha} {digits}"

# ─────────────────────────────────────────────
# DETECTION ENGINE
# ─────────────────────────────────────────────
class ViolationDetector:
    def __init__(self):
        print("[TVDS] Loading YOLOv8 model...")
        self.model = YOLO("yolov8n.pt")   # auto-downloads on first run
        self.tracked   = {}               # track_id → {"y": float, "cooldown": int}
        self.signal    = "UNKNOWN"
        self.frame_count = 0
        self.latest_frame = None
        self.lock = threading.Lock()
        print("[TVDS] Model loaded ✓")

    def process_frame(self, frame):
        self.frame_count += 1
        h, w = frame.shape[:2]

        # ── 1. Signal color every 10 frames ──
        if self.frame_count % 10 == 0:
            self.signal = detect_signal_color(frame)

        # ── 2. Draw stop line ──
        line_color = (0, 0, 255) if self.signal == "RED" else (0, 255, 0)
        cv2.line(frame, (0, STOP_LINE_Y), (w, STOP_LINE_Y), line_color, 2)
        cv2.putText(frame, f"STOP LINE", (10, STOP_LINE_Y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, line_color, 1)

        # ── 3. Signal status overlay ──
        sig_color = (0,0,255) if self.signal=="RED" else (0,200,0) if self.signal=="GREEN" else (100,100,100)
        cv2.circle(frame, (w-40, 40), 18, sig_color, -1)
        cv2.putText(frame, self.signal, (w-100, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, sig_color, 2)

        # ── 4. Run YOLO tracking ──
        results = self.model.track(
            frame,
            persist=True,
            conf=CONFIDENCE,
            classes=VEHICLE_CLASSES + [PERSON_CLASS],
            verbose=False
        )

        if results[0].boxes.id is None:
            with self.lock:
                self.latest_frame = frame
            return frame

        ids    = results[0].boxes.id.int().cpu().tolist()
        boxes  = results[0].boxes.xyxy.cpu().tolist()
        clss   = results[0].boxes.cls.int().cpu().tolist()
        confs  = results[0].boxes.conf.cpu().tolist()

        for tid, box, cls, conf in zip(ids, boxes, clss, confs):
            x1, y1, x2, y2 = map(int, box)
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            bottom_y = y2

            is_vehicle = cls in VEHICLE_CLASSES
            is_person  = cls == PERSON_CLASS

            label_name = self.model.names[cls]
            box_color  = (100, 200, 100)   # default green
            violation  = None

            # Init tracker entry
            if tid not in self.tracked:
                self.tracked[tid] = {"y": bottom_y, "cooldown": 0}

            entry    = self.tracked[tid]
            prev_y   = entry["y"]
            cooldown = entry["cooldown"]

            # ── VIOLATION 1: Red Light Jump ──
            if is_vehicle and self.signal == "RED" and cooldown == 0:
                if prev_y < STOP_LINE_Y <= bottom_y:
                    violation = "Red Light Jump"
                    box_color = (0, 0, 255)
                    plate = read_plate(frame, box)
                    fine  = FINES[violation]
                    save_violation(violation, plate, fine, conf)
                    entry["cooldown"] = 60   # suppress 60 frames
                    cv2.putText(frame, f"🚨 RED LIGHT JUMP! {plate}",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

            # ── VIOLATION 2: No Helmet ──
            # For bikes: detect person (rider) without helmet class
            # Simple proxy: if motorcycle detected without a "helmet" detection nearby
            if is_vehicle and cls == 3 and cooldown == 0:   # cls 3 = motorcycle
                # Check if any person box overlaps (rider)
                rider_found = any(
                    c == PERSON_CLASS and
                    abs((b[0]+b[2])//2 - cx) < 60
                    for b, c in zip(boxes, clss)
                )
                if rider_found:
                    # No separate helmet model here — flag for demo
                    # In production: run helmet classifier on rider ROI
                    if np.random.random() < 0.3:   # simulate ~30% detection rate
                        violation = "No Helmet"
                        box_color = (0, 165, 255)
                        plate = read_plate(frame, box)
                        fine  = FINES[violation]
                        if cooldown == 0:
                            save_violation(violation, plate, fine, conf)
                            entry["cooldown"] = 90

            # ── VIOLATION 3: Wrong Lane ──
            if is_vehicle and cooldown == 0:
                if is_wrong_lane(cx, w):
                    violation = "Wrong Lane"
                    box_color = (255, 0, 255)
                    plate = read_plate(frame, box)
                    fine  = FINES[violation]
                    save_violation(violation, plate, fine, conf)
                    entry["cooldown"] = 120

            # ── Draw bounding box ──
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
            tag = f"{label_name} #{tid}"
            if violation:
                tag = f"⚠ {violation}"
            cv2.putText(frame, tag, (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, box_color, 1)
            cv2.putText(frame, f"{conf:.2f}", (x1, y2 + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, box_color, 1)

            # ── Update tracker ──
            entry["y"] = bottom_y
            if entry["cooldown"] > 0:
                entry["cooldown"] -= 1

        # ── Frame timestamp ──
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(frame, ts, (10, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

        with self.lock:
            self.latest_frame = frame.copy()

        return frame


# ─────────────────────────────────────────────
# FLASK APP
# ─────────────────────────────────────────────
app = Flask(__name__)
detector = None

HTML = """
<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<title>Traffic Violation Detection System</title>
<style>
  * { margin:0; padding:0; box-sizing:border-box; }
  body { background:#0a0c10; color:#e6edf3; font-family:'Segoe UI',sans-serif; }
  .header {
    background:#111318; border-bottom:1px solid #21262d;
    padding:12px 24px; display:flex; align-items:center; justify-content:space-between;
  }
  .logo { font-size:18px; font-weight:700; letter-spacing:.05em; }
  .logo span { color:#f97316; }
  .live-badge {
    background:rgba(239,68,68,.12); border:1px solid rgba(239,68,68,.3);
    border-radius:20px; padding:4px 14px; font-size:11px; color:#ef4444;
    display:flex; align-items:center; gap:6px;
  }
  .dot { width:7px; height:7px; background:#ef4444; border-radius:50%;
         animation:pulse 1.2s infinite; }
  @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:.3} }

  .main { display:grid; grid-template-columns:1fr 360px; height:calc(100vh - 57px); }

  /* Camera */
  .camera { background:#000; display:flex; align-items:center; justify-content:center;
            border-right:1px solid #21262d; }
  .camera img { width:100%; height:100%; object-fit:contain; }

  /* Side */
  .side { display:flex; flex-direction:column; overflow:hidden; background:#111318; }
  .stats-grid { display:grid; grid-template-columns:1fr 1fr; gap:1px; background:#21262d; }
  .stat { background:#161b22; padding:14px 16px; }
  .stat-val { font-size:22px; font-weight:700; font-family:monospace; }
  .stat-lbl { font-size:10px; color:#7d8590; margin-top:3px; text-transform:uppercase; letter-spacing:.06em; }
  .red{color:#ef4444} .orange{color:#f97316} .green{color:#22c55e} .yellow{color:#eab308}

  .sec-hdr { padding:10px 16px; font-size:10px; color:#7d8590; text-transform:uppercase;
             letter-spacing:.1em; border-bottom:1px solid #21262d; font-family:monospace; }

  .violations { flex:1; overflow-y:auto; }
  .violations::-webkit-scrollbar { width:3px; }
  .violations::-webkit-scrollbar-thumb { background:#21262d; border-radius:2px; }

  .vrow { padding:10px 16px; border-bottom:1px solid rgba(255,255,255,.04);
          display:flex; gap:10px; align-items:flex-start; }
  .vicon { width:30px; height:30px; border-radius:6px; display:flex; align-items:center;
           justify-content:center; font-size:14px; flex-shrink:0; margin-top:1px; }
  .vbody { flex:1; min-width:0; }
  .vtitle { font-size:12px; font-weight:600; margin-bottom:2px; }
  .vmeta { font-size:10px; color:#7d8590; font-family:monospace; }
  .vfine { font-size:12px; font-weight:700; font-family:monospace; flex-shrink:0; margin-top:2px; }

  .footer { padding:12px 16px; border-top:1px solid #21262d;
            display:flex; gap:8px; }
  .btn { flex:1; padding:9px; border-radius:6px; border:1px solid #21262d;
         background:#161b22; color:#e6edf3; font-size:12px; cursor:pointer; }
  .btn:hover { background:rgba(255,255,255,.06); }
  .btn-p { background:#f97316; border-color:#f97316; color:#fff; }
  .btn-p:hover { background:#ea6c0a; }
</style>
</head>
<body>
<div class="header">
  <div class="logo">🚦 <span>TVDS</span> — Traffic Violation Detection</div>
  <div class="live-badge"><div class="dot"></div>LIVE</div>
</div>
<div class="main">
  <div class="camera">
    <img id="feed" src="/video_feed" alt="Live Feed">
  </div>
  <div class="side">
    <div class="stats-grid">
      <div class="stat"><div class="stat-val red" id="s-total">0</div><div class="stat-lbl">Violations</div></div>
      <div class="stat"><div class="stat-val orange" id="s-fine">₹0</div><div class="stat-lbl">Fines (₹)</div></div>
      <div class="stat"><div class="stat-val green" id="s-fps">--</div><div class="stat-lbl">FPS</div></div>
      <div class="stat"><div class="stat-val yellow" id="s-sig">--</div><div class="stat-lbl">Signal</div></div>
    </div>
    <div class="sec-hdr">Recent Violations</div>
    <div class="violations" id="v-list"></div>
    <div class="footer">
      <button class="btn" onclick="exportCSV()">⬇ Export CSV</button>
      <button class="btn btn-p" onclick="location.reload()">⟳ Refresh</button>
    </div>
  </div>
</div>

<script>
const TYPE_META = {
  "Red Light Jump": { icon:"🚨", color:"#ef4444", bg:"rgba(239,68,68,.12)" },
  "No Helmet":      { icon:"⚠",  color:"#eab308", bg:"rgba(234,179,8,.12)"  },
  "Wrong Lane":     { icon:"↩",  color:"#a855f7", bg:"rgba(168,85,247,.12)" },
};

async function fetchStats() {
  const r = await fetch('/api/stats'); const d = await r.json();
  document.getElementById('s-total').textContent = d.total;
  document.getElementById('s-fine').textContent  = '₹' + (d.fines >= 1000 ? Math.round(d.fines/1000)+'K' : d.fines);
  document.getElementById('s-sig').textContent   = d.signal || '--';
}

async function fetchViolations() {
  const r = await fetch('/api/violations'); const rows = await r.json();
  const el = document.getElementById('v-list');
  el.innerHTML = rows.map(v => {
    const m = TYPE_META[v.type] || { icon:'⚠', color:'#aaa', bg:'rgba(170,170,170,.1)' };
    return `<div class="vrow">
      <div class="vicon" style="background:${m.bg};border:1px solid ${m.color}30">${m.icon}</div>
      <div class="vbody">
        <div class="vtitle" style="color:${m.color}">${v.type}</div>
        <div class="vmeta">${v.plate} · ${v.timestamp}</div>
      </div>
      <div class="vfine" style="color:${m.color}">₹${v.fine}</div>
    </div>`;
  }).join('');
}

function exportCSV() { window.location.href = '/api/export'; }

setInterval(fetchStats, 2000);
setInterval(fetchViolations, 3000);
fetchStats(); fetchViolations();
</script>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(HTML)

def gen_frames():
    cap = cv2.VideoCapture(CAMERA_SOURCE)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    prev_time = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            # Loop video file
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        frame = detector.process_frame(frame)

        # FPS overlay
        now  = time.time()
        fps  = 1.0 / (now - prev_time + 1e-9)
        prev_time = now
        cv2.putText(frame, f"FPS: {fps:.1f}", (frame.shape[1]-100, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)

        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")

@app.route("/video_feed")
def video_feed():
    return Response(gen_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/api/stats")
def api_stats():
    s = get_stats()
    s["signal"] = detector.signal if detector else "UNKNOWN"
    return jsonify(s)

@app.route("/api/violations")
def api_violations():
    return jsonify(get_violations())

@app.route("/api/export")
def api_export():
    import csv, io
    rows = get_violations()
    out  = io.StringIO()
    w    = csv.DictWriter(out, fieldnames=["id","type","plate","fine","timestamp","confidence"])
    w.writeheader(); w.writerows(rows)
    from flask import make_response
    resp = make_response(out.getvalue())
    resp.headers["Content-Disposition"] = "attachment; filename=violations.csv"
    resp.headers["Content-Type"] = "text/csv"
    return resp

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    init_db()
    detector = ViolationDetector()
    print("\n[TVDS] ✓ System ready")
    print("[TVDS] → Open http://localhost:5000\n")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
