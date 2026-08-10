import time
import numpy as np
import cv2
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# ============================
# MODELS
# ============================
yolo = YOLO("models/yolov8n.pt")
tracker = DeepSort(max_age=30, n_init=3)

# ============================
# PARAMETERS
# ============================
LOITER_TIME_THRESHOLD = 10  # seconds
MOVE_THRESHOLD = 60         # pixels

loiter_data = {}

# ============================
# SAFE LABEL DRAW FUNCTION
# ============================
def draw_label(frame, text, x, y, color):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(frame, (x, y - h - 6), (x + w + 6, y + 4), (0, 0, 0), -1)
    cv2.putText(frame, text, (x + 3, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

# ============================
# MAIN FUNCTION
# ============================
def loitering_detect(frame):
    current_time = time.time()
    loitering_found = False

    results = yolo(frame, conf=0.4, verbose=False)
    detections = []

    # Person detection
    for r in results:
        for box in r.boxes:
            if int(box.cls[0]) == 0:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                detections.append(
                    ([x1, y1, x2 - x1, y2 - y1], float(box.conf[0]), "person")
                )

    tracks = tracker.update_tracks(detections, frame=frame)
    active_ids = set()

    for track in tracks:
        if not track.is_confirmed():
            continue

        tid = track.track_id
        active_ids.add(tid)

        l, t, w, h = map(int, track.to_ltrb())
        cx, cy = l + w // 2, t + h // 2

        if tid not in loiter_data:
            loiter_data[tid] = {
                "start_time": current_time,
                "last_position": (cx, cy)
            }

        last_x, last_y = loiter_data[tid]["last_position"]
        dist = np.hypot(cx - last_x, cy - last_y)

        if dist < MOVE_THRESHOLD:
            standing_time = current_time - loiter_data[tid]["start_time"]
        else:
            loiter_data[tid]["start_time"] = current_time
            standing_time = 0

        loiter_data[tid]["last_position"] = (cx, cy)

        label_y = t - 10 if t > 60 else t + 20

        if standing_time >= LOITER_TIME_THRESHOLD:
            loitering_found = True
            cv2.rectangle(frame, (l, t), (l + w, t + h), (0, 0, 255), 2)

            draw_label(frame, f"LOITERING ID:{tid}", l, label_y, (0, 0, 255))
            draw_label(frame, f"Time: {int(standing_time)}s",
                       l, label_y - 20, (0, 0, 255))
        else:
            cv2.rectangle(frame, (l, t), (l + w, t + h), (0, 255, 0), 2)
            draw_label(frame, f"ID:{tid}", l, label_y, (0, 255, 0))

    # Cleanup lost tracks
    for tid in list(loiter_data.keys()):
        if tid not in active_ids:
            del loiter_data[tid]

    return loitering_found
