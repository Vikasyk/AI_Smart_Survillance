import cv2
import numpy as np
import os
import json
from ultralytics import YOLO

# ============================
# LOAD MODELS
# ============================
yolo = YOLO("models/yolov8n.pt")

with open("restricted_area.json", "r") as f:
    restricted_area = np.array(json.load(f), dtype=np.int32)

face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
face_recognizer = cv2.face.LBPHFaceRecognizer_create()

AUTHORIZED_LABEL = 0
faces, labels = [], []

guard_folder = os.path.join("authorized_faces", "guard")

for img_name in os.listdir(guard_folder):
    img = cv2.imread(os.path.join(guard_folder, img_name))
    if img is None:
        continue
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    detected = face_cascade.detectMultiScale(gray, 1.1, 4)

    for (x, y, w, h) in detected:
        face = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
        faces.append(face)
        labels.append(AUTHORIZED_LABEL)

face_recognizer.train(faces, np.array(labels))

person_status = {}

def get_person_id(cx, cy):
    return f"{cx//50}_{cy//50}"

def is_overlap(box, polygon, shape):
    mask_poly = np.zeros(shape[:2], dtype=np.uint8)
    mask_box = np.zeros(shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask_poly, [polygon], 255)
    x1, y1, x2, y2 = box
    cv2.rectangle(mask_box, (x1, y1), (x2, y2), 255, -1)
    return cv2.countNonZero(cv2.bitwise_and(mask_poly, mask_box)) > 500

def draw_label(frame, text, x, y, color):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(frame, (x, y - h - 6), (x + w + 6, y + 4), (0, 0, 0), -1)
    cv2.putText(frame, text, (x + 3, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

def restricted_detect(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    alert = False
    current_ids = set()

    results = yolo(frame, conf=0.5, verbose=False)

    for r in results:
        for box in r.boxes:
            if int(box.cls[0]) != 0:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx, cy = (x1 + x2)//2, (y1 + y2)//2
            pid = get_person_id(cx, cy)

            label_y = y1 - 10 if y1 > 60 else y1 + 20

            color = (255, 0, 0)
            label = "PERSON"

            if is_overlap((x1,y1,x2,y2), restricted_area, frame.shape):
                current_ids.add(pid)

                if pid not in person_status:
                    roi = gray[y1:y2, x1:x2]
                    faces = face_cascade.detectMultiScale(roi, 1.2, 6)

                    if len(faces) == 0:
                        person_status[pid] = "UNAUTHORIZED"
                    else:
                        for (fx, fy, fw, fh) in faces:
                            face = cv2.resize(roi[fy:fy+fh, fx:fx+fw], (200,200))
                            _, conf = face_recognizer.predict(face)
                            person_status[pid] = "AUTHORIZED" if conf < 90 else "UNAUTHORIZED"

                if person_status[pid] == "AUTHORIZED":
                    color = (0, 255, 0)
                    label = "AUTHORIZED PERSON"
                else:
                    color = (0, 0, 255)
                    label = "UNAUTHORIZED ENTRY"
                    alert = True

                draw_label(frame, "RESTRICTED AREA", x1, label_y - 20, color)

            cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
            draw_label(frame, label, x1, label_y, color)

    for pid in list(person_status.keys()):
        if pid not in current_ids:
            del person_status[pid]

    return alert
