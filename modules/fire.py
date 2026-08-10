import cv2
from ultralytics import YOLO
import time
import os

fire_model = YOLO("models/fire.pt")
CONFIDENCE = 0.45
fire_score = 0
FIRE_FRAME_THRESHOLD = 1

def fire_detect(frame):
    global fire_score
    detected = False

    results = fire_model(frame, conf=CONFIDENCE, verbose=False)
    for r in results:
        for box in r.boxes:
            if fire_model.names[int(box.cls[0])] == "fire":
                detected = True
                break

    fire_score = fire_score + 1 if detected else max(0, fire_score - 1)

    if fire_score >= FIRE_FRAME_THRESHOLD:
        return True
    return False
