import cv2
import os
import time

def save_alert(frame, alert_type):
    ts = time.strftime("%Y%m%d_%H%M%S")
    path = f"alerts/{alert_type}/{ts}.jpg"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, frame)
    return path
