import cv2
from ultralytics import YOLO

# ============================
# LOAD MODEL
# ============================
MODEL_PATH = "models/yolo_small_weights.pt"
CONFIDENCE = 0.5

model = YOLO(MODEL_PATH)

# ============================
# MAIN FUNCTION
# ============================
def fight_detect(frame):
    """
    Detects violence/fight in the frame.
    Draws bounding boxes on the frame.
    Returns True if fight detected.
    """

    fight_detected = False

    # Resize for consistent inference (same as your original code)
    frame_resized = cv2.resize(frame, (640, 640))

    # Run inference
    results = model(frame_resized, conf=CONFIDENCE, verbose=False)

    # Scaling factors (to map boxes back to original frame)
    h, w = frame.shape[:2]
    scale_x = w / 640
    scale_y = h / 640

    for box in results[0].boxes:
        class_id = int(box.cls)
        confidence = float(box.conf)

        # Violence class = 1
        if class_id == 1:
            fight_detected = True

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Scale back to original frame size
            x1 = int(x1 * scale_x)
            x2 = int(x2 * scale_x)
            y1 = int(y1 * scale_y)
            y2 = int(y2 * scale_y)

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)

            # Draw label
            cv2.putText(
                frame,
                f"FIGHT {confidence:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

    return fight_detected
