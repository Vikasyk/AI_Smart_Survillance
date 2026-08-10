import streamlit as st
import cv2
import os
import json
import numpy as np
import time
import tempfile
import threading

from modules.fire import fire_detect
from modules.loitering import loitering_detect
from modules.restricted import restricted_detect
from modules.fight import fight_detect
from utils.alert import save_alert
from utils.email_alert import send_email_alert

# ============================
# STREAMLIT CONFIG
# ============================
st.set_page_config(page_title="AI Smart Surveillance", layout="wide")
st.title("🚨 AI Smart Surveillance System")

# ============================
# SESSION STATE INIT
# ============================
if "is_running" not in st.session_state:
    st.session_state.is_running = False

if "last_alert_time" not in st.session_state:
    st.session_state.last_alert_time = 0

if "last_screenshot" not in st.session_state:
    st.session_state.last_screenshot = None

if "frame_count" not in st.session_state:
    st.session_state.frame_count = 0

# Stable alert banner
if "active_alert_text" not in st.session_state:
    st.session_state.active_alert_text = None

if "alert_display_until" not in st.session_state:
    st.session_state.alert_display_until = 0

# ✅ NEW: cache last annotated frame (for stable boxes)
if "last_annotated_frame" not in st.session_state:
    st.session_state.last_annotated_frame = None

# ============================
# CONSTANTS
# ============================
ALERT_COOLDOWN = 5
ALERT_DISPLAY_TIME = 4
FRAME_SKIP = 5

# ============================
# SIDEBAR – CONTROLS
# ============================
st.sidebar.header("Detection Modules")

fire_on = st.sidebar.checkbox("🔥 Fire", True)
loiter_on = st.sidebar.checkbox("🧍 Loitering", True)
restrict_on = st.sidebar.checkbox("⛔ Restricted Area", True)
fight_on = st.sidebar.checkbox("🥊 Fight", True)

st.sidebar.markdown("---")

source_type = st.sidebar.radio("Video Source", ["Webcam", "Upload Video"])

camera_index = 0
uploaded_video_path = None

if source_type == "Webcam":
    camera_index = st.sidebar.selectbox("Camera Index", [0, 1])
else:
    uploaded_file = st.sidebar.file_uploader(
        "Upload Video", type=["mp4", "avi", "mov"]
    )
    if uploaded_file:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_file.read())
        uploaded_video_path = tfile.name

# ============================
# START / STOP BUTTONS
# ============================
col1, col2 = st.columns(2)

with col1:
    if st.button("▶️ Start Capture"):
        st.session_state.is_running = True

with col2:
    if st.button("⏹ Stop Capture"):
        st.session_state.is_running = False

# ============================
# LOAD RESTRICTED AREA
# ============================
restricted_polygon = None
if os.path.exists("restricted_area.json"):
    with open("restricted_area.json") as f:
        restricted_polygon = np.array(json.load(f), dtype=np.int32)

# ============================
# UI PLACEHOLDERS
# ============================
frame_box = st.image([])
alert_box = st.empty()
latest_shot_box = st.empty()

# ============================
# VIDEO CAPTURE
# ============================
if st.session_state.is_running:

    if source_type == "Webcam":
        cap = cv2.VideoCapture(camera_index)
    else:
        if uploaded_video_path is None:
            st.warning("Please upload a video")
            st.stop()
        cap = cv2.VideoCapture(uploaded_video_path)

    if not cap.isOpened():
        st.error("❌ Cannot open video source")
        st.stop()

    # ============================
    # MAIN LOOP
    # ============================
    while st.session_state.is_running:
        ret, frame = cap.read()
        if not ret:
            break

        st.session_state.frame_count += 1
        process_frame = st.session_state.frame_count % FRAME_SKIP == 0

        alert_type = None
        alert_text = None

        # Draw restricted polygon always
        if restricted_polygon is not None:
            cv2.polylines(frame, [restricted_polygon], True, (0, 0, 255), 2)

        # ============================
        # DETECTION STEP (SKIPPED)
        # ============================
        if process_frame:
            small_frame = cv2.resize(frame, (640, 360))

            # Fire (small frame OK)
            if fire_on and fire_detect(small_frame):
                alert_type = "fire"
                alert_text = "🔥 FIRE DETECTED"

            # MUST use original frame for box drawing
            if loiter_on and loitering_detect(frame):
                alert_type = "loitering"
                alert_text = "🧍 LOITERING DETECTED"

            if restrict_on and restricted_detect(frame):
                alert_type = "restricted"
                alert_text = "⛔ UNAUTHORIZED ENTRY"

            if fight_on and fight_detect(frame):
                alert_type = "fight"
                alert_text = "🥊 FIGHT DETECTED"

            # ✅ cache annotated frame
            st.session_state.last_annotated_frame = frame.copy()

        else:
            # ✅ reuse last annotated frame → NO POPPING
            if st.session_state.last_annotated_frame is not None:
                frame = st.session_state.last_annotated_frame.copy()

        # ============================
        # SAVE ALERT + EMAIL
        # ============================
        now = time.time()
        if alert_type and (now - st.session_state.last_alert_time > ALERT_COOLDOWN):
            path = save_alert(frame, alert_type)

            threading.Thread(
                target=send_email_alert,
                args=(alert_type, path),
                daemon=True
            ).start()

            st.session_state.last_alert_time = now
            st.session_state.last_screenshot = path
            st.session_state.active_alert_text = alert_text
            st.session_state.alert_display_until = now + ALERT_DISPLAY_TIME

            alert_box.error(f"{alert_text} | Screenshot emailed & saved")

        # ============================
        # STABLE ALERT BANNER
        # ============================
        if (
            st.session_state.active_alert_text
            and time.time() < st.session_state.alert_display_until
        ):
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 50), (0, 0, 255), -1)
            cv2.putText(
                frame,
                st.session_state.active_alert_text,
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                3
            )

        # ============================
        # DISPLAY
        # ============================
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_box.image(frame_rgb)

        if st.session_state.last_screenshot:
            latest_shot_box.subheader("📸 Latest Alert Screenshot")
            latest_shot_box.image(
                st.session_state.last_screenshot,
                 use_container_width=True
            )

    cap.release()
