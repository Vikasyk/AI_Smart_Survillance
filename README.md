# AI Smart Surveillance System - Automated Visual Monitoring for Anomaly and Threat Detection

## Overview

This project is an AI-based smart surveillance system designed specifically for large-scale retail environments and shopping mall security. It uses deep learning models (YOLOv8) combined with computer vision tracking (DeepSORT) and face recognition (LBPH) to automatically analyze video streams and detect multiple security threats in real-time. 

By automating the monitoring process, the system significantly reduces reliance on manual CCTV supervision, enhances situational awareness, and provides a scalable, practical solution for improving safety in modern shopping malls.

## Features

The system actively monitors for the following anomalies and threats:
- **🔥 Fire Detection**: Detects fire and flame regions in video frames using a custom-trained YOLOv8 model.
- **🥊 Fight / Violence Detection**: Recognizes aggressive postures and physical fights using YOLOv8.
- **🧍 Loitering Detection**: Tracks individuals using YOLOv8 and DeepSORT to analyze prolonged stationary behavior based on time and movement thresholds.
- **⛔ Restricted Area Intrusion**: Detects unauthorized entry into staff-only zones using polygon-based region mapping and LBPH face recognition to differentiate authorized personnel from unauthorized individuals.

### Alerting System
- **Real-Time Dashboard**: A Streamlit-based interactive interface that overlays bounding boxes and alert messages onto the live feed.
- **Automatic Evidence Capture**: Saves a screenshot immediately when a threat is detected.
- **Email Notifications**: Automatically sends an email alert with the attached screenshot to the concerned authorities.

## Project Structure

```
├── app2.py                           # Main Streamlit application
├── requirements.txt                  # Python dependencies
├── models/                           # Pre-trained and custom YOLOv8 models (fire.pt, best.pt, etc.)
├── modules/                          # Detection logic modules
│   ├── fire.py                       # Fire detection logic
│   ├── fight.py                      # Fight detection logic
│   ├── loitering.py                  # Loitering detection logic
│   └── restricted.py                 # Restricted area intrusion logic
├── utils/                            # Utility scripts
│   ├── alert.py                      # Logic for saving alert screenshots
│   └── email_alert.py                # Logic for sending email notifications
├── alerts/                           # Directory where alert screenshots are saved
├── authorized_faces/                 # Directory containing face data for authorized personnel
└── restricted_area.json              # Polygon coordinates for the restricted area
```

## Prerequisites

- **Python 3.8+**
- **Hardware**: A modern Intel i5 / Ryzen 5 processor or better, and a webcam/CCTV camera.
- **GPU**: NVIDIA GPU (Optional, but highly recommended for faster inference).

## Installation

1. **Clone the repository:**
   ```bash
   git clone <repository_url>
   cd <repository_folder>
   ```

2. **Create and activate a virtual environment (optional but recommended):**
   ```bash
   python -m venv venv
   # On Windows
   venv\Scripts\activate
   # On Linux/Mac
   source venv/bin/activate
   ```

3. **Install the dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. **Run the Streamlit Dashboard:**
   ```bash
   streamlit run app2.py
   ```

2. **Dashboard Controls:**
   - Use the sidebar to toggle specific detection modules on or off (Fire, Loitering, Restricted Area, Fight).
   - Select the video source: Use a **Webcam** for live monitoring or upload a **Video File** for testing.
   - Click **▶️ Start Capture** to begin real-time analysis.
   - Alerts and screenshots will appear on the dashboard in real-time, and emails will be dispatched in the background.

## Future Enhancements
- Improve scalability for large-scale, multi-camera deployment.
- Integrate the system with cloud or edge computing platforms.
- Add self-learning or adaptive capabilities to improve performance over time.
