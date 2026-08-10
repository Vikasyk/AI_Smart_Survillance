import smtplib
from email.message import EmailMessage
import os
import time

# ============================
# EMAIL CONFIG (CHANGE THESE)
# ============================
SENDER_EMAIL = "xxxxx@gmail.com"
APP_PASSWORD = "dkfs dvnm rezn sfwx "
RECEIVER_EMAIL = "xxxxxx@gmail.com"

SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587

# ============================
# EMAIL FUNCTION
# ============================
def send_email_alert(event_type, image_path):
    msg = EmailMessage()

    msg["From"] = SENDER_EMAIL
    msg["To"] = RECEIVER_EMAIL
    msg["Subject"] = f"🚨 ALERT: {event_type.upper()} DETECTED"

    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

    msg.set_content(
        f"""
        ALERT TYPE: {event_type.upper()}
        TIME: {timestamp}

        An event has been detected by the AI Smart Surveillance System.
        Please find the attached screenshot for verification.
        """
    )

    # Attach screenshot
    with open(image_path, "rb") as f:
        img_data = f.read()
        img_name = os.path.basename(image_path)

    msg.add_attachment(
        img_data,
        maintype="image",
        subtype="jpeg",
        filename=img_name
    )

    try:
        server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
        server.starttls()
        server.login(SENDER_EMAIL, APP_PASSWORD)
        server.send_message(msg)
        server.quit()
        print("[INFO] Email alert sent")
    except Exception as e:
        print("[ERROR] Email failed:", e)
