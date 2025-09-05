import os
import ssl
import smtplib
from email.message import EmailMessage


def send_email_alert(subject: str, body: str, override_to: str | None = None) -> bool:
    to_email = override_to or os.getenv("ALERT_EMAIL_TO")
    from_email = os.getenv("ALERT_EMAIL_FROM")
    app_password = os.getenv("ALERT_EMAIL_APP_PASSWORD")

    if not (to_email and from_email and app_password):
        return False

    msg = EmailMessage()
    msg.set_content(body)
    msg["Subject"] = subject
    msg["From"] = from_email
    msg["To"] = to_email

    context = ssl.create_default_context()
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=context) as smtp:
        smtp.login(from_email, app_password)
        smtp.send_message(msg)
    return True
