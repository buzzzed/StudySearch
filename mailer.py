"""
Outgoing mail for password-reset links.

Backends (chosen by environment, evaluated on every call so tests can change them):

  SMTP     SMTP_HOST (+ SMTP_PORT=587, SMTP_USER, SMTP_PASSWORD, SMTP_FROM, SMTP_STARTTLS=1)   production
  file     MAIL_BACKEND=file  MAIL_FILE_DIR=./outbox     writes one .eml per message           local development
  memory   MAIL_BACKEND=memory                           keeps messages in ``OUTBOX``          automated tests

With none of these configured the mailer reports ``configured == False`` and the API tells the student that
password reset is unavailable instead of pretending a message was sent.
"""
import logging
import os
import smtplib
import time
import uuid
from email.message import EmailMessage
from pathlib import Path
from typing import List

log = logging.getLogger("studysearch")

OUTBOX: List[EmailMessage] = []        # used by the memory backend


class MailError(Exception):
    pass


def backend() -> str:
    b = os.getenv("MAIL_BACKEND", "").lower()
    if b in ("memory", "file", "smtp"):
        return b if (b != "smtp" or os.getenv("SMTP_HOST")) else ""
    return "smtp" if os.getenv("SMTP_HOST") else ""


def configured() -> bool:
    return bool(backend())


def describe() -> str:
    b = backend()
    return {"smtp": "smtp", "file": "file (development only)", "memory": "memory (tests)"}.get(b, "not configured")


def send(to: str, subject: str, body: str) -> None:
    b = backend()
    msg = EmailMessage()
    msg["To"] = to
    msg["Subject"] = subject
    msg["From"] = os.getenv("SMTP_FROM") or os.getenv("MAIL_FROM") or "StudySearch <no-reply@localhost>"
    msg["Date"] = time.strftime("%a, %d %b %Y %H:%M:%S +0000", time.gmtime())
    msg.set_content(body)
    if b == "memory":
        OUTBOX.append(msg)
    elif b == "file":
        d = Path(os.getenv("MAIL_FILE_DIR") or "outbox")
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{int(time.time() * 1000)}-{uuid.uuid4().hex[:6]}.eml").write_bytes(bytes(msg))
    elif b == "smtp":
        host, port = os.environ["SMTP_HOST"], int(os.getenv("SMTP_PORT", "587"))
        try:
            with smtplib.SMTP(host, port, timeout=15) as s:
                if os.getenv("SMTP_STARTTLS", "1") not in ("0", "false", "no"):
                    s.starttls()
                if os.getenv("SMTP_USER"):
                    s.login(os.environ["SMTP_USER"], os.getenv("SMTP_PASSWORD", ""))
                s.send_message(msg)
        except Exception as e:
            raise MailError(f"SMTP delivery failed: {type(e).__name__}: {e}")
    else:
        raise MailError("mail is not configured")
