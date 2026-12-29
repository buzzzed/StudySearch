"""Password reset: emailed single-use links, identical public answers, honest behaviour when mail is not set up."""
import logging
import re
import time

import pytest

from studysearch import mailer, studytool
from conftest import signup


def link_token(msg):
    body = msg.get_content()
    m = re.search(r"/app#reset=([\w-]+)", body)
    assert m, body
    return m.group(1)


def request_reset(client, email="test@example.com"):
    return client.post("/api/auth/reset-request", json={"email": email})


def test_link_is_emailed_to_the_account_address_only(client, auth_user):
    r = request_reset(client)
    assert r.status_code == 200 and r.json()["ok"] is True
    assert len(mailer.OUTBOX) == 1
    msg = mailer.OUTBOX[0]
    assert msg["To"] == "test@example.com" and "reset" in msg["Subject"].lower()
    assert "http://testserver/app#reset=" in msg.get_content()      # fragment: never sent to servers or logs
    assert "token" not in r.json()


def test_public_response_is_identical_for_known_and_unknown(client, auth_user):
    a = request_reset(client, "test@example.com")
    b = request_reset(client, "nobody@example.com")
    c = request_reset(client, "")
    assert a.status_code == b.status_code == c.status_code == 200
    assert a.json() == b.json() == c.json()
    assert len(mailer.OUTBOX) == 1                                   # mail only went to the real account


def test_email_case_and_whitespace_are_normalised(client, auth_user):
    request_reset(client, "  TEST@Example.COM ")
    assert len(mailer.OUTBOX) == 1


def test_link_works_once_and_changes_the_password(client, auth_user):
    request_reset(client)
    tok = link_token(mailer.OUTBOX[-1])
    assert client.post("/api/auth/reset", json={"token": tok, "new_password": "brand-new-pw"}).status_code == 200
    assert client.post("/api/auth/login", json={"email": "test@example.com", "password": "password123"}).status_code == 401
    assert client.post("/api/auth/login", json={"email": "test@example.com", "password": "brand-new-pw"}).status_code == 200
    again = client.post("/api/auth/reset", json={"token": tok, "new_password": "another-pw-1"})
    assert again.status_code == 400 and "already used" in again.json()["detail"]


def test_successful_reset_signs_out_existing_sessions(client, auth_user, auth_header):
    other_device = client.post("/api/auth/login", json={"email": "test@example.com", "password": "password123"}).json()["token"]
    assert client.get("/api/auth/me", headers=auth_header).status_code == 200
    request_reset(client)
    client.post("/api/auth/reset", json={"token": link_token(mailer.OUTBOX[-1]), "new_password": "brand-new-pw"})
    assert client.get("/api/auth/me", headers=auth_header).status_code == 401
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {other_device}"}).status_code == 401


def test_expired_link_is_rejected(client, auth_user):
    request_reset(client)
    tok = link_token(mailer.OUTBOX[-1])
    conn = studytool.get_db()
    conn.execute("UPDATE password_reset_tokens SET expires_at=?", (time.time() - 1,)); conn.commit(); conn.close()
    assert client.post("/api/auth/reset", json={"token": tok, "new_password": "brand-new-pw"}).status_code == 400


def test_new_request_invalidates_the_previous_link(client, auth_user):
    request_reset(client)
    first = link_token(mailer.OUTBOX[-1])
    conn = studytool.get_db()
    conn.execute("UPDATE password_reset_tokens SET created_at=created_at-120"); conn.commit(); conn.close()   # past the 60 s cooldown
    request_reset(client)
    second = link_token(mailer.OUTBOX[-1])
    assert first != second
    assert client.post("/api/auth/reset", json={"token": first, "new_password": "brand-new-pw"}).status_code == 400
    assert client.post("/api/auth/reset", json={"token": second, "new_password": "brand-new-pw"}).status_code == 200


def test_rapid_repeat_requests_send_one_email(client, auth_user):
    request_reset(client); request_reset(client); request_reset(client)
    assert len(mailer.OUTBOX) == 1


def test_tokens_are_not_stored_in_plain_text(client, auth_user):
    request_reset(client)
    tok = link_token(mailer.OUTBOX[-1])
    conn = studytool.get_db()
    stored = [r["token"] for r in conn.execute("SELECT token FROM password_reset_tokens").fetchall()]
    conn.close()
    assert stored and tok not in stored and all(len(t) == 64 for t in stored)


def test_unconfigured_mail_is_reported_honestly_for_every_address(client, auth_user, monkeypatch, caplog):
    monkeypatch.setenv("MAIL_BACKEND", "")
    monkeypatch.delenv("SMTP_HOST", raising=False)
    with caplog.at_level(logging.ERROR, logger="studysearch"):
        known = request_reset(client, "test@example.com")
        unknown = request_reset(client, "nobody@example.com")
    assert known.status_code == unknown.status_code == 503
    assert known.json() == unknown.json()
    assert "isn't set up" in known.json()["detail"] and "sent" not in known.json()["detail"].lower().replace("isn't set up", "")
    assert any("no mail transport" in r.message for r in caplog.records)         # operator-facing message
    conn = studytool.get_db()
    assert conn.execute("SELECT COUNT(*) AS c FROM password_reset_tokens").fetchone()["c"] == 0
    conn.close()
    assert client.get("/api/health").json()["mail"] == "not configured"


def test_delivery_failure_is_logged_and_does_not_leak_account_existence(client, auth_user, monkeypatch, caplog):
    def fail(*a, **k):
        raise mailer.MailError("SMTP delivery failed: ConnectionRefusedError")
    monkeypatch.setattr(mailer, "send", fail)
    with caplog.at_level(logging.ERROR, logger="studysearch"):
        known = request_reset(client, "test@example.com")
        unknown = request_reset(client, "nobody@example.com")
    assert known.status_code == unknown.status_code == 200 and known.json() == unknown.json()
    assert any("delivery failed" in r.message for r in caplog.records)
    # the public wording never claims the email has already been sent
    assert "we'll email" in known.json()["message"] and "has been sent" not in known.json()["message"]


def test_file_backend_writes_an_eml(client, auth_user, monkeypatch, tmp_path):
    monkeypatch.setenv("MAIL_BACKEND", "file")
    monkeypatch.setenv("MAIL_FILE_DIR", str(tmp_path / "outbox"))
    request_reset(client)
    files = list((tmp_path / "outbox").glob("*.eml"))
    assert len(files) == 1 and b"reset=" in files[0].read_bytes()


def test_old_plaintext_tokens_are_purged_on_startup(client, auth_user):
    conn = studytool.get_db()
    uid = auth_user[1]
    conn.execute("INSERT INTO password_reset_tokens VALUES ('legacyplaintexttoken', ?, ?, ?, 0)", (uid, time.time(), time.time() + 3600))
    conn.commit(); conn.close()
    studytool.init_db()
    assert client.post("/api/auth/reset", json={"token": "legacyplaintexttoken", "new_password": "brand-new-pw"}).status_code == 400
