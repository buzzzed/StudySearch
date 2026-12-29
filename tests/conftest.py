"""Shared fixtures. Environment is pinned BEFORE studytool is imported: no Turso, no real AI, keyword-only
search (fast, no model download), and an in-memory mail transport."""
import os

os.environ["TURSO_DATABASE_URL"] = ""
os.environ["TURSO_AUTH_TOKEN"] = ""
os.environ["ANTHROPIC_API_KEY"] = ""
os.environ["SEMANTIC_SEARCH"] = "off"
os.environ["MAIL_BACKEND"] = "memory"
os.environ["PUBLIC_BASE_URL"] = "http://testserver"
os.environ.pop("STUDYSEARCH_LLM", None)

import pytest
from fastapi.testclient import TestClient

from studysearch import studytool, llm, mailer, retrieval

studytool.TURSO_DATABASE_URL = ""
studytool.ANTHROPIC_API_KEY = ""
retrieval.set_embedder(None)


@pytest.fixture(autouse=True)
def _isolated_env(tmp_path, monkeypatch):
    """Fresh database per test, no AI provider unless a test installs one, empty outbox."""
    monkeypatch.setattr(studytool, "DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setattr(studytool, "ANTHROPIC_API_KEY", "")
    monkeypatch.setenv("MAIL_BACKEND", "memory")
    retrieval.set_embedder(None)
    llm.reset_provider()
    mailer.OUTBOX.clear()
    studytool.limiter.enabled = False
    studytool.init_db()
    yield
    llm.reset_provider()
    retrieval.set_embedder(None)


@pytest.fixture()
def client():
    with TestClient(studytool.app, raise_server_exceptions=False) as c:
        yield c


def signup(client, name="testuser", email="test@example.com", password="password123"):
    r = client.post("/api/auth/signup", json={"username": name, "email": email, "password": password})
    assert r.status_code == 200, r.text
    d = r.json()
    return {"token": d["token"], "user_id": d["user_id"], "sid": d["session_id"],
            "headers": {"Authorization": f"Bearer {d['token']}"}}


@pytest.fixture()
def auth_user(client):
    """(token, user_id, session_id) of a test user."""
    u = signup(client)
    return u["token"], u["user_id"], u["sid"]


@pytest.fixture()
def auth_header(auth_user):
    return {"Authorization": f"Bearer {auth_user[0]}"}


BIO_TEXT = (
    "Photosynthesis is the process by which green plants convert sunlight "
    "into chemical energy stored in glucose. It occurs primarily in the "
    "chloroplasts of plant cells. The light-dependent reactions take place "
    "in the thylakoid membranes and produce ATP and NADPH. The Calvin cycle "
    "uses carbon dioxide and the products of the light reactions to synthesize "
    "glucose molecules. Chlorophyll is the main pigment that absorbs light energy. "
    "Water molecules are split during the light reactions releasing oxygen as a byproduct. "
    "The overall equation is 6CO2 + 6H2O + light energy -> C6H12O6 + 6O2. "
    "Photosynthesis is essential for life on Earth as it produces oxygen and organic compounds."
)


@pytest.fixture()
def session_with_doc(client, auth_user, auth_header):
    """(session_id, doc_id) of the test user's notebook holding one .txt document."""
    _, _, sid = auth_user
    r = client.post(f"/api/sessions/{sid}/documents", headers=auth_header,
                    files={"file": ("biology_notes.txt", BIO_TEXT.encode(), "text/plain")})
    assert r.status_code == 200, r.text
    return sid, r.json()["doc_id"]


def upload(client, headers, sid, name, data, ctype="application/octet-stream"):
    return client.post(f"/api/sessions/{sid}/documents", headers=headers, files={"file": (name, data, ctype)})
