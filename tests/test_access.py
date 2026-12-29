"""
Who may do what.  Rules under test (see studytool.notebook_for):
  owner            full use of own notebooks
  other account    nothing (404, no hint the notebook exists); unauthenticated -> 401
  guest notebook   full use with its X-Guest-Key only
  legacy orphan    notebooks with no owner and no guest key are locked until an operator claims them
  share link       read-only: documents, search, passages. Never uploads, deletes, AI, history, study data.
"""
import json
import time

import pytest

from studysearch import llm, studytool
from conftest import signup, upload

NOTE = b"Mitochondria produce ATP through oxidative phosphorylation in the inner membrane."


@pytest.fixture()
def two(client):
    a, b = signup(client, "Alice", "alice@example.com"), signup(client, "Bobby", "bob@example.com")
    r = upload(client, a["headers"], a["sid"], "alice.txt", NOTE, "text/plain").json()
    a["doc_id"] = r["doc_id"]
    return a, b


def _routes(sid, doc_id, chunk_id="x:1:0", conv="c1", quiz="q1"):
    return [
        ("get", f"/api/sessions/{sid}", None),
        ("post", f"/api/sessions/{sid}/search", {"query": "mitochondria"}),
        ("post", f"/api/sessions/{sid}/smart-search", {"query": "mitochondria"}),
        ("post", f"/api/sessions/{sid}/ask", {"question": "mitochondria"}),
        ("post", f"/api/sessions/{sid}/ask-stream", {"question": "mitochondria"}),
        ("post", f"/api/sessions/{sid}/explain", {"query": "mitochondria"}),
        ("get", f"/api/sessions/{sid}/conversations", None),
        ("get", f"/api/sessions/{sid}/conversations/{conv}", None),
        ("delete", f"/api/sessions/{sid}/conversations/{conv}", None),
        ("get", f"/api/sessions/{sid}/documents/{doc_id}", None),
        ("delete", f"/api/sessions/{sid}/documents/{doc_id}", None),
        ("get", f"/api/sessions/{sid}/passages/{chunk_id}", None),
        ("get", f"/api/sessions/{sid}/suggestions", None),
        ("post", f"/api/sessions/{sid}/flashcards", {"topic": ""}),
        ("post", f"/api/sessions/{sid}/quiz", {"topic": ""}),
        ("get", f"/api/sessions/{sid}/quizzes", None),
        ("get", f"/api/sessions/{sid}/quizzes/{quiz}", None),
        ("post", f"/api/sessions/{sid}/quizzes/{quiz}/attempts", {"attempt_id": "abcdefgh", "answers": []}),
        ("get", f"/api/sessions/{sid}/progress", None),
        ("post", f"/api/sessions/{sid}/progress", {"activity_type": "search"}),
        ("post", f"/api/sessions/{sid}/share", None),
        ("get", f"/api/sessions/{sid}/shares", None),
    ]


def _call(client, method, path, body, headers=None):
    kw = {"headers": headers or {}}
    if body is not None:
        kw["json"] = body
    return getattr(client, method)(path, **kw)


def test_other_account_gets_404_on_every_notebook_route(client, two):
    a, b = two
    for method, path, body in _routes(a["sid"], a["doc_id"]):
        r = _call(client, method, path, body, b["headers"])
        assert r.status_code == 404, (method, path, r.status_code, r.text[:100])
    r = client.post(f"/api/sessions/{a['sid']}/documents", headers=b["headers"], files={"file": ("x.txt", b"intruder text here for test", "text/plain")})
    assert r.status_code == 404
    docs = client.get(f"/api/sessions/{a['sid']}", headers=a["headers"]).json()["documents"]
    assert [d["filename"] for d in docs] == ["alice.txt"]               # nothing was added or removed


def test_unauthenticated_gets_401_on_every_notebook_route(client, two):
    a, _ = two
    for method, path, body in _routes(a["sid"], a["doc_id"]):
        assert _call(client, method, path, body).status_code == 401, (method, path)
    r = client.post(f"/api/sessions/{a['sid']}/documents", files={"file": ("x.txt", b"intruder text here for test", "text/plain")})
    assert r.status_code == 401


def test_invalid_or_expired_token_is_rejected_not_downgraded(client, two):
    a, _ = two
    bad = {"Authorization": "Bearer not-a-token"}
    assert client.get(f"/api/sessions/{a['sid']}", headers=bad).status_code == 401
    assert client.post("/api/sessions", json={"name": "x"}, headers=bad).status_code == 401      # no silent guest notebook
    conn = studytool.get_db()
    conn.execute("UPDATE auth_tokens SET expires_at=?", (time.time() - 5,)); conn.commit(); conn.close()
    assert client.get(f"/api/sessions/{a['sid']}", headers=a["headers"]).status_code == 401


def test_owner_can_use_everything(client, two):
    a, _ = two
    llm.set_provider(llm.FixtureProvider())
    assert client.get(f"/api/sessions/{a['sid']}", headers=a["headers"]).status_code == 200
    assert client.post(f"/api/sessions/{a['sid']}/search", headers=a["headers"], json={"query": "mitochondria"}).status_code == 200
    assert client.post(f"/api/sessions/{a['sid']}/ask", headers=a["headers"], json={"question": "mitochondria produce ATP"}).status_code == 200
    assert client.get(f"/api/sessions/{a['sid']}/progress", headers=a["headers"]).status_code == 200
    assert client.get("/api/sessions", headers=a["headers"]).json()["notebooks"][0]["id"] == a["sid"]


def test_a_user_can_have_several_notebooks_each_private(client, two):
    a, _ = two
    n2 = client.post("/api/sessions", json={"name": "Chem"}, headers=a["headers"]).json()["session_id"]
    upload(client, a["headers"], n2, "chem.txt", b"Acids donate protons while bases accept them in water.", "text/plain")
    res = client.post(f"/api/sessions/{n2}/search", headers=a["headers"], json={"query": "mitochondria"})
    assert res.status_code == 200 and res.json()["results"] == []         # notebook 1's notes are not in notebook 2


def test_guest_notebook_requires_its_key(client):
    g = client.post("/api/sessions", json={"name": "Guest"}).json()
    sid, key = g["session_id"], g["guest_key"]
    h = {"X-Guest-Key": key}
    assert upload(client, h, sid, "g.txt", NOTE, "text/plain").status_code == 200
    assert client.post(f"/api/sessions/{sid}/search", headers=h, json={"query": "ATP"}).status_code == 200
    assert client.post(f"/api/sessions/{sid}/search", json={"query": "ATP"}).status_code == 401
    assert client.post(f"/api/sessions/{sid}/search", headers={"X-Guest-Key": "wrong"}, json={"query": "ATP"}).status_code == 404
    other = signup(client, "Carol", "carol@example.com")
    assert client.get(f"/api/sessions/{sid}", headers=other["headers"]).status_code == 404
    assert client.post(f"/api/sessions/{sid}/share", headers=h).status_code == 403          # sharing needs an account


def test_legacy_orphan_notebooks_are_never_assigned_automatically(client):
    """A notebook created before ownership existed (no owner, no guest key) is locked, not handed to whoever asks."""
    conn = studytool.get_db()
    conn.execute("INSERT INTO sessions (id, name, created_at, last_used) VALUES ('legacy-1','Old',1,1)")
    conn.execute("INSERT INTO documents (id, session_id, filename, file_type, slide_count, uploaded_at) VALUES ('d1','legacy-1','old.txt','txt',1,1)")
    conn.commit(); conn.close()
    u = signup(client, "Dana", "dana@example.com")
    assert client.get("/api/sessions/legacy-1", headers=u["headers"]).status_code == 404
    assert client.get("/api/sessions/legacy-1").status_code == 401
    assert client.get("/api/auth/me", headers=u["headers"]).json()["session_id"] == u["sid"]
    conn = studytool.get_db()
    assert conn.execute("SELECT user_id FROM sessions WHERE id='legacy-1'").fetchone()["user_id"] is None
    conn.close()


def test_share_link_is_read_only(client, two):
    a, b = two
    token = client.post(f"/api/sessions/{a['sid']}/share", headers=a["headers"]).json()["token"]
    # allowed: look, search, open passages, read documents
    info = client.get(f"/api/shared/{token}").json()
    assert info["read_only"] and info["documents"][0]["filename"] == "alice.txt"
    res = client.post(f"/api/shared/{token}/search", json={"query": "mitochondria ATP"}).json()["results"]
    assert res and "<mark>" in res[0]["highlighted"]
    pid = res[0]["id"]
    assert client.get(f"/api/shared/{token}/passages/{pid}").json()["text"].startswith("Mitochondria")
    assert client.get(f"/api/shared/{token}/documents/{a['doc_id']}").json()["passages"]
    # a recipient who is signed in as someone else gets no extra rights either
    sid = a["sid"]
    for method, path, body in _routes(sid, a["doc_id"]):
        assert _call(client, method, path, body, b["headers"]).status_code == 404
    # the token is not a notebook id and unlocks nothing under /sessions
    assert client.get(f"/api/sessions/{token}", headers=b["headers"]).status_code == 404
    assert client.post(f"/api/sessions/{token}/search", json={"query": "x"}, headers=b["headers"]).status_code == 404
    # the link can't be used against another notebook's documents
    other_doc = upload(client, b["headers"], b["sid"], "bob.txt", b"Bob private fact: lysosomes digest waste inside cells.", "text/plain").json()["doc_id"]
    assert client.get(f"/api/shared/{token}/documents/{other_doc}").status_code == 404
    bob_pid = client.post(f"/api/sessions/{b['sid']}/search", headers=b["headers"], json={"query": "lysosomes"}).json()["results"][0]["id"]
    assert client.get(f"/api/shared/{token}/passages/{bob_pid}").status_code == 404
    assert client.post(f"/api/shared/{token}/search", json={"query": "lysosomes digest"}).json()["results"] == []


def test_share_links_are_stable_and_revocable(client, two):
    a, _ = two
    t1 = client.post(f"/api/sessions/{a['sid']}/share", headers=a["headers"]).json()["token"]
    t2 = client.post(f"/api/sessions/{a['sid']}/share", headers=a["headers"]).json()["token"]
    assert t1 == t2                                                       # clicking Share twice doesn't mint new links
    assert client.get(f"/api/sessions/{a['sid']}/shares", headers=a["headers"]).json()["shares"][0]["token"] == t1
    assert client.delete(f"/api/sessions/{a['sid']}/share/{t1}", headers=a["headers"]).status_code == 200
    assert client.get(f"/api/shared/{t1}").status_code == 404
    t3 = client.post(f"/api/sessions/{a['sid']}/share", headers=a["headers"]).json()["token"]
    assert t3 != t1 and client.get(f"/api/shared/{t3}").status_code == 200


def test_only_owner_can_revoke(client, two):
    a, b = two
    t = client.post(f"/api/sessions/{a['sid']}/share", headers=a["headers"]).json()["token"]
    assert client.delete(f"/api/sessions/{a['sid']}/share/{t}", headers=b["headers"]).status_code == 404
    assert client.get(f"/api/shared/{t}").status_code == 200


def test_conversation_ids_are_scoped_to_their_notebook(client, two):
    a, b = two
    llm.set_provider(llm.FixtureProvider())
    d = client.post(f"/api/sessions/{a['sid']}/ask", headers=a["headers"], json={"question": "mitochondria produce ATP"}).json()
    # Bob owns a different notebook; asking for Alice's conversation through HIS notebook must not work either
    assert client.get(f"/api/sessions/{b['sid']}/conversations/{d['conversation_id']}", headers=b["headers"]).status_code == 404
