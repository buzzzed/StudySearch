"""Persistence: restart-and-reopen, upgrading a database written by the ORIGINAL app, safe reindex, Turso wrapper."""
import json
import sqlite3
import time

import pytest
from fastapi.testclient import TestClient

from studysearch import llm, mailer, retrieval, studytool
from conftest import signup, upload

OLD_SCHEMA = """
CREATE TABLE users (id TEXT PRIMARY KEY, username TEXT NOT NULL, email TEXT NOT NULL UNIQUE, password_hash TEXT NOT NULL, salt TEXT NOT NULL, created_at REAL NOT NULL, bio TEXT NOT NULL DEFAULT '');
CREATE TABLE auth_tokens (token TEXT PRIMARY KEY, user_id TEXT NOT NULL, created_at REAL NOT NULL, expires_at REAL NOT NULL);
CREATE TABLE sessions (id TEXT PRIMARY KEY, name TEXT NOT NULL DEFAULT 'My Notebook', created_at REAL NOT NULL, last_used REAL NOT NULL, user_id TEXT);
CREATE TABLE documents (id TEXT PRIMARY KEY, session_id TEXT NOT NULL, filename TEXT NOT NULL, file_type TEXT NOT NULL, slide_count INTEGER NOT NULL DEFAULT 0, uploaded_at REAL NOT NULL);
CREATE TABLE chunks (id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, session_id TEXT NOT NULL, slide_num INTEGER NOT NULL, text TEXT NOT NULL, tokens TEXT NOT NULL);
CREATE TABLE conversations (id TEXT PRIMARY KEY, session_id TEXT NOT NULL, created_at REAL NOT NULL, title TEXT);
CREATE TABLE messages (id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL, sources TEXT, created_at REAL NOT NULL);
CREATE TABLE community_posts (id TEXT PRIMARY KEY, user_id TEXT NOT NULL, username TEXT NOT NULL, ap_class TEXT NOT NULL, title TEXT NOT NULL, body TEXT NOT NULL, category TEXT NOT NULL DEFAULT 'general', unit TEXT NOT NULL DEFAULT '', created_at REAL NOT NULL);
CREATE TABLE community_replies (id TEXT PRIMARY KEY, post_id TEXT NOT NULL, user_id TEXT NOT NULL, username TEXT NOT NULL, body TEXT NOT NULL, created_at REAL NOT NULL);
CREATE TABLE user_votes (user_id TEXT NOT NULL, post_id TEXT NOT NULL, created_at REAL NOT NULL, PRIMARY KEY (user_id, post_id));
CREATE TABLE study_progress (id TEXT PRIMARY KEY, user_id TEXT NOT NULL, session_id TEXT NOT NULL, activity_type TEXT NOT NULL, topic TEXT NOT NULL DEFAULT '', score REAL, total REAL, created_at REAL NOT NULL);
CREATE TABLE password_reset_tokens (token TEXT PRIMARY KEY, user_id TEXT NOT NULL, created_at REAL NOT NULL, expires_at REAL NOT NULL, used INTEGER NOT NULL DEFAULT 0);
CREATE TABLE share_links (token TEXT PRIMARY KEY, session_id TEXT NOT NULL, user_id TEXT NOT NULL, created_at REAL NOT NULL);
"""
MAKEUP = "The makeup exam begins at 4:15 p.m. in Room 218."
REGULAR = "The regular exam is on Friday at 9:00 a.m. in the gym."


def build_legacy_db(path):
    """A database exactly as the original app wrote it: '[Slide n]' text prefixes, uuid passage ids, old sources format."""
    c = sqlite3.connect(path)
    c.executescript(OLD_SCHEMA)
    now = time.time()
    salt = "abc"
    c.execute("INSERT INTO users VALUES ('u-old','olduser','old@example.com',?,?,?,'')", (studytool.hash_password("old-password-1", salt), salt, now))
    c.execute("INSERT INTO sessions VALUES ('s-old','Bio 101',?,?,'u-old')", (now, now))
    c.execute("INSERT INTO sessions VALUES ('s-orphan','Nobody owns me',?,?,NULL)", (now, now))
    c.execute("INSERT INTO documents VALUES ('d-deck','s-old','exam-deck.pptx','pptx',2,?)", (now,))
    c.execute("INSERT INTO documents VALUES ('d-orph','s-orphan','private.txt','txt',1,?)", (now,))
    rows = [("c-reg", "d-deck", "s-old", 3, f"[Slide 3] {REGULAR}"), ("c-mk", "d-deck", "s-old", 7, f"[Slide 7] {MAKEUP}"),
            ("c-orph", "d-orph", "s-orphan", 1, "[Section 1] The orphan notebook contains the passphrase ORPHAN-CANARY-55.")]
    for cid, did, sid, n, text in rows:
        c.execute("INSERT INTO chunks VALUES (?,?,?,?,?,?)", (cid, did, sid, n, text, json.dumps(studytool.tokenize(text))))
    c.execute("INSERT INTO conversations VALUES ('conv-old','s-old',?,'Where is the makeup exam?')", (now,))
    c.execute("INSERT INTO messages VALUES ('m1','conv-old','user','Where is the makeup exam?',NULL,?)", (now,))
    c.execute("INSERT INTO messages VALUES ('m2','conv-old','assistant','Room 218 at 4:15.',?,?)",
              (json.dumps([{"doc": "exam-deck.pptx", "slide": 7}]), now + 0.001))
    c.execute("INSERT INTO password_reset_tokens VALUES ('plaintext-token-from-old-app','u-old',?,?,0)", (now, now + 3600))
    c.execute("INSERT INTO share_links VALUES ('old-share-token','s-old','u-old',?)", (now,))
    c.commit(); c.close()


@pytest.fixture()
def legacy(tmp_path, monkeypatch):
    path = str(tmp_path / "legacy.db")
    build_legacy_db(path)
    monkeypatch.setattr(studytool, "DB_PATH", path)
    studytool.init_db()
    return path


def login(client):
    r = client.post("/api/auth/login", json={"email": "old@example.com", "password": "old-password-1"})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['token']}"}


def test_upgrade_keeps_every_row_and_the_old_password_works(legacy, client):
    c = sqlite3.connect(legacy)
    counts = {t: c.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("users", "sessions", "documents", "chunks", "conversations", "messages")}
    assert counts == {"users": 1, "sessions": 2, "documents": 2, "chunks": 3, "conversations": 1, "messages": 2}
    assert login(client)
    studytool.init_db(); studytool.init_db()                                                 # idempotent


def test_old_notebook_is_searchable_and_cites_the_right_slide(legacy, client):
    h = login(client)
    r = client.post("/api/sessions/s-old/search", headers=h, json={"query": "where is the makeup exam"}).json()
    top = r["results"][0]
    assert top["id"] == "c-mk" and top["location"] == "Slide 7" and top["doc_name"] == "exam-deck.pptx"   # passage id kept
    assert top["text"] == MAKEUP                                                                       # label prefix moved out of the text
    p = client.get("/api/sessions/s-old/passages/c-mk", headers=h).json()
    assert p["text"] == MAKEUP and p["location"] == "Slide 7"


def test_old_conversation_reopens(legacy, client):
    h = login(client)
    assert [c["id"] for c in client.get("/api/sessions/s-old/conversations", headers=h).json()] == ["conv-old"]
    msgs = client.get("/api/sessions/s-old/conversations/conv-old", headers=h).json()["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant"] and msgs[1]["content"] == "Room 218 at 4:15."
    legacy_src = msgs[1]["sources"]["candidates"][0]
    assert legacy_src["doc_name"] == "exam-deck.pptx" and legacy_src["location"] == "Slide 7" and legacy_src["legacy"] is True
    assert msgs[1]["sources"]["cited"] == []                                                 # an old answer never gains made-up citations


def test_follow_up_in_an_old_conversation_works(legacy, client):
    llm.set_provider(llm.FixtureProvider())
    h = login(client)
    r = client.post("/api/sessions/s-old/ask", headers=h, json={"question": "what about the regular exam?", "conversation_id": "conv-old", "request_id": "r-1"})
    assert r.status_code == 200, r.text
    assert r.json()["conversation_id"] == "conv-old"
    n = len(client.get("/api/sessions/s-old/conversations/conv-old", headers=h).json()["messages"])
    assert n == 4


def test_unowned_notebooks_stay_locked_and_are_never_auto_assigned(legacy, client):
    new = signup(client, "newbie", "new@example.com")
    assert client.get("/api/sessions/s-orphan").status_code == 401
    assert client.get("/api/sessions/s-orphan", headers=new["headers"]).status_code == 404
    assert client.get("/api/sessions/s-orphan", headers=login(client)).status_code == 404          # not even the old account
    assert all(s["id"] != "s-orphan" for s in client.get("/api/sessions", headers=new["headers"]).json()["notebooks"])
    c = sqlite3.connect(legacy)
    assert c.execute("SELECT user_id FROM sessions WHERE id='s-orphan'").fetchone()[0] is None
    r = client.post("/api/sessions/s-orphan/search", headers=new["headers"], json={"query": "passphrase"})
    assert r.status_code == 404 and "ORPHAN-CANARY" not in r.text


def test_old_share_link_still_opens_read_only(legacy, client):
    r = client.get("/api/shared/old-share-token")
    assert r.status_code == 200 and r.json()["session_name"] == "Bio 101"
    assert client.post("/api/shared/old-share-token/search", json={"query": "makeup exam"}).json()["results"][0]["id"] == "c-mk"
    assert client.get("/api/sessions/s-old", headers={"Authorization": "Bearer old-share-token"}).status_code in (401, 404)


def test_plaintext_reset_tokens_from_the_old_design_are_dead(legacy, client):
    assert client.post("/api/auth/reset", json={"token": "plaintext-token-from-old-app", "new_password": "hijacked-pw-1"}).status_code == 400


def test_reindex_dry_run_changes_nothing_and_real_run_keeps_ids(legacy):
    c = sqlite3.connect(legacy)
    before = c.execute("SELECT id, text, idx_ver FROM chunks ORDER BY id").fetchall()
    with studytool.db() as conn:
        dry = studytool.reindex_session(conn, "s-old", dry_run=True)
    assert dry["passages_before"] == 2 and dry["failed"] == []
    assert c.execute("SELECT id, text, idx_ver FROM chunks ORDER BY id").fetchall() == before
    with studytool.db() as conn:
        done = studytool.reindex_session(conn, "s-old")
        again = studytool.reindex_session(conn, "s-old")
    assert done["kept_ids"] == 2 and done["passages_after"] == 2
    assert again["documents"] == 0                                                         # nothing left to do: idempotent
    after = {r[0]: r for r in c.execute("SELECT id, text, location, idx_ver FROM chunks WHERE session_id='s-old'")}
    assert after["c-mk"][1] == MAKEUP and after["c-mk"][2] == "Slide 7" and after["c-mk"][3] == studytool.INDEX_VERSION
    assert c.execute("SELECT text FROM chunks WHERE id='c-orph'").fetchone()[0].startswith("[Section 1]")   # other notebooks untouched


def test_reindex_splits_a_long_legacy_passage_without_losing_text(tmp_path, monkeypatch):
    path = str(tmp_path / "long.db")
    build_legacy_db(path)
    sentences = [f"Fact number {i} is that item{i} weighs {i * 3} grams." for i in range(80)]
    c = sqlite3.connect(path)
    c.execute("UPDATE chunks SET text=? WHERE id='c-reg'", ("[Slide 3] " + " ".join(sentences),))
    c.commit(); c.close()
    monkeypatch.setattr(studytool, "DB_PATH", path)
    studytool.init_db()
    with studytool.db() as conn:
        s = studytool.reindex_session(conn, "s-old")
        rows = [dict(r) for r in conn.execute("SELECT id, text, location, sub FROM chunks WHERE doc_id='d-deck' AND slide_num=3 ORDER BY sub").fetchall()]
    assert s["split"] == 1 and len(rows) > 1 and all(r["location"] == "Slide 3" for r in rows)
    joined = " ".join(r["text"] for r in rows)
    for sentence in sentences:
        assert sentence in joined                                                          # every sentence still present
    assert [r["id"] for r in rows][0] == f"d-deck:3:0"


def test_conversation_and_citation_survive_a_restart(tmp_path, monkeypatch):
    """Ask, close everything, start a brand-new app instance on the same file, reopen: same answer, same cited passage text."""
    llm.set_provider(llm.FixtureProvider())
    with TestClient(studytool.app, raise_server_exceptions=False) as c1:
        u = signup(c1)
        deck = (b"Regular exam: the regular exam is on Friday at 9:00 a.m. in the gym.\n\n"
                b"Makeup exam: " + MAKEUP.encode() + b" Bring a student ID.")
        assert upload(c1, u["headers"], u["sid"], "exam.txt", deck, "text/plain").status_code == 200
        done = c1.post(f"/api/sessions/{u['sid']}/ask", headers=u["headers"], json={"question": "Where is the makeup exam?", "request_id": "q1"}).json()
        conv, cited = done["conversation_id"], done["cited"]
        assert cited and "Room 218" in cited[0]["text"]
        answer = done["answer"]
    llm.reset_provider()
    retrieval.set_embedder(None)                                                           # a cold process: nothing cached in memory
    with TestClient(studytool.app, raise_server_exceptions=False) as c2:
        login2 = c2.post("/api/auth/login", json={"email": "test@example.com", "password": "password123"})
        assert login2.status_code == 200
        h = {"Authorization": f"Bearer {login2.json()['token']}"}
        listing = c2.get(f"/api/sessions/{u['sid']}/conversations", headers=h).json()
        assert [x["id"] for x in listing] == [conv]
        msgs = c2.get(f"/api/sessions/{u['sid']}/conversations/{conv}", headers=h).json()["messages"]
        assert msgs[-1]["content"] == answer
        snap = msgs[-1]["sources"]["cited"][0]
        assert snap["text"] == cited[0]["text"] and snap["doc_name"] == "exam.txt" and snap["chunk_id"] == cited[0]["chunk_id"]
        p = c2.get(f"/api/sessions/{u['sid']}/passages/{snap['chunk_id']}", headers=h).json()
        assert "Room 218" in p["text"] and p["doc_name"] == "exam.txt"
        # the first token still works (sessions persist across restarts) and the old token string is the same one
        assert c2.get("/api/auth/me", headers=u["headers"]).status_code == 200


def test_saved_citation_still_readable_after_the_document_is_deleted(client):
    llm.set_provider(llm.FixtureProvider())
    u = signup(client)
    upload(client, u["headers"], u["sid"], "exam.txt", MAKEUP.encode() + b" Bring a student ID.", "text/plain")
    done = client.post(f"/api/sessions/{u['sid']}/ask", headers=u["headers"], json={"question": "Where is the makeup exam?", "request_id": "q"}).json()
    doc_id = client.get(f"/api/sessions/{u['sid']}", headers=u["headers"]).json()["documents"][0]["id"]
    assert client.delete(f"/api/sessions/{u['sid']}/documents/{doc_id}", headers=u["headers"]).status_code == 200
    msgs = client.get(f"/api/sessions/{u['sid']}/conversations/{done['conversation_id']}", headers=u["headers"]).json()["messages"]
    assert "Room 218" in msgs[-1]["sources"]["cited"][0]["text"]                            # the saved snapshot outlives the file
    assert client.get(f"/api/sessions/{u['sid']}/passages/{done['cited'][0]['chunk_id']}", headers=u["headers"]).status_code == 404


def test_guest_notebook_requires_its_key_after_restart(client):
    r = client.post("/api/sessions", json={"name": "guest nb"}).json()
    sid, key = r["session_id"], r["guest_key"]
    assert client.get(f"/api/sessions/{sid}").status_code == 401
    assert client.get(f"/api/sessions/{sid}", headers={"X-Guest-Key": "wrong"}).status_code == 404
    with TestClient(studytool.app) as c2:
        assert c2.get(f"/api/sessions/{sid}", headers={"X-Guest-Key": key}).status_code == 200
    c = sqlite3.connect(studytool.DB_PATH)
    assert key not in json.dumps(c.execute("SELECT * FROM sessions").fetchall())          # only a hash is stored


def test_turso_wrapper_roundtrip_on_a_local_libsql_file(tmp_path, monkeypatch):
    """The Turso code path (dict-row wrapper, per-statement schema/migrations, commits) against a real libsql engine, locally."""
    pytest.importorskip("libsql_experimental")
    path = str(tmp_path / "turso_local.db")
    monkeypatch.setattr(studytool, "TURSO_DATABASE_URL", path)
    monkeypatch.setattr(studytool, "TURSO_AUTH_TOKEN", "")
    try:
        studytool.init_db()
        with TestClient(studytool.app, raise_server_exceptions=False) as c:
            u = signup(c, "turso", "turso@example.com")
            assert upload(c, u["headers"], u["sid"], "n.txt", MAKEUP.encode() + b" Bring an ID.", "text/plain").status_code == 200
            r = c.post(f"/api/sessions/{u['sid']}/search", headers=u["headers"], json={"query": "makeup exam room"}).json()
            assert "Room 218" in r["results"][0]["text"]
            assert c.get("/api/health").json()["db"] == "turso"
    finally:
        monkeypatch.setattr(studytool, "TURSO_DATABASE_URL", "")


def test_turso_wrapper_upgrades_a_legacy_file(tmp_path, monkeypatch):
    pytest.importorskip("libsql_experimental")
    path = str(tmp_path / "turso_legacy.db")
    build_legacy_db(path)
    monkeypatch.setattr(studytool, "TURSO_DATABASE_URL", path)
    monkeypatch.setattr(studytool, "TURSO_AUTH_TOKEN", "")
    try:
        studytool.init_db()
        with TestClient(studytool.app, raise_server_exceptions=False) as c:
            h = login(c)
            r = c.post("/api/sessions/s-old/search", headers=h, json={"query": "makeup exam"}).json()
            assert r["results"][0]["id"] == "c-mk" and r["results"][0]["location"] == "Slide 7"
    finally:
        monkeypatch.setattr(studytool, "TURSO_DATABASE_URL", "")
