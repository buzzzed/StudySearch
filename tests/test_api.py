"""
Tests for the StudySearch FastAPI backend. Run with: pytest -q
Fixtures (fresh DB per test, no AI provider, in-memory mail) live in conftest.py.

Behaviour notes for reviewers: earlier versions of these tests called notebook routes without credentials and
asserted success, and asserted that the reset token was returned to the requester. Both encoded the
vulnerabilities fixed in this release, so those tests now assert the intended outcome (owner succeeds;
reset links go out by email) and the access rules are covered in depth in test_access.py / test_reset.py.
"""

import time
import json
import pytest

from studysearch import studytool, llm
from conftest import signup, upload

# ---------------------------------------------------------------------------
# 1. Health check
# ---------------------------------------------------------------------------

class TestHealth:
    def test_health_returns_ok(self, client):
        resp = client.get("/api/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert "version" in body


# ---------------------------------------------------------------------------
# 2. Auth flow
# ---------------------------------------------------------------------------

class TestAuth:
    def test_signup_valid(self, client):
        resp = client.post("/api/auth/signup", json={
            "username": "alice",
            "email": "alice@example.com",
            "password": "secret123",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert "token" in data
        assert "user_id" in data
        assert data["username"] == "alice"
        assert "session_id" in data

    def test_signup_duplicate_email(self, client):
        payload = {
            "username": "bob",
            "email": "dup@example.com",
            "password": "secret123",
        }
        client.post("/api/auth/signup", json=payload)
        resp = client.post("/api/auth/signup", json=payload)
        assert resp.status_code == 400
        assert "already exists" in resp.json()["detail"].lower()

    def test_signup_short_password(self, client):
        resp = client.post("/api/auth/signup", json={
            "username": "carol",
            "email": "carol@example.com",
            "password": "abc",
        })
        assert resp.status_code == 400
        assert "6 characters" in resp.json()["detail"]

    def test_login_valid(self, client, auth_user):
        resp = client.post("/api/auth/login", json={
            "email": "test@example.com",
            "password": "password123",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert "token" in data
        assert "session_id" in data

    def test_login_wrong_password(self, client, auth_user):
        resp = client.post("/api/auth/login", json={
            "email": "test@example.com",
            "password": "wrongpassword",
        })
        assert resp.status_code == 401

    def test_get_me_with_token(self, client, auth_user, auth_header):
        resp = client.get("/api/auth/me", headers=auth_header)
        assert resp.status_code == 200
        data = resp.json()
        assert data["email"] == "test@example.com"
        assert data["username"] == "testuser"
        assert "session_id" in data

    def test_get_me_without_token(self, client):
        resp = client.get("/api/auth/me")
        assert resp.status_code == 401

    def test_logout_invalidates_token(self, client, auth_user):
        token, _, _ = auth_user
        headers = {"Authorization": f"Bearer {token}"}

        # Token works before logout
        assert client.get("/api/auth/me", headers=headers).status_code == 200

        # Logout
        resp = client.post("/api/auth/logout", headers=headers)
        assert resp.status_code == 200
        assert resp.json()["ok"] is True

        # Token should be invalid now
        resp = client.get("/api/auth/me", headers=headers)
        assert resp.status_code == 401


# ---------------------------------------------------------------------------
# 3. Password reset (full coverage in test_reset.py)
# ---------------------------------------------------------------------------

class TestPasswordReset:
    def test_request_reset_never_returns_the_token(self, client, auth_user):
        r = client.post("/api/auth/reset-request", json={"email": "test@example.com"})
        assert r.status_code == 200
        assert "token" not in r.json()

    def test_unknown_email_gets_the_same_answer(self, client, auth_user):
        known = client.post("/api/auth/reset-request", json={"email": "test@example.com"})
        unknown = client.post("/api/auth/reset-request", json={"email": "nobody@example.com"})
        assert known.status_code == unknown.status_code == 200
        assert known.json() == unknown.json()

    def test_reset_with_valid_token_changes_password(self, client, auth_user):
        import re
        from studysearch import mailer
        client.post("/api/auth/reset-request", json={"email": "test@example.com"})
        token = re.search(r"reset=([\w-]+)", str(mailer.OUTBOX[-1].get_content())).group(1)
        assert client.post("/api/auth/reset", json={"token": token, "new_password": "newpassword456"}).json()["ok"] is True
        assert client.post("/api/auth/login", json={"email": "test@example.com", "password": "password123"}).status_code == 401
        assert client.post("/api/auth/login", json={"email": "test@example.com", "password": "newpassword456"}).status_code == 200

    def test_garbage_token_rejected(self, client, auth_user):
        r = client.post("/api/auth/reset", json={"token": "nope", "new_password": "newpassword456"})
        assert r.status_code == 400


# ---------------------------------------------------------------------------
# 4. Sessions
# ---------------------------------------------------------------------------

class TestSessions:
    def test_create_session(self, client, auth_header):
        resp = client.post("/api/sessions", json={"name": "Bio Notes"}, headers=auth_header)
        assert resp.status_code == 200
        data = resp.json()
        assert "session_id" in data
        assert data["name"] == "Bio Notes"
        assert "guest_key" not in data           # signed-in notebooks are owned by the account

    def test_get_session_returns_docs(self, client, session_with_doc, auth_header):
        sid, doc_id = session_with_doc
        resp = client.get(f"/api/sessions/{sid}", headers=auth_header)
        assert resp.status_code == 200
        data = resp.json()
        assert data["session_id"] == sid
        assert len(data["documents"]) == 1
        assert data["documents"][0]["filename"] == "biology_notes.txt"
        assert data["documents"][0]["chunks"] >= 1

    def test_get_nonexistent_session(self, client, auth_header):
        assert client.get("/api/sessions/nonexistent-id", headers=auth_header).status_code == 404
        assert client.get("/api/sessions/nonexistent-id").status_code == 401   # no credentials at all


# ---------------------------------------------------------------------------
# 5. Document upload
# ---------------------------------------------------------------------------

class TestDocumentUpload:
    def test_upload_txt_file(self, client, auth_user, auth_header):
        _, _, sid = auth_user
        content = b"This is a test document with enough words to be parsed as content for the study tool application."
        resp = upload(client, auth_header, sid, "notes.txt", content, "text/plain")
        assert resp.status_code == 200
        data = resp.json()
        assert "doc_id" in data
        assert data["filename"] == "notes.txt"
        assert data["chunks"] >= 1
        assert data["searchable"] is True

    def test_upload_creates_searchable_chunks(self, client, session_with_doc, auth_header):
        sid, _ = session_with_doc
        resp = client.post(f"/api/sessions/{sid}/search", json={"query": "photosynthesis"}, headers=auth_header)
        assert resp.status_code == 200
        results = resp.json()["results"]
        assert len(results) > 0
        assert "photosynthesis" in " ".join(r["text"].lower() for r in results)

    def test_upload_unsupported_format(self, client, auth_user, auth_header):
        _, _, sid = auth_user
        resp = upload(client, auth_header, sid, "image.jpg", b"fake-image-data", "image/jpeg")
        assert resp.status_code == 400
        assert "Unsupported" in resp.json()["detail"]

    def test_delete_document(self, client, session_with_doc, auth_header):
        sid, doc_id = session_with_doc
        resp = client.delete(f"/api/sessions/{sid}/documents/{doc_id}", headers=auth_header)
        assert resp.status_code == 200
        assert resp.json()["deleted"] is True
        resp = client.post(f"/api/sessions/{sid}/search", json={"query": "photosynthesis"}, headers=auth_header)
        assert resp.status_code == 400  # "No documents uploaded yet"


# ---------------------------------------------------------------------------
# 6. Search
# ---------------------------------------------------------------------------

class TestSearch:
    def test_search_returns_relevant_results(self, client, session_with_doc, auth_header):
        sid, _ = session_with_doc
        resp = client.post(f"/api/sessions/{sid}/search", json={"query": "chlorophyll light energy"}, headers=auth_header)
        assert resp.status_code == 200
        data = resp.json()
        assert data["query"] == "chlorophyll light energy"
        assert len(data["results"]) > 0
        for r in data["results"]:
            assert {"id", "text", "score", "highlighted", "location", "doc_name"} <= set(r)
            assert r["score"] > 0

    def test_search_with_no_docs_returns_400(self, client, auth_user, auth_header):
        _, _, sid = auth_user
        assert client.post(f"/api/sessions/{sid}/search", json={"query": "anything"}, headers=auth_header).status_code == 400

    def test_search_highlights_terms(self, client, session_with_doc, auth_header):
        sid, _ = session_with_doc
        results = client.post(f"/api/sessions/{sid}/search", json={"query": "glucose"}, headers=auth_header).json()["results"]
        assert "<mark>" in results[0]["highlighted"]

    def test_search_without_any_ai_key(self, client, session_with_doc, auth_header):
        sid, _ = session_with_doc
        assert studytool.provider() is None
        assert client.post(f"/api/sessions/{sid}/search", json={"query": "calvin cycle"}, headers=auth_header).status_code == 200

    def test_highlight_escapes_document_html(self, client, auth_user, auth_header):
        """Regression: uploaded text containing markup used to be returned unescaped inside `highlighted`."""
        _, _, sid = auth_user
        evil = b"Mitochondria produce ATP. <img src=x onerror=alert(1)> <script>alert(2)</script> Mitochondria again."
        assert upload(client, auth_header, sid, "evil.txt", evil, "text/plain").status_code == 200
        hl = client.post(f"/api/sessions/{sid}/search", json={"query": "mitochondria"}, headers=auth_header).json()["results"][0]["highlighted"]
        assert "<img" not in hl and "<script" not in hl
        assert "&lt;img" in hl and "<mark>" in hl


# ---------------------------------------------------------------------------
# 7. Community
# ---------------------------------------------------------------------------

class TestCommunity:
    def test_list_ap_classes(self, client):
        resp = client.get("/api/community/classes")
        assert resp.status_code == 200
        classes = resp.json()["classes"]
        assert len(classes) > 30
        assert "AP Biology" in classes
        assert "AP Calculus AB" in classes

    def test_create_post_requires_auth(self, client):
        resp = client.post("/api/community/posts", json={
            "ap_class": "AP Biology",
            "title": "Test Post",
            "body": "Some body text",
        })
        assert resp.status_code == 401

    def test_create_post(self, client, auth_header):
        resp = client.post("/api/community/posts", json={
            "ap_class": "AP Biology",
            "title": "Mitosis Study Guide",
            "body": "Here are my notes on mitosis...",
            "category": "study-guide",
        }, headers=auth_header)
        assert resp.status_code == 200
        assert "id" in resp.json()

    def test_create_post_invalid_class(self, client, auth_header):
        resp = client.post("/api/community/posts", json={
            "ap_class": "AP Underwater Basketweaving",
            "title": "Title",
            "body": "Body",
        }, headers=auth_header)
        assert resp.status_code == 400

    def test_list_posts(self, client, auth_header):
        # Create a post first
        client.post("/api/community/posts", json={
            "ap_class": "AP Chemistry",
            "title": "Moles and Stoichiometry",
            "body": "Study guide for unit 3",
            "category": "general",
        }, headers=auth_header)

        resp = client.get("/api/community/posts")
        assert resp.status_code == 200
        posts = resp.json()["posts"]
        assert len(posts) >= 1

    def test_list_posts_filter_by_class(self, client, auth_header):
        client.post("/api/community/posts", json={
            "ap_class": "AP Physics 1: Algebra-Based",
            "title": "Kinematics",
            "body": "Motion equations",
            "category": "notes",
        }, headers=auth_header)

        resp = client.get("/api/community/posts?ap_class=AP Physics 1: Algebra-Based")
        assert resp.status_code == 200
        for p in resp.json()["posts"]:
            assert p["ap_class"] == "AP Physics 1: Algebra-Based"

    def test_get_single_post_with_replies(self, client, auth_header):
        # Create post
        post_resp = client.post("/api/community/posts", json={
            "ap_class": "AP Biology",
            "title": "Genetics Help",
            "body": "Can someone explain Punnett squares?",
        }, headers=auth_header)
        post_id = post_resp.json()["id"]

        # Create reply
        client.post(f"/api/community/posts/{post_id}/replies", json={
            "body": "Sure! A Punnett square is a diagram used to predict genotypes.",
        }, headers=auth_header)

        # Get the post
        resp = client.get(f"/api/community/posts/{post_id}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["post"]["title"] == "Genetics Help"
        assert len(data["replies"]) == 1
        assert "Punnett square" in data["replies"][0]["body"]

    def test_create_reply(self, client, auth_header):
        # Create a post
        post_resp = client.post("/api/community/posts", json={
            "ap_class": "AP Biology",
            "title": "Question",
            "body": "What is DNA?",
        }, headers=auth_header)
        post_id = post_resp.json()["id"]

        resp = client.post(f"/api/community/posts/{post_id}/replies", json={
            "body": "DNA stands for deoxyribonucleic acid.",
        }, headers=auth_header)
        assert resp.status_code == 200
        assert "id" in resp.json()

    def test_create_reply_requires_auth(self, client, auth_header):
        post_resp = client.post("/api/community/posts", json={
            "ap_class": "AP Biology",
            "title": "Question",
            "body": "What is RNA?",
        }, headers=auth_header)
        post_id = post_resp.json()["id"]

        resp = client.post(f"/api/community/posts/{post_id}/replies", json={
            "body": "RNA stands for ribonucleic acid.",
        })
        assert resp.status_code == 401

    def test_upvote_toggle(self, client, auth_header):
        # Create post
        post_resp = client.post("/api/community/posts", json={
            "ap_class": "AP Biology",
            "title": "Upvote Test",
            "body": "Test body",
        }, headers=auth_header)
        post_id = post_resp.json()["id"]

        # First vote -- adds upvote
        resp = client.post(f"/api/community/posts/{post_id}/upvote", headers=auth_header)
        assert resp.status_code == 200
        assert resp.json()["voted"] is True
        assert resp.json()["upvotes"] == 1

        # Second vote -- removes upvote (toggle off)
        resp = client.post(f"/api/community/posts/{post_id}/upvote", headers=auth_header)
        assert resp.status_code == 200
        assert resp.json()["voted"] is False
        assert resp.json()["upvotes"] == 0

        # Third vote -- adds upvote again (re-vote)
        resp = client.post(f"/api/community/posts/{post_id}/upvote", headers=auth_header)
        assert resp.status_code == 200
        assert resp.json()["voted"] is True
        assert resp.json()["upvotes"] == 1

    def test_delete_own_post(self, client, auth_header):
        post_resp = client.post("/api/community/posts", json={
            "ap_class": "AP Biology",
            "title": "To Delete",
            "body": "This will be deleted",
        }, headers=auth_header)
        post_id = post_resp.json()["id"]

        resp = client.delete(f"/api/community/posts/{post_id}", headers=auth_header)
        assert resp.status_code == 200
        assert resp.json()["deleted"] is True

        # Post should no longer exist
        resp = client.get(f"/api/community/posts/{post_id}")
        assert resp.status_code == 404

    def test_delete_others_post_forbidden(self, client, auth_header):
        # Create post as first user
        post_resp = client.post("/api/community/posts", json={
            "ap_class": "AP Biology",
            "title": "Protected Post",
            "body": "Cannot delete this",
        }, headers=auth_header)
        post_id = post_resp.json()["id"]

        # Create a second user
        resp2 = client.post("/api/auth/signup", json={
            "username": "otheruser",
            "email": "other@example.com",
            "password": "password123",
        })
        other_header = {"Authorization": f"Bearer {resp2.json()['token']}"}

        # Try to delete as second user
        resp = client.delete(f"/api/community/posts/{post_id}", headers=other_header)
        assert resp.status_code == 403


# ---------------------------------------------------------------------------
# 8. Flashcards (provider fixture)
# ---------------------------------------------------------------------------

class TestFlashcards:
    def test_flashcards_returns_array(self, client, session_with_doc, auth_header):
        sid, _ = session_with_doc
        cards = json.dumps([
            {"front": "What is photosynthesis?", "back": "Converting sunlight into glucose.", "source": "S1"},
            {"front": "Where does it occur?", "back": "In the chloroplasts of plant cells.", "source": "S1"},
        ])
        llm.set_provider(llm.FixtureProvider(scripted=cards))
        resp = client.post(f"/api/sessions/{sid}/flashcards", json={"topic": "photosynthesis", "count": 2}, headers=auth_header)
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["flashcards"]) == 2 and data["set_id"]
        assert data["flashcards"][0]["source"]["doc_name"] == "biology_notes.txt"     # card keeps its supporting passage

    def test_flashcards_no_docs_returns_400(self, client, auth_user, auth_header):
        _, _, sid = auth_user
        llm.set_provider(llm.FixtureProvider())
        assert client.post(f"/api/sessions/{sid}/flashcards", json={"topic": "anything"}, headers=auth_header).status_code == 400

    def test_flashcards_no_api_key_returns_503(self, client, session_with_doc, auth_header):
        sid, _ = session_with_doc
        resp = client.post(f"/api/sessions/{sid}/flashcards", json={"topic": "photosynthesis"}, headers=auth_header)
        assert resp.status_code == 503
        assert "ANTHROPIC_API_KEY" in resp.json()["detail"]


# ---------------------------------------------------------------------------
# 9. Quiz (provider fixture; full loop in test_study.py)
# ---------------------------------------------------------------------------

class TestQuiz:
    def test_quiz_returns_questions(self, client, session_with_doc, auth_header):
        sid, _ = session_with_doc
        quiz = json.dumps([
            {"question": "What is the main pigment in photosynthesis?", "options": ["Chlorophyll", "Carotene", "Xanthophyll", "Melanin"],
             "correct": 0, "explanation": "Chlorophyll absorbs light energy.", "source": "S1"},
            {"question": "What gas is released during photosynthesis?", "options": ["Carbon dioxide", "Nitrogen", "Oxygen", "Hydrogen"],
             "correct": 2, "explanation": "Oxygen is released when water is split.", "source": "S1"},
        ])
        llm.set_provider(llm.FixtureProvider(scripted=quiz))
        resp = client.post(f"/api/sessions/{sid}/quiz", json={"topic": "photosynthesis", "count": 2}, headers=auth_header)
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["questions"]) == 2 and data["quiz_id"]
        q = data["questions"][0]
        assert {"question", "options", "correct", "explanation", "source"} <= set(q)
        assert q["options"][q["correct"]] in ("Chlorophyll", "Oxygen")                  # shuffling keeps the key consistent

    def test_quiz_no_docs_returns_400(self, client, auth_user, auth_header):
        _, _, sid = auth_user
        llm.set_provider(llm.FixtureProvider())
        assert client.post(f"/api/sessions/{sid}/quiz", json={"topic": "anything"}, headers=auth_header).status_code == 400

    def test_quiz_no_api_key_returns_503(self, client, session_with_doc, auth_header):
        sid, _ = session_with_doc
        assert client.post(f"/api/sessions/{sid}/quiz", json={"topic": "photosynthesis"}, headers=auth_header).status_code == 503


# ---------------------------------------------------------------------------
# 10. Progress
# ---------------------------------------------------------------------------

class TestProgress:
    def test_log_activity(self, client, auth_user, auth_header):
        _, _, sid = auth_user
        resp = client.post(f"/api/sessions/{sid}/progress", json={"activity_type": "search", "topic": "photosynthesis"}, headers=auth_header)
        assert resp.status_code == 200 and "id" in resp.json()

    def test_log_quiz_score(self, client, auth_user, auth_header):
        _, _, sid = auth_user
        resp = client.post(f"/api/sessions/{sid}/progress", json={"activity_type": "quiz", "topic": "biology", "score": 4, "total": 5}, headers=auth_header)
        assert resp.status_code == 200

    def test_get_progress_stats(self, client, auth_user, auth_header):
        _, _, sid = auth_user
        for body in ({"activity_type": "search", "topic": "cell division"},
                     {"activity_type": "quiz", "topic": "genetics", "score": 3, "total": 5},
                     {"activity_type": "flashcard", "topic": "proteins"},
                     {"activity_type": "flashcards", "topic": "proteins"}):     # both spellings count (the UI used the plural)
            client.post(f"/api/sessions/{sid}/progress", json=body, headers=auth_header)
        data = client.get(f"/api/sessions/{sid}/progress", headers=auth_header).json()
        stats = data["stats"]
        assert stats["total_searches"] == 1 and stats["total_quizzes"] == 1 and stats["total_flashcards"] == 2
        assert stats["avg_quiz_score"] == 60.0
        assert "streak_days" in stats

    def test_progress_requires_auth(self, client, auth_user):
        _, _, sid = auth_user
        assert client.post(f"/api/sessions/{sid}/progress", json={"activity_type": "search"}).status_code == 401
        assert client.get(f"/api/sessions/{sid}/progress").status_code == 401


# ---------------------------------------------------------------------------
# 11. Sharing (access rules in test_access.py)
# ---------------------------------------------------------------------------

class TestSharing:
    def test_create_share_link(self, client, auth_user, auth_header):
        _, _, sid = auth_user
        data = client.post(f"/api/sessions/{sid}/share", headers=auth_header).json()
        assert data["share_url"].startswith("/shared/") and data["token"]

    def test_access_shared_session(self, client, session_with_doc, auth_header):
        sid, _ = session_with_doc
        token = client.post(f"/api/sessions/{sid}/share", headers=auth_header).json()["token"]
        data = client.get(f"/api/shared/{token}").json()         # no credentials needed
        assert data["session_name"] and len(data["documents"]) >= 1
        assert data["shared_by"] == "testuser" and data["read_only"] is True

    def test_access_invalid_share_token(self, client):
        assert client.get("/api/shared/nonexistent-token").status_code == 404

    def test_share_requires_auth(self, client, auth_user):
        _, _, sid = auth_user
        assert client.post(f"/api/sessions/{sid}/share").status_code == 401

    def test_share_url_serves_a_page(self, client, auth_user, auth_header):
        _, _, sid = auth_user
        url = client.post(f"/api/sessions/{sid}/share", headers=auth_header).json()["share_url"]
        r = client.get(url)
        assert r.status_code == 200 and "text/html" in r.headers["content-type"]


# ---------------------------------------------------------------------------
# Explain endpoint (legacy shape, new pipeline; full coverage in test_rag.py)
# ---------------------------------------------------------------------------

class TestExplain:
    def test_explain_returns_answer(self, client, session_with_doc, auth_header):
        sid, _ = session_with_doc
        llm.set_provider(llm.FixtureProvider())
        resp = client.post(f"/api/sessions/{sid}/explain", json={"query": "What is photosynthesis?", "chunk_ids": ["ignored"]}, headers=auth_header)
        assert resp.status_code == 200
        data = resp.json()
        assert data["answer"] and data["conversation_id"] and isinstance(data["sources"], list)

    def test_explain_no_api_key(self, client, session_with_doc, auth_header):
        sid, _ = session_with_doc
        resp = client.post(f"/api/sessions/{sid}/explain", json={"query": "What is photosynthesis?", "chunk_ids": []}, headers=auth_header)
        assert resp.status_code == 503


# ---------------------------------------------------------------------------
# Conversations
# ---------------------------------------------------------------------------

class TestConversations:
    def test_list_conversations_empty(self, client, auth_user, auth_header):
        _, _, sid = auth_user
        resp = client.get(f"/api/sessions/{sid}/conversations", headers=auth_header)
        assert resp.status_code == 200 and resp.json() == []


# ---------------------------------------------------------------------------
# Suggestions
# ---------------------------------------------------------------------------

class TestSuggestions:
    def test_suggestions_with_no_docs(self, client, auth_user, auth_header):
        _, _, sid = auth_user
        resp = client.get(f"/api/sessions/{sid}/suggestions", headers=auth_header)
        assert resp.status_code == 200 and resp.json()["suggestions"] == []

    def test_suggestions_with_docs(self, client, auth_user, auth_header):
        _, _, sid = auth_user
        md = b"# Photosynthesis\nPlants convert light into sugar.\n\n# Cellular Respiration\nMitochondria release energy from glucose."
        upload(client, auth_header, sid, "bio.md", md)
        suggestions = client.get(f"/api/sessions/{sid}/suggestions", headers=auth_header).json()["suggestions"]
        assert suggestions and any("Photosynthesis" in s or "Cellular Respiration" in s for s in suggestions)


# ---------------------------------------------------------------------------
# Extra: User Profile
# ---------------------------------------------------------------------------

class TestProfile:
    def test_get_user_profile(self, client, auth_user):
        _, user_id, _ = auth_user
        resp = client.get(f"/api/users/{user_id}/profile")
        assert resp.status_code == 200
        data = resp.json()
        assert data["user"]["username"] == "testuser"
        assert "stats" in data
        assert "recent_posts" in data

    def test_update_bio(self, client, auth_user, auth_header):
        resp = client.put("/api/users/me/bio", json={"bio": "AP Bio student"}, headers=auth_header)
        assert resp.status_code == 200
        assert resp.json()["bio"] == "AP Bio student"

    def test_update_bio_requires_auth(self, client):
        resp = client.put("/api/users/me/bio", json={"bio": "No auth"})
        assert resp.status_code == 401

    def test_nonexistent_user_profile(self, client):
        resp = client.get("/api/users/fake-id-12345/profile")
        assert resp.status_code == 404
