"""The study loop: quizzes (generate -> answer -> miss -> retry -> revisit source), flashcards, progress."""
import json

import pytest

from studysearch import llm
from conftest import signup, upload

NOTES = (b"Mitochondria produce most of the cell's ATP through oxidative phosphorylation. "
         b"Ribosomes translate messenger RNA into protein. The Golgi apparatus sorts and packages proteins.")


@pytest.fixture()
def nb(client):
    u = signup(client)
    upload(client, u["headers"], u["sid"], "cells.txt", NOTES, "text/plain")
    return u


def quiz_json(n=3):
    qs = [{"question": f"Question {i}?", "options": [f"right{i}", f"wrong{i}a", f"wrong{i}b", f"wrong{i}c"], "correct": 0,
           "explanation": f"because {i}", "source": "S1"} for i in range(n)]
    return json.dumps(qs)


def make_quiz(client, u, raw=None, count=3):
    llm.set_provider(llm.FixtureProvider(scripted=raw or quiz_json(count)))
    r = client.post(f"/api/sessions/{u['sid']}/quiz", headers=u["headers"], json={"count": count})
    assert r.status_code == 200, r.text
    return r.json()


def answers_for(quiz, wrong_idx=()):
    out = []
    for i, q in enumerate(quiz["questions"]):
        out.append((q["correct"] + 1) % len(q["options"]) if i in wrong_idx else q["correct"])
    return out


def submit(client, u, qid, attempt, answers):
    return client.post(f"/api/sessions/{u['sid']}/quizzes/{qid}/attempts", headers=u["headers"], json={"attempt_id": attempt, "answers": answers})


def test_full_quiz_loop(client, nb):
    quiz = make_quiz(client, nb)
    qid = quiz["quiz_id"]
    r = submit(client, nb, qid, "attempt-0001", answers_for(quiz, wrong_idx={1})).json()
    assert (r["score"], r["total"], r["missed"], r["already_saved"]) == (2, 3, [1], False)
    assert r["results"][1]["is_correct"] is False and r["results"][1]["source"]["doc_name"] == "cells.txt"
    # reload: the saved result is still there
    saved = client.get(f"/api/sessions/{nb['sid']}/quizzes/{qid}", headers=nb["headers"]).json()
    assert saved["attempts"][0]["score"] == 2 and saved["attempts"][0]["answers"] == answers_for(quiz, {1})
    lst = client.get(f"/api/sessions/{nb['sid']}/quizzes", headers=nb["headers"]).json()["quizzes"]
    assert lst[0]["quiz_id"] == qid and lst[0]["attempts"][0]["score"] == 2
    # retry only the missed question, then pass it
    retry = client.post(f"/api/sessions/{nb['sid']}/quizzes/{qid}/retry-missed", headers=nb["headers"], json={"attempt_id": r["attempt_id"]}).json()
    assert len(retry["questions"]) == 1 and retry["questions"][0]["question"] == quiz["questions"][1]["question"] and retry["parent_id"] == qid
    r2 = submit(client, nb, retry["quiz_id"], "attempt-0002", answers_for(retry)).json()
    assert (r2["score"], r2["total"], r2["missed"]) == (1, 1, [])
    stats = client.get(f"/api/sessions/{nb['sid']}/progress", headers=nb["headers"]).json()["stats"]
    assert stats["total_quizzes"] == 2 and stats["avg_quiz_score"] == pytest.approx((2 / 3 + 1) / 2 * 100, abs=0.1)


def test_double_submit_is_counted_once(client, nb):
    quiz = make_quiz(client, nb)
    a = submit(client, nb, quiz["quiz_id"], "attempt-same", answers_for(quiz)).json()
    b = submit(client, nb, quiz["quiz_id"], "attempt-same", [None, None, None]).json()       # refresh/double-click, even with different data
    assert b["already_saved"] and b["attempt_id"] == a["attempt_id"] and b["score"] == 3
    assert client.get(f"/api/sessions/{nb['sid']}/progress", headers=nb["headers"]).json()["stats"]["total_quizzes"] == 1


def test_server_grades_not_the_client(client, nb):
    quiz = make_quiz(client, nb)
    r = submit(client, nb, quiz["quiz_id"], "attempt-grade", [None, None, None]).json()
    assert r["score"] == 0 and r["missed"] == [0, 1, 2]
    assert client.post(f"/api/sessions/{nb['sid']}/quizzes/{quiz['quiz_id']}/retry-missed", headers=nb["headers"], json={"attempt_id": r["attempt_id"]}).status_code == 200
    perfect = submit(client, nb, quiz["quiz_id"], "attempt-perfect", answers_for(quiz)).json()
    assert client.post(f"/api/sessions/{nb['sid']}/quizzes/{quiz['quiz_id']}/retry-missed", headers=nb["headers"], json={"attempt_id": perfect["attempt_id"]}).status_code == 400


def test_quizzes_are_private_to_their_owner(client, nb):
    quiz = make_quiz(client, nb)
    other = signup(client, "Eve", "eve@example.com")
    assert client.get(f"/api/sessions/{nb['sid']}/quizzes/{quiz['quiz_id']}", headers=other["headers"]).status_code == 404
    assert submit(client, {"sid": nb["sid"], "headers": other["headers"]}, quiz["quiz_id"], "attempt-evil", [0, 0, 0]).status_code == 404
    # ... and a quiz id cannot be used through another notebook of the same owner
    n2 = client.post("/api/sessions", json={"name": "n2"}, headers=nb["headers"]).json()["session_id"]
    assert client.get(f"/api/sessions/{n2}/quizzes/{quiz['quiz_id']}", headers=nb["headers"]).status_code == 404
    assert client.get(f"/api/sessions/{n2}/progress", headers=nb["headers"]).json()["stats"]["total_quizzes"] == 0


def test_malformed_ai_output_keeps_the_good_questions(client, nb):
    good = {"question": "Q good?", "options": ["a", "b", "c", "d"], "correct": 2, "explanation": "e", "source": "S1"}
    raw = "Here you go!\n```json\n[" + ",".join([
        json.dumps(good),
        json.dumps({"question": "no options", "correct": 0}),
        json.dumps({"question": "bad index", "options": ["a", "b"], "correct": 7}),
        json.dumps({"question": "dup options", "options": ["a", "A", "c", "d"], "correct": 0}),
        json.dumps({"question": "letter answer", "options": ["w", "x", "y", "z"], "correct": "B"}),
        '{"question": "truncated mid-ob',
    ]) + "\n"
    data = make_quiz(client, nb, raw=raw)
    qs = data["questions"]
    assert [q["question"] for q in qs] == ["Q good?", "letter answer"] or {q["question"] for q in qs} == {"Q good?", "letter answer"}
    for q in qs:
        assert 0 <= q["correct"] < len(q["options"])
    assert data["dropped"] >= 3
    assert {q["question"]: q["options"][q["correct"]] for q in qs} == {"Q good?": "c", "letter answer": "x"}


def test_unusable_ai_output_is_a_retryable_error_not_a_crash(client, nb):
    llm.set_provider(llm.FixtureProvider(scripted="Sorry, I cannot help with that."))
    r = client.post(f"/api/sessions/{nb['sid']}/quiz", headers=nb["headers"], json={"count": 3})
    assert r.status_code == 502 and "try again" in r.json()["detail"].lower()
    llm.set_provider(llm.FixtureProvider(scripted="[{\"question\": \"x\"}]"))
    assert client.post(f"/api/sessions/{nb['sid']}/flashcards", headers=nb["headers"], json={"count": 3}).status_code == 502


def test_flashcards_validate_and_complete_once(client, nb):
    raw = json.dumps([{"front": "Q1", "back": "A1", "source": "S1"}, {"front": "Q1", "back": "dup", "source": "S1"},
                      {"front": "", "back": "empty"}, "garbage", {"front": "Q2", "back": "A2", "source": "S9"}])
    llm.set_provider(llm.FixtureProvider(scripted=raw))
    d = client.post(f"/api/sessions/{nb['sid']}/flashcards", headers=nb["headers"], json={"count": 5}).json()
    assert [c["front"] for c in d["flashcards"]] == ["Q1", "Q2"] and d["dropped"] == 3
    assert d["flashcards"][1]["source"] is None                       # a made-up source id is dropped, not trusted
    for _ in range(2):
        r = client.post(f"/api/sessions/{nb['sid']}/flashcards/{d['set_id']}/complete", headers=nb["headers"])
        assert r.status_code == 200
    assert client.get(f"/api/sessions/{nb['sid']}/progress", headers=nb["headers"]).json()["stats"]["total_flashcards"] == 1


def test_topic_with_no_match_is_reported_not_silently_replaced(client, nb):
    llm.set_provider(llm.FixtureProvider(scripted=quiz_json()))
    r = client.post(f"/api/sessions/{nb['sid']}/quiz", headers=nb["headers"], json={"topic": "quantum chromodynamics", "count": 3})
    assert r.status_code == 400 and "Nothing in your notes" in r.json()["detail"]


def test_study_material_is_built_from_the_right_notebook(client, nb):
    other = signup(client, "Frank", "frank@example.com")
    upload(client, other["headers"], other["sid"], "secret.txt", b"The vault code is ZEBRA-CANARY-7731 and the safe is in room 12.", "text/plain")
    prov = llm.FixtureProvider(scripted=quiz_json())
    llm.set_provider(prov)
    client.post(f"/api/sessions/{nb['sid']}/quiz", headers=nb["headers"], json={"count": 3})
    assert "ZEBRA-CANARY-7731" not in json.dumps(prov.calls) and "Mitochondria" in json.dumps(prov.calls)
