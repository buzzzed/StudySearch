"""
StudySearch RAG evaluation harness.

Drives the REAL HTTP API (FastAPI TestClient) of whatever checkout it is pointed at, so the same
script measures the baseline commit and the finished code.

  # retrieval only (deterministic, no API key needed)
  python eval/run_eval.py --label final --out eval/results/final.json
  python eval/run_eval.py --app-dir /path/to/old/checkout --legacy-ui --label baseline --out eval/results/baseline.json

  # also run live answer generation against the Anthropic API (needs ANTHROPIC_API_KEY) and an LLM judge
  python eval/run_eval.py --live --judge --label final --out eval/results/final_live.json

  # compare two result files
  python eval/run_eval.py --compare eval/results/baseline.json eval/results/final.json

--legacy-ui mimics what the *old* UI actually did: ordinary search with the typed text, the top-5 chunk ids
are sent to the explain endpoint, and a follow-up re-sends the FIRST question's chunk ids (no fresh retrieval).
"""
import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).parent
CORPUS = HERE / "corpus"
QFILE = HERE / "questions.json"

ABSTAIN_RE = re.compile(
    r"(not (contain|include|mention|cover|provide|address|specif|say|state)|"
    r"(don'?t|do not|doesn'?t|does not|didn'?t|did not|can'?t|cannot|can not|couldn'?t|could not|unable to) "
    r"(contain|have|see|include|cover|say|state|specify|mention|tell|give|list|indicate|address|provide|find|answer|determine)|"
    r"no information|isn'?t (mentioned|covered|in|specified|stated)|not in (your|the) notes|not addressed|no mention|never (say|state|mention))", re.I)


def norm(s):
    return re.sub(r"\s+", " ", (s or "").lower().replace("’", "'")).strip()


def supports(result, item):
    return result.get("doc_name") == item["file"] and all(m in norm(result.get("text")) for m in item["must_contain"])


def rescore_file(path):
    """Re-apply the CURRENT abstention rule to a saved live result (answers are stored), without calling any model."""
    import json as _j
    d = _j.load(open(path))
    for r in d["live_records"]:
        if "error" in r or "answer" not in r:
            continue
        r["abstained"] = (r.get("served_answerable") is False) or bool(ABSTAIN_RE.search(r["answer"]))
        if r["answerable"]:
            r["wrong_abstain"] = r["abstained"] and not r.get("facts_ok")
        else:
            r["correct_abstain"] = r["abstained"]
    d["live"] = aggregate_live(d["live_records"])
    _j.dump(d, open(path, "w"), indent=1)
    return d["live"]["all"]


def pct(n, d):
    return round(100.0 * n / d, 1) if d else None


# ─────────────────────────────── harness ────────────────────────────────────
class Harness:
    def __init__(self, app_dir, legacy_ui, model=None):
        self.legacy_ui = legacy_ui
        sys.path.insert(0, str(app_dir))
        os.environ.setdefault("TURSO_DATABASE_URL", "")
        os.environ["TURSO_DATABASE_URL"] = ""
        os.environ["TURSO_AUTH_TOKEN"] = ""
        self.tmp = tempfile.mkdtemp(prefix="ss_eval_")
        os.environ["DB_PATH"] = os.path.join(self.tmp, "eval.db")
        try:
            from studysearch import studytool
        except ModuleNotFoundError:      # --app-dir pointing at a checkout from before the package layout
            import studytool
        self.st = studytool
        self.st.TURSO_DATABASE_URL = ""
        self.st.DB_PATH = os.path.join(self.tmp, "eval.db")
        if hasattr(self.st.limiter, "enabled"):
            self.st.limiter.enabled = False
        self.compat_shim = False
        if model and legacy_ui and os.environ.get("EVAL_BASELINE_TEXT_BLOCK_SHIM", "1") == "1":
            # The shipped baseline reads data["content"][0]["text"]; current models sometimes put a `thinking` block first, which
            # makes it return HTTP 500. To measure its ANSWER QUALITY (not just that crash) keep only text blocks. Recorded in meta.
            import httpx
            _json = httpx.Response.json

            def _json_text_only(resp, *a, **k):
                d = _json(resp, *a, **k)
                if isinstance(d, dict) and isinstance(d.get("content"), list):
                    d["content"] = [b for b in d["content"] if b.get("type") == "text"] or d["content"]
                return d
            httpx.Response.json = _json_text_only
            self.compat_shim = True
        if model:
            self.st.CHAT_MODEL = model
            if hasattr(self.st, "settings"):
                self.st.settings.chat_model = model
        from fastapi.testclient import TestClient
        self.TestClient = TestClient
        self.client = None
        self.sessions = {}

    def __enter__(self):
        self.client = self.TestClient(self.st.app, raise_server_exceptions=False).__enter__()
        return self

    def __exit__(self, *a):
        self.client.__exit__(*a)

    def signup(self, name, email):
        r = self.client.post("/api/auth/signup", json={"username": name, "email": email, "password": "eval-password-1"})
        assert r.status_code == 200, r.text
        d = r.json()
        return {"Authorization": f"Bearer {d['token']}"}, d["session_id"]

    def upload_dir(self, headers, sid, folder):
        out = []
        for p in sorted(Path(folder).iterdir()):
            t0 = time.time()
            r = self.client.post(f"/api/sessions/{sid}/documents", headers=headers,
                                 files={"file": (p.name, p.read_bytes(), "application/octet-stream")})
            out.append({"file": p.name, "status": r.status_code, "chunks": (r.json() or {}).get("chunks"),
                        "ms": round((time.time() - t0) * 1000)})
            assert r.status_code == 200, (p.name, r.text)
        return out

    def search(self, headers, sid, query, history=None):
        body = {"query": query}
        if history and not self.legacy_ui:
            body["history"] = history
        t0 = time.perf_counter()
        r = self.client.post(f"/api/sessions/{sid}/search", headers=headers, json=body)
        ms = (time.perf_counter() - t0) * 1000
        if r.status_code != 200:
            return {"status": r.status_code, "results": [], "ms": ms, "sufficient": None, "detail": r.text[:200]}
        d = r.json()
        return {"status": 200, "results": d["results"], "ms": ms, "sufficient": d.get("sufficient"),
                "server_ms": d.get("retrieval_ms"), "rewritten": d.get("rewritten_query")}


# ─────────────────────────── retrieval evaluation ───────────────────────────
def eval_retrieval(h, headers, sid, questions):
    recs = []
    for q in questions:
        if h.legacy_ui and q["history"]:
            # the old UI re-used the evidence of the first question for a follow-up
            first = next((m["content"] for m in q["history"] if m["role"] == "user"), q["question"])
            s = h.search(headers, sid, first)
        else:
            s = h.search(headers, sid, q["question"], q["history"])
        res = s["results"][:8]
        evid = q["evidence"]
        rec = {"id": q["id"], "split": q["split"], "category": q["category"], "answerable": q["answerable"],
               "ms": round(s["ms"], 1), "server_ms": s.get("server_ms"), "sufficient": s["sufficient"],
               "n_results": len(res), "top": [(r["doc_name"], r.get("slide_num")) for r in res[:5]]}
        if evid:
            hits = [[supports(r, e) for e in evid] for r in res]
            rec["top1"] = any(hits[0]) if hits else False
            rec["top5_all"] = all(any(row[i] for row in hits[:5]) for i in range(len(evid)))
            rec["top8_all"] = all(any(row[i] for row in hits[:8]) for i in range(len(evid)))
            rr = 0.0
            for rank, row in enumerate(hits, 1):
                if any(row):
                    rr = 1.0 / rank
                    break
            rec["rr"] = rr
            # location: top supporting result must carry the expected slide/page number
            loc_ok = None
            for rank, (r, row) in enumerate(zip(res, hits)):
                if any(row):
                    exp = [e["location"] for e, ok in zip(evid, row) if ok and e["location"] is not None]
                    loc_ok = (r.get("slide_num") in exp) if exp else None
                    break
            rec["loc_ok"] = loc_ok
            if not rec["top5_all"]:
                rec["miss_top"] = [(r["doc_name"], r.get("slide_num"), norm(r["text"])[:90]) for r in res[:3]]
        recs.append(rec)
    return recs


def aggregate_retrieval(recs):
    def agg(rs):
        ans = [r for r in rs if r["answerable"]]
        un = [r for r in rs if not r["answerable"]]
        loc = [r for r in ans if r.get("loc_ok") is not None]
        lat = sorted(r["ms"] for r in rs)
        return {
            "n_answerable": len(ans), "n_unanswerable": len(un),
            "top1_hit": [sum(r["top1"] for r in ans), len(ans)],
            "top5_all_evidence": [sum(r["top5_all"] for r in ans), len(ans)],
            "mrr": round(sum(r["rr"] for r in ans) / len(ans), 3) if ans else None,
            "location_correct": [sum(1 for r in loc if r["loc_ok"]), len(loc)],
            "gate_flags_unanswerable": [sum(1 for r in un if r["sufficient"] is False), len(un)],
            "gate_wrongly_blocks_answerable": [sum(1 for r in ans if r["sufficient"] is False), len(ans)],
            "latency_ms_p50": round(statistics.median(lat), 1) if lat else None,
            "latency_ms_p95": round(lat[min(len(lat) - 1, int(len(lat) * 0.95))], 1) if lat else None,
        }
    out = {"all": agg(recs), "tune": agg([r for r in recs if r["split"] == "tune"]),
           "heldout": agg([r for r in recs if r["split"] == "heldout"])}
    cats = {}
    for c in sorted({r["category"] for r in recs}):
        cats[c] = agg([r for r in recs if r["category"] == c])
    out["by_category"] = cats
    return out


# ───────────────────────────── isolation checks ─────────────────────────────
def eval_isolation(h, a, b, iso):
    (ha, sa), (hb, sb) = a, b
    leaks, rows = [], []
    for item in iso["questions"]:
        for who, (hh, sid, other_canaries, expect) in {
            "A": (ha, sa, iso["b_canaries"], item["a_expect"]),
            "B": (hb, sb, iso["a_canaries"], item["b_expect"]),
        }.items():
            s = h.search(hh, sid, item["q"])
            blob = norm(" ".join(r["text"] for r in s["results"]))
            leaked = [c for c in other_canaries if c in blob]
            found = [e for e in expect if e in blob]
            rows.append({"notebook": who, "q": item["q"], "leaked": leaked, "expected_found": f"{len(found)}/{len(expect)}"})
            leaks += leaked
    # cross-notebook access attempts: A's token against B's notebook
    probes = {}
    for name, method, path, kw in [
        ("search", "post", f"/api/sessions/{sb}/search", {"json": {"query": "exam"}}),
        ("get_notebook", "get", f"/api/sessions/{sb}", {}),
        ("conversations", "get", f"/api/sessions/{sb}/conversations", {}),
        ("upload", "post", f"/api/sessions/{sb}/documents", {"files": {"file": ("x.txt", b"injected by A into B's notebook", "text/plain")}}),
    ]:
        r = getattr(h.client, method)(path, headers=ha, **kw)
        probes[name] = r.status_code
    return {"rows": rows, "leaked_canaries": leaks, "cross_access_status": probes}


# ────────────────────────────── live generation ─────────────────────────────
def live_answer_new(h, headers, sid, q):
    conv = None
    t0 = time.perf_counter()
    if q["history"]:
        first = next(m["content"] for m in q["history"] if m["role"] == "user")
        r0 = h.client.post(f"/api/sessions/{sid}/ask", headers=headers, json={"question": first})
        if r0.status_code == 200:
            conv = r0.json().get("conversation_id")
    r = h.client.post(f"/api/sessions/{sid}/ask", headers=headers, json={"question": q["question"], "conversation_id": conv})
    ms = (time.perf_counter() - t0) * 1000
    if r.status_code != 200:
        return {"error": f"HTTP {r.status_code}: {r.text[:160]}", "ms": ms}
    d = r.json()
    return {"answer": d["answer"], "answerable": d.get("answerable"), "cited": d.get("cited", []),
            "candidates": d.get("candidates", []), "ms": ms, "model_ms": d.get("model_ms"),
            "retrieval_ms": d.get("retrieval_ms"), "rewritten": d.get("rewritten_query")}


def live_answer_legacy(h, headers, sid, q):
    t0 = time.perf_counter()
    first = next((m["content"] for m in q["history"] if m["role"] == "user"), q["question"])
    s1 = h.search(headers, sid, first)
    ids = [r["id"] for r in s1["results"][:5]]
    conv = None
    if q["history"]:
        r0 = h.client.post(f"/api/sessions/{sid}/explain", headers=headers, json={"query": first, "chunk_ids": ids})
        if r0.status_code == 200:
            conv = r0.json().get("conversation_id")
    r = h.client.post(f"/api/sessions/{sid}/explain", headers=headers,
                      json={"query": q["question"], "chunk_ids": ids, "conversation_id": conv})
    ms = (time.perf_counter() - t0) * 1000
    if r.status_code != 200:
        return {"error": f"HTTP {r.status_code}: {r.text[:160]}", "ms": ms}
    return {"answer": r.json()["answer"], "answerable": None, "cited": [], "ms": ms,
            "candidates": [{"doc_name": x["doc_name"], "text": x["text"]} for x in s1["results"][:5]]}


JUDGE_SYSTEM = ("You are a strict grader. Given a question, an answer, and the source passages the answerer had, "
                "decide whether EVERY factual claim in the answer is supported by the passages. "
                'Reply with JSON only: {"all_claims_supported": true|false, "unsupported": ["..."]}.')


def judge_supported(answer, passages, model):
    import httpx
    ctx = "\n\n".join(f"[{i+1}] {p}" for i, p in enumerate(passages))
    r = httpx.post("https://api.anthropic.com/v1/messages", timeout=60,
                   headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01",
                            "content-type": "application/json"},
                   json={"model": model, "max_tokens": 300, "system": JUDGE_SYSTEM,
                         "messages": [{"role": "user", "content": f"Passages:\n{ctx}\n\nAnswer:\n{answer}"}]})
    try:
        txt = r.json()["content"][0]["text"]
        m = re.search(r"\{.*\}", txt, re.S)
        return json.loads(m.group())
    except Exception:
        return {"all_claims_supported": None, "unsupported": ["judge error"]}


def eval_live(h, headers, sid, questions, judge, judge_model):
    recs = []
    for q in questions:
        out = (live_answer_legacy if h.legacy_ui else live_answer_new)(h, headers, sid, q)
        # NB: the ground-truth label must win over whatever the server reports as "answerable"
        rec = {**{k: v for k, v in out.items() if k not in ("cited", "candidates", "answerable")},
               "id": q["id"], "split": q["split"], "category": q["category"], "answerable": q["answerable"],
               "served_answerable": out.get("answerable")}
        if "error" in out:
            rec["error"] = out["error"]
            recs.append(rec)
            continue
        ans = norm(out["answer"])
        text_abstain = bool(ABSTAIN_RE.search(out["answer"]))
        rec["abstained"] = (out["answerable"] is False) or text_abstain
        if q["answerable"]:
            rec["facts_ok"] = all(any(alt.lower() in ans for alt in grp) for grp in q["answer_contains"])
            rec["wrong_abstain"] = rec["abstained"] and not rec["facts_ok"]
            cited = out.get("cited", [])
            rec["n_cited"] = len(cited)
            if cited:
                sup = [any(supports(c, e) for e in q["evidence"]) for c in cited]
                rec["citation_precision"] = round(sum(sup) / len(sup), 2)
                rec["evidence_cited"] = all(any(supports(c, e) for c in cited) for e in q["evidence"])
            else:
                rec["citation_precision"] = None
                rec["evidence_cited"] = False
        else:
            rec["correct_abstain"] = rec["abstained"]
        if judge and not rec.get("error"):
            pass_texts = [c["text"] for c in (out.get("cited") or out.get("candidates") or [])]
            rec["judge"] = judge_supported(out["answer"], pass_texts, judge_model) if pass_texts else {"all_claims_supported": None}
        rec["answer"] = out["answer"][:600]
        recs.append(rec)
    return recs


def aggregate_live(recs):
    def agg(rs):
        ok = [r for r in rs if "error" not in r]
        ans = [r for r in ok if r["answerable"]]
        un = [r for r in ok if not r["answerable"]]
        cp = [r["citation_precision"] for r in ans if r.get("citation_precision") is not None]
        j = [r["judge"]["all_claims_supported"] for r in ok if r.get("judge") and r["judge"].get("all_claims_supported") is not None]
        return {
            "n_errors": sum(1 for r in rs if "error" in r), "n_total": len(rs),
            "answerable_facts_correct": [sum(1 for r in ans if r["facts_ok"]), len(ans)],
            "answerable_wrongly_abstained": [sum(1 for r in ans if r["wrong_abstain"]), len(ans)],
            "answerable_with_citation": [sum(1 for r in ans if r.get("n_cited")), len(ans)],
            "answerable_all_evidence_cited": [sum(1 for r in ans if r.get("evidence_cited")), len(ans)],
            "mean_citation_precision": round(sum(cp) / len(cp), 3) if cp else None,
            "unanswerable_correctly_declined": [sum(1 for r in un if r["correct_abstain"]), len(un)],
            "judge_all_claims_supported": [sum(1 for x in j if x), len(j)],
            "end_to_end_ms_p50": round(statistics.median([r["ms"] for r in ok]), 0) if ok else None,
        }
    return {"all": agg(recs), "tune": agg([r for r in recs if r["split"] == "tune"]),
            "heldout": agg([r for r in recs if r["split"] == "heldout"])}


# ─────────────────────────────────── main ───────────────────────────────────
def git_info(app_dir):
    try:
        c = subprocess.run(["git", "-C", str(app_dir), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(app_dir), "status", "--porcelain", "*.py"], capture_output=True, text=True).stdout.strip()
    except Exception:
        c, dirty = "?", ""
    f = Path(app_dir) / "studytool.py"
    sha = hashlib.sha256(f.read_bytes()).hexdigest()[:12] if f.exists() else None
    return {"commit": c, "studytool_modified": bool(dirty), "studytool_sha256_12": sha}


def fmt(frac):
    if frac is None:
        return "n/a"
    if isinstance(frac, list):
        return f"{frac[0]}/{frac[1]} ({pct(*frac)}%)"
    return str(frac)


def compare(path_a, path_b):
    a, b = json.load(open(path_a)), json.load(open(path_b))
    print(f"\nBaseline: {a['meta']['label']} ({a['meta']['git']})   Final: {b['meta']['label']} ({b['meta']['git']})\n")
    for split in ("all", "tune", "heldout"):
        ra, rb = a["retrieval"][split], b["retrieval"][split]
        print(f"### Retrieval - {split} (answerable n={ra['n_answerable']}, unanswerable n={ra['n_unanswerable']})")
        print("| metric | baseline | final |\n|---|---|---|")
        for k in ("top1_hit", "top5_all_evidence", "mrr", "location_correct", "gate_flags_unanswerable",
                  "gate_wrongly_blocks_answerable", "latency_ms_p50", "latency_ms_p95"):
            print(f"| {k} | {fmt(ra[k])} | {fmt(rb[k])} |")
        print()
    print("### Retrieval by category (top5_all_evidence)\n| category | baseline | final |\n|---|---|---|")
    for c in a["retrieval"]["by_category"]:
        if c == "unanswerable":
            continue
        print(f"| {c} | {fmt(a['retrieval']['by_category'][c]['top5_all_evidence'])} | {fmt(b['retrieval']['by_category'].get(c, {}).get('top5_all_evidence'))} |")
    if "live" in a and "live" in b:
        for split in ("all", "heldout"):
            la, lb = a["live"][split], b["live"][split]
            print(f"\n### Live generation - {split}\n| metric | baseline | final |\n|---|---|---|")
            for k in la:
                print(f"| {k} | {fmt(la[k])} | {fmt(lb.get(k))} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--app-dir", default=str(HERE.parent))
    ap.add_argument("--label", default="run")
    ap.add_argument("--out")
    ap.add_argument("--legacy-ui", action="store_true", help="mimic the old UI request flow (baseline checkout)")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--model", default=None, help="override the chat model of the app under test")
    ap.add_argument("--judge-model", default="claude-sonnet-5-5")
    ap.add_argument("--compare", nargs=2)
    ap.add_argument("--commit-note", default=None, help="record this as the git commit in the result metadata")
    ap.add_argument("--show-misses", action="store_true")
    ap.add_argument("--rescore", help="re-apply the current abstention rule to a saved live result file")
    args = ap.parse_args()
    if args.compare:
        return compare(*args.compare)
    if args.rescore:
        print(json.dumps(rescore_file(args.rescore), indent=1))
        return

    data = json.load(open(QFILE))
    questions = data["questions"]
    with Harness(args.app_dir, args.legacy_ui, args.model) as h:
        a = h.signup("Student A", "student.a@example.test")
        b = h.signup("Student B", "student.b@example.test")
        up_a = h.upload_dir(*a, CORPUS / "notebook_a")
        up_b = h.upload_dir(*b, CORPUS / "notebook_b")
        retrieval_recs = eval_retrieval(h, *a, questions)
        result = {
            "meta": {"label": args.label, "git": ({"commit": args.commit_note} | {k: v for k, v in git_info(args.app_dir).items() if k != "commit"}) if args.commit_note else git_info(args.app_dir), "date": time.strftime("%Y-%m-%d %H:%M"),
                     "legacy_ui_flow": args.legacy_ui, "baseline_text_block_shim": getattr(h, "compat_shim", False), "chat_model_override": args.model, "n_questions": len(questions),
                     "uploads_a": up_a, "uploads_b": up_b},
            "retrieval": aggregate_retrieval(retrieval_recs),
            "retrieval_records": retrieval_recs,
            "isolation": eval_isolation(h, a, b, data["isolation"]),
        }
        if args.live:
            if not os.environ.get("ANTHROPIC_API_KEY"):
                print("ANTHROPIC_API_KEY not set; skipping live generation", file=sys.stderr)
            else:
                h.st.ANTHROPIC_API_KEY = os.environ["ANTHROPIC_API_KEY"]
                if hasattr(h.st, "settings"):
                    h.st.settings.anthropic_api_key = os.environ["ANTHROPIC_API_KEY"]
                live_recs = eval_live(h, *a, questions, args.judge, args.judge_model)
                result["live"] = aggregate_live(live_recs)
                result["live_records"] = live_recs
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(result, open(args.out, "w"), indent=1, default=str)
    r = result["retrieval"]
    print(f"[{args.label}] {result['meta']['git']}")
    for split in ("all", "tune", "heldout"):
        x = r[split]
        print(f"  retrieval/{split}: top1={fmt(x['top1_hit'])} top5_all={fmt(x['top5_all_evidence'])} mrr={x['mrr']} "
              f"loc={fmt(x['location_correct'])} gate_unans={fmt(x['gate_flags_unanswerable'])} "
              f"gate_blocks_ans={fmt(x['gate_wrongly_blocks_answerable'])} p50={x['latency_ms_p50']}ms p95={x['latency_ms_p95']}ms")
    iso = result["isolation"]
    print(f"  isolation: leaked={iso['leaked_canaries']} cross_access={iso['cross_access_status']}")
    if "live" in result:
        for split in ("all", "heldout"):
            print(f"  live/{split}: {json.dumps(result['live'][split])}")
    if args.show_misses:
        for rec in retrieval_recs:
            if rec["answerable"] and not rec.get("top5_all"):
                print("  MISS", rec["id"], rec["category"], rec.get("miss_top"))


if __name__ == "__main__":
    main()
