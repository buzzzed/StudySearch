#!/usr/bin/env python3
"""Operator commands for a StudySearch database. Uses the same DB settings as the server (DB_PATH / TURSO_*).

  python manage.py status                         notebook, document and passage counts; how many passages are out of date
  python manage.py reindex --dry-run              show what a re-index would change (writes nothing)
  python manage.py reindex                        back up the database file, then re-index every out-of-date notebook
  python manage.py reindex --notebook <id>        one notebook only
  python manage.py list-orphans                   notebooks created before accounts existed (nobody can open them)
  python manage.py claim-notebook <id> <email>    deliberately give an orphaned notebook to an existing account

Re-indexing never loses text and keeps passage ids wherever a passage is not re-split, so saved citations stay valid.
The server also re-indexes a notebook lazily the first time it is searched; this command is for doing it up front.
"""
import argparse
import json
import shutil
import sqlite3
import sys
import time
from pathlib import Path

from studysearch import studytool as st


def _backup() -> str:
    if st.TURSO_DATABASE_URL:
        return "(remote Turso database: take a Turso branch/snapshot first, nothing was copied)"
    src = Path(st.DB_PATH)
    if not src.exists():
        return "(no database file yet)"
    dest = src.with_name(f"{src.name}.bak-{time.strftime('%Y%m%d-%H%M%S')}")
    s = sqlite3.connect(str(src)); d = sqlite3.connect(str(dest))
    try:
        s.backup(d)                       # consistent copy even if the server is running
    finally:
        d.close(); s.close()
    return str(dest)


def cmd_status(args) -> int:
    st.init_db()
    with st.db() as conn:
        n = lambda q: conn.execute(q).fetchone()["c"]
        print(f"database      : {'turso' if st.TURSO_DATABASE_URL else st.DB_PATH}")
        print(f"notebooks     : {n('SELECT COUNT(*) AS c FROM sessions')}")
        print(f"documents     : {n('SELECT COUNT(*) AS c FROM documents')}")
        print(f"passages      : {n('SELECT COUNT(*) AS c FROM chunks')}")
        print(f"out of date   : {conn.execute('SELECT COUNT(*) AS c FROM chunks WHERE idx_ver < ?', (st.INDEX_VERSION,)).fetchone()['c']}  (index version {st.INDEX_VERSION})")
        print(f"orphan books  : {n('SELECT COUNT(*) AS c FROM sessions WHERE user_id IS NULL AND guest_key_hash IS NULL')}")
    return 0


def cmd_reindex(args) -> int:
    st.init_db()
    with st.db() as conn:
        if args.notebook:
            ids = [args.notebook]
        else:
            ids = [r["session_id"] for r in conn.execute("SELECT DISTINCT session_id FROM chunks WHERE idx_ver < ?", (st.INDEX_VERSION,)).fetchall()]
        if not ids:
            print("Nothing to do: every passage is already at the current index version.")
            return 0
        if not args.dry_run:
            print("backup:", _backup())
        totals = {"documents": 0, "passages_before": 0, "passages_after": 0, "kept_ids": 0, "split": 0, "failed": []}
        for sid in ids:
            s = st.reindex_session(conn, sid, dry_run=args.dry_run)
            for k in totals:
                totals[k] = totals[k] + s[k] if k != "failed" else totals[k] + s[k]
            if s["documents"] or s["failed"]:
                print(f"  notebook {sid}: {s['documents']} document(s), {s['passages_before']} -> {s['passages_after']} passages, "
                      f"{s['kept_ids']} ids kept, {len(s['failed'])} failed")
        print(("DRY RUN (nothing written): " if args.dry_run else "Re-indexed: ") + json.dumps({k: v for k, v in totals.items() if k != "failed"}))
        if totals["failed"]:
            print("FAILED documents were left unchanged:", json.dumps(totals["failed"], indent=2))
            return 1
    return 0


def cmd_list_orphans(args) -> int:
    st.init_db()
    with st.db() as conn:
        rows = conn.execute(
            "SELECT s.id, s.name, s.created_at, (SELECT COUNT(*) FROM documents d WHERE d.session_id=s.id) AS docs "
            "FROM sessions s WHERE s.user_id IS NULL AND s.guest_key_hash IS NULL ORDER BY s.created_at").fetchall()
    if not rows:
        print("No orphaned notebooks.")
    for r in rows:
        print(f"{r['id']}  {time.strftime('%Y-%m-%d', time.localtime(r['created_at']))}  {r['docs']} doc(s)  {r['name']}")
    return 0


def cmd_claim(args) -> int:
    st.init_db()
    email = st.norm_email(args.email)
    with st.db() as conn:
        user = conn.execute("SELECT id, username FROM users WHERE email=?", (email,)).fetchone()
        if not user:
            print(f"No account with email {email}.", file=sys.stderr); return 2
        nb = conn.execute("SELECT id, name, user_id, guest_key_hash FROM sessions WHERE id=?", (args.notebook,)).fetchone()
        if not nb:
            print("No such notebook.", file=sys.stderr); return 2
        if nb["user_id"] or nb["guest_key_hash"]:
            print("That notebook already has an owner; refusing to reassign it.", file=sys.stderr); return 2
        conn.execute("UPDATE sessions SET user_id=? WHERE id=? AND user_id IS NULL AND guest_key_hash IS NULL", (user["id"], nb["id"]))
        conn.commit()
    print(f"Notebook '{nb['name']}' ({nb['id']}) now belongs to {user['username']} <{email}>.")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status").set_defaults(fn=cmd_status)
    r = sub.add_parser("reindex"); r.add_argument("--dry-run", action="store_true"); r.add_argument("--notebook"); r.set_defaults(fn=cmd_reindex)
    sub.add_parser("list-orphans").set_defaults(fn=cmd_list_orphans)
    c = sub.add_parser("claim-notebook"); c.add_argument("notebook"); c.add_argument("email"); c.set_defaults(fn=cmd_claim)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
