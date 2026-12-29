"""manage.py: reindex (dry run, backup, per notebook), orphan listing, deliberate claiming."""
import glob
import sqlite3

import manage
from studysearch import studytool
from conftest import signup
from test_persistence import legacy, build_legacy_db, MAKEUP   # noqa: F401  (fixture reuse)


def test_status_and_dry_run_write_nothing(legacy, capsys):
    assert manage.main(["status"]) == 0
    out = capsys.readouterr().out
    assert "out of date   : 3" in out and "orphan books  : 1" in out
    before = sqlite3.connect(legacy).execute("SELECT id, text, idx_ver FROM chunks ORDER BY id").fetchall()
    assert manage.main(["reindex", "--dry-run"]) == 0
    assert "DRY RUN" in capsys.readouterr().out
    assert sqlite3.connect(legacy).execute("SELECT id, text, idx_ver FROM chunks ORDER BY id").fetchall() == before
    assert glob.glob(legacy + ".bak-*") == []                      # a dry run does not even make a backup


def test_reindex_makes_a_restorable_backup_first(legacy, capsys):
    assert manage.main(["reindex"]) == 0
    assert "backup:" in capsys.readouterr().out
    backups = glob.glob(legacy + ".bak-*")
    assert len(backups) == 1
    old = sqlite3.connect(backups[0]).execute("SELECT text FROM chunks WHERE id='c-mk'").fetchone()[0]
    assert old.startswith("[Slide 7]")                              # the backup is the pre-change state
    new = sqlite3.connect(legacy).execute("SELECT text, location, idx_ver FROM chunks WHERE id='c-mk'").fetchone()
    assert new == (MAKEUP, "Slide 7", studytool.INDEX_VERSION)
    assert manage.main(["reindex"]) == 0 and "Nothing to do" in capsys.readouterr().out


def test_reindex_single_notebook(legacy):
    assert manage.main(["reindex", "--notebook", "s-old"]) == 0
    c = sqlite3.connect(legacy)
    assert c.execute("SELECT idx_ver FROM chunks WHERE id='c-mk'").fetchone()[0] == studytool.INDEX_VERSION
    assert c.execute("SELECT idx_ver FROM chunks WHERE id='c-orph'").fetchone()[0] == 1


def test_claiming_is_explicit_and_refuses_owned_notebooks(legacy, client, capsys):
    capsys.readouterr()
    assert manage.main(["list-orphans"]) == 0 and "s-orphan" in capsys.readouterr().out
    assert manage.main(["claim-notebook", "s-old", "old@example.com"]) == 2          # already owned
    assert manage.main(["claim-notebook", "s-orphan", "nobody@example.com"]) == 2     # unknown account
    assert sqlite3.connect(legacy).execute("SELECT user_id FROM sessions WHERE id='s-orphan'").fetchone()[0] is None
    assert manage.main(["claim-notebook", "s-orphan", "OLD@example.com"]) == 0
    r = client.post("/api/auth/login", json={"email": "old@example.com", "password": "old-password-1"}).json()
    assert client.get("/api/sessions/s-orphan", headers={"Authorization": f"Bearer {r['token']}"}).status_code == 200
