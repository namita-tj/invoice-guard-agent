"""
test_actor.py — Tests for actor.py

Pass criteria:
    1.  Dry run does not move files
    2.  Dry run returns action="dry_run"
    3.  Move creates correct folder structure
    4.  Move removes file from source
    5.  Move returns action="moved"
    6.  Collision handling appends timestamp, does not overwrite
    7.  Files already inside Organised/ are skipped
    8.  Result dict always has all required keys
    9.  PermissionError is caught and returned as action="error"
    10. Destination dir is created if it doesn't exist
"""

import json
from unittest.mock import patch

import pytest

from src.actor import act, summarise_actions, undo_last_run

# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture
def desktop(tmp_path, monkeypatch):
    organised = tmp_path / "Organised"
    monkeypatch.setattr("src.actor.ORGANISED_ROOT", organised)
    monkeypatch.setattr("src.actor.MOVES_LOG", tmp_path / "moves.log")  # ← add this
    return tmp_path, organised


@pytest.fixture
def pdf_file(desktop):
    """A sample PDF file sitting on the fake Desktop."""
    tmp_path, _ = desktop
    source = tmp_path / "resume.pdf"
    source.write_text("fake pdf content")
    return {
        "name": "resume.pdf",
        "path": str(source),
        "extension": ".pdf",
        "size_bytes": 100
    }


# ── Dry run tests ──────────────────────────────────────────────────────────────

class TestDryRun:

    def test_dry_run_does_not_move_file(self, desktop, pdf_file):
        source = pdf_file["path"]
        act(pdf_file, "Documents", dry_run=True)
        assert __import__("pathlib").Path(source).exists()

    def test_dry_run_returns_correct_action(self, desktop, pdf_file):
        result = act(pdf_file, "Documents", dry_run=True)
        assert result["action"] == "dry_run"

    def test_dry_run_result_has_all_keys(self, desktop, pdf_file):
        result = act(pdf_file, "Documents", dry_run=True)
        assert "name" in result
        assert "action" in result
        assert "source" in result
        assert "destination" in result
        assert "message" in result

    def test_dry_run_destination_path_is_correct(self, desktop, pdf_file):
        _, organised = desktop
        result = act(pdf_file, "Documents", dry_run=True)
        assert "Documents" in result["destination"]
        assert "resume.pdf" in result["destination"]


# ── Move tests ─────────────────────────────────────────────────────────────────

class TestMove:

    def test_move_removes_file_from_source(self, desktop, pdf_file):
        source_path = __import__("pathlib").Path(pdf_file["path"])
        act(pdf_file, "Documents", dry_run=False)
        assert not source_path.exists()

    def test_move_creates_file_at_destination(self, desktop, pdf_file):
        _, organised = desktop
        act(pdf_file, "Documents", dry_run=False)
        assert (organised / "Documents" / "resume.pdf").exists()

    def test_move_creates_category_folder(self, desktop, pdf_file):
        _, organised = desktop
        act(pdf_file, "Documents", dry_run=False)
        assert (organised / "Documents").is_dir()

    def test_move_returns_action_moved(self, desktop, pdf_file):
        result = act(pdf_file, "Documents", dry_run=False)
        assert result["action"] == "moved"

    def test_move_result_has_all_keys(self, desktop, pdf_file):
        result = act(pdf_file, "Documents", dry_run=False)
        assert "name" in result
        assert "action" in result
        assert "source" in result
        assert "destination" in result
        assert "message" in result

    def test_move_audit_includes_invoice_fields(self, desktop, pdf_file):
        tmp_path, _ = desktop
        invoice_fields = {
            "vendor": "Acme Corp",
            "invoice_id": "INV-42",
            "total_amount": 250.0,
            "vat_rate": 0.1,
            "due_date": "30/12/2026",
            "currency": "USD",
        }

        act(
            pdf_file,
            "Documents",
            dry_run=False,
            classification={"method": "llm", "invoice_fields": invoice_fields},
        )

        entry = json.loads((tmp_path / "moves.log").read_text(encoding="utf-8"))
        assert entry["invoice_fields"] == invoice_fields


# ── Collision handling ─────────────────────────────────────────────────────────

class TestCollisionHandling:

    def test_collision_does_not_overwrite_existing_file(self, desktop, pdf_file):
        _, organised = desktop
        dest_dir = organised / "Documents"
        dest_dir.mkdir(parents=True)
        existing = dest_dir / "resume.pdf"
        existing.write_text("original content")

        act(pdf_file, "Documents", dry_run=False)

        assert existing.read_text() == "original content"

    def test_collision_creates_timestamped_file(self, desktop, pdf_file):
        _, organised = desktop
        dest_dir = organised / "Documents"
        dest_dir.mkdir(parents=True)
        (dest_dir / "resume.pdf").write_text("original")

        result = act(pdf_file, "Documents", dry_run=False)

        # Destination should have a timestamp suffix
        assert result["destination"] != str(organised / "Documents" / "resume.pdf")
        assert "resume_" in result["destination"]
        assert result["action"] == "moved"

    def test_collision_both_files_exist_after_move(self, desktop, pdf_file):
        _, organised = desktop
        dest_dir = organised / "Documents"
        dest_dir.mkdir(parents=True)
        (dest_dir / "resume.pdf").write_text("original")

        act(pdf_file, "Documents", dry_run=False)

        files = list(dest_dir.iterdir())
        assert len(files) == 2


# ── Already organised ──────────────────────────────────────────────────────────

class TestAlreadyOrganised:

    def test_file_inside_organised_is_skipped(self, desktop, monkeypatch):
        tmp_path, organised = desktop
        # File is already inside Organised/
        already_there = organised / "Documents" / "resume.pdf"
        already_there.parent.mkdir(parents=True)
        already_there.write_text("content")

        file_obs = {
            "name": "resume.pdf",
            "path": str(already_there),
            "extension": ".pdf",
            "size_bytes": 100
        }

        result = act(file_obs, "Documents", dry_run=False)
        assert result["action"] == "skipped"
        assert already_there.exists()  # not moved


class TestUndo:

    def test_two_undos_restore_latest_then_previous_run(self, desktop, pdf_file):
        source = __import__("pathlib").Path(pdf_file["path"])
        act(pdf_file, "Documents", dry_run=False, run_id="first-run")

        second_source = source.parent / "other.pdf"
        second_source.write_text("second document")
        second_obs = {**pdf_file, "name": second_source.name, "path": str(second_source)}
        act(second_obs, "Documents", dry_run=False, run_id="second-run")

        latest_restored = undo_last_run()
        assert [entry["name"] for entry in latest_restored] == [second_source.name]
        assert not source.exists()
        assert second_source.read_text() == "second document"

        previous_restored = undo_last_run()
        assert [entry["name"] for entry in previous_restored] == [source.name]
        assert source.read_text() == "fake pdf content"

    def test_undo_restores_run_across_different_minutes(self, desktop, pdf_file):
        source = __import__("pathlib").Path(pdf_file["path"])
        second_source = source.parent / "other.pdf"
        second_source.write_text("second document")
        second_obs = {**pdf_file, "name": second_source.name, "path": str(second_source)}
        run_id = "run-across-minutes"

        act(pdf_file, "Documents", dry_run=False, run_id=run_id)
        act(second_obs, "Documents", dry_run=False, run_id=run_id)

        log_path = desktop[0] / "moves.log"
        entries = [json.loads(line) for line in log_path.read_text().splitlines()]
        entries[0]["timestamp"] = "2026-12-16T11:59:00+00:00"
        entries[1]["timestamp"] = "2026-12-16T12:00:00+00:00"
        log_path.write_text("\n".join(json.dumps(entry) for entry in entries) + "\n")

        restored = undo_last_run()

        assert source.read_text() == "fake pdf content"
        assert second_source.read_text() == "second document"
        assert {entry["name"] for entry in restored} == {source.name, second_source.name}
        assert all(entry["run_id"] == run_id for entry in entries)

    def test_undo_only_restores_latest_run_when_runs_share_minute(self, desktop, pdf_file):
        source = __import__("pathlib").Path(pdf_file["path"])
        first_run_id = "first-run"
        act(pdf_file, "Documents", dry_run=False, run_id=first_run_id)

        second_source = source.parent / "other.pdf"
        second_source.write_text("second document")
        second_obs = {**pdf_file, "name": second_source.name, "path": str(second_source)}
        second_run_id = "second-run"
        act(second_obs, "Documents", dry_run=False, run_id=second_run_id)

        log_path = desktop[0] / "moves.log"
        entries = [json.loads(line) for line in log_path.read_text().splitlines()]
        for entry in entries:
            entry["timestamp"] = "2026-12-16T11:59:00+00:00"
        log_path.write_text("\n".join(json.dumps(entry) for entry in entries) + "\n")

        restored = undo_last_run()
        organised = desktop[1] / "Documents"

        assert not source.exists()
        assert (organised / source.name).read_text() == "fake pdf content"
        assert second_source.read_text() == "second document"
        assert not (organised / second_source.name).exists()
        assert [entry["name"] for entry in restored] == [second_source.name]

    def test_undo_conflict_leaves_both_files_unchanged(self, desktop, pdf_file):
        source = __import__("pathlib").Path(pdf_file["path"])
        original_content = source.read_text()
        act(pdf_file, "Documents", dry_run=False)
        organised_copy = desktop[1] / "Documents" / source.name
        source.write_text("replacement file")

        restored = undo_last_run()

        assert source.exists()
        assert source.read_text() == "replacement file"
        assert organised_copy.exists()
        assert organised_copy.read_text() == original_content
        assert restored == []

    def test_undo_does_not_overwrite_existing_original_file(self, desktop, pdf_file, capsys):
        source = __import__("pathlib").Path(pdf_file["path"])
        original_content = source.read_text()
        act(pdf_file, "Documents", dry_run=False)
        source.write_text("replacement file")

        other_source = source.parent / "other.pdf"
        other_source.write_text("another document")
        other_obs = {**pdf_file, "name": other_source.name, "path": str(other_source)}
        act(other_obs, "Documents", dry_run=False)

        log_path = desktop[0] / "moves.log"
        entries = [json.loads(line) for line in log_path.read_text().splitlines()]
        assert all("run_id" not in entry for entry in entries)
        for entry in entries:
            entry["timestamp"] = "2026-12-16T11:59:00+00:00"
        log_path.write_text("\n".join(json.dumps(entry) for entry in entries) + "\n")

        restored = undo_last_run()

        assert source.read_text() == "replacement file"
        assert (desktop[1] / "Documents" / source.name).read_text() == original_content
        assert other_source.read_text() == "another document"
        assert [entry["name"] for entry in restored] == ["other.pdf"]

        audit = [json.loads(line) for line in log_path.read_text().splitlines()]
        assert not any(entry["action"] == "undone" and entry["name"] == source.name for entry in audit)
        assert any(entry["action"] == "undone" and entry["name"] == other_source.name for entry in audit)

        output = capsys.readouterr().out
        assert source.name in output
        assert str(source) in output
        assert str(desktop[1] / "Documents" / source.name) in output
        assert "Restored: 1  Not restored: 1" in output


# ── Error handling ─────────────────────────────────────────────────────────────

class TestErrorHandling:

    def test_permission_error_returns_error_action(self, desktop, pdf_file):
        with patch("shutil.move", side_effect=PermissionError("denied")):
            result = act(pdf_file, "Documents", dry_run=False)

        assert result["action"] == "error"
        assert "Permission" in result["message"]

    def test_unexpected_error_returns_error_action(self, desktop, pdf_file):
        with patch("shutil.move", side_effect=OSError("disk full")):
            result = act(pdf_file, "Documents", dry_run=False)

        assert result["action"] == "error"

    def test_error_does_not_raise_exception(self, desktop, pdf_file):
        with patch("shutil.move", side_effect=Exception("something broke")):
            # Should not raise — errors are caught and returned
            result = act(pdf_file, "Documents", dry_run=False)
        assert result["action"] == "error"


# ── summarise_actions ──────────────────────────────────────────────────────────

class TestSummariseActions:

    def test_summarise_does_not_crash_on_empty_log(self):
        summarise_actions([])  # should not raise

    def test_summarise_counts_correctly(self, capsys):
        log = [
            {"action": "moved"},
            {"action": "moved"},
            {"action": "dry_run"},
            {"action": "skipped"},
        ]
        summarise_actions(log)
        captured = capsys.readouterr()
        output = captured.out + captured.err
        assert "moved" in output
        assert "2" in output
