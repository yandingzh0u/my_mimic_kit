from pathlib import Path

from PAPER.tools import paths


def test_historical_run_access_and_portable_provenance(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    output = repo / "output"
    output.mkdir(parents=True)
    backup = tmp_path / "backup"
    override = tmp_path / "override"
    logical = Path("output/old_run/log.txt")
    for root in (backup, override):
        target = root / logical.relative_to("output")
        target.parent.mkdir(parents=True)
        target.write_text(root.name)
    (output / "archive").symlink_to(backup, target_is_directory=True)
    monkeypatch.setattr(paths, "REPO_ROOT", repo)
    monkeypatch.setenv("MIRA_RUNS_DIR", str(override))

    archived_log = paths.resolve_relocated_path(repo / logical)
    assert archived_log.read_text() == "override"
    assert paths.recorded_path(archived_log) == logical.as_posix()
    monkeypatch.delenv("MIRA_RUNS_DIR")
    assert paths.resolve_relocated_path(Path("PAPER/experiments/old_run/log.txt")).read_text() == "backup"

    local_log = repo / logical
    local_log.parent.mkdir()
    local_log.write_text("local")
    assert paths.resolve_relocated_path(logical).read_text() == "local"


def test_historical_baseline_name_resolves_to_canonical_run(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    canonical = tmp_path / "output" / paths.BASELINE_RUN / "model.pt"
    canonical.parent.mkdir(parents=True)
    canonical.touch()
    historical = tmp_path / "output" / paths.LEGACY_BASELINE_RUN / "model.pt"

    assert paths.resolve_relocated_path(historical) == canonical
