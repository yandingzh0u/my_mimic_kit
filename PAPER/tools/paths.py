"""Resolve historical paper paths without rewriting experiment records.

Historical experiment manifests, frozen sources and checkpoint metadata remain
unchanged. Only their current filesystem locations are translated here.
"""
import os
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE_RUN = "mira_backflip_2000_8192_seed0_20261128"
LEGACY_BASELINE_RUN = "mira_qfree_backflip_2000_8192_seed0_20261128"
RELOCATIONS = {
    "output/paper_benchmark": "output",
    "PAPER/experiments": "output",
    "output/paper_screenshots": "PAPER/artifacts/screenshots",
    "output/paper_rollouts": "PAPER/artifacts/rollouts",
    "output/paper_builds": "PAPER/build",
    "output/paper_cleanup": "PAPER/backups",
    "output/paper_screenshot_ppt_check": "PAPER/build/screenshot_ppt_check",
    "tools/paper_benchmark": "PAPER/tools/benchmark",
    "tools/paper_eval": "PAPER/tools/evaluation",
    "data/envs/paper_benchmark": "PAPER/configs/envs",
    "args/paper_benchmark": "PAPER/configs/args",
}


def run_roots() -> tuple[Path, ...]:
    """Search local runs first, then an override and the local archive link."""
    output = REPO_ROOT / "output"
    roots = [output]
    if configured := os.environ.get("MIRA_RUNS_DIR"):
        roots.append((REPO_ROOT / Path(configured).expanduser()).absolute())
    roots.append(output / "archive")
    return tuple(dict.fromkeys(roots))


def resolve_relocated_path(value: str | Path) -> Path:
    """Return the current absolute location of a recorded repository path."""
    path = Path(value).expanduser()
    if path.is_absolute():
        try:
            relative = path.relative_to(REPO_ROOT)
        except ValueError:
            return path
    else:
        relative = path
    for old, new in RELOCATIONS.items():
        try:
            suffix = relative.relative_to(old)
        except ValueError:
            continue
        relative = Path(new) / suffix
        break
    parts = relative.parts
    if len(parts) > 1 and parts[0] == "output" and parts[1] != "archive":
        name = parts[1]
        if name.startswith("dare_"):
            name = "mira_" + name[5:]
        if name in (LEGACY_BASELINE_RUN, BASELINE_RUN):
            names = (BASELINE_RUN, LEGACY_BASELINE_RUN)
        else:
            names = (name,)
        suffix = parts[2:]
        for root in run_roots():
            for candidate in names:
                path = root.joinpath(candidate, *suffix)
                if path.exists():
                    return path
        return REPO_ROOT.joinpath("output", names[0], *suffix)
    return REPO_ROOT / relative


def recorded_path(value: str | Path) -> str:
    """Use the same portable output path whether a run is local or archived."""
    path = (REPO_ROOT / Path(value)).absolute()
    for root in (*run_roots()[1:], REPO_ROOT / "output"):
        try:
            return (Path("output") / path.relative_to(root)).as_posix()
        except ValueError:
            pass
    try:
        return path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)
