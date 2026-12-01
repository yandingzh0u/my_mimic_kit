# MIRA paper

The manuscript, figures and paper tools live in this directory. The
[Backflip result](results/backflip.json) records the current MIRA baseline.
New runs write to `output/` at the repository root. Historical logs,
checkpoints, and source snapshots are stored in the experiment archive.
Run the commands below from the repository root.

| Location | Contents |
| --- | --- |
| `icra2027_paper.tex`, `mira.pdf` | Main manuscript and compiled paper |
| `experiments_mira.tex`, `appendix_mira.tex` | Experiment section and supplementary material |
| `figures/` | Current figures, editable PowerPoint sources, and simulator illustration assets |
| `generated/` | Measured data exports, provenance, and native LaTeX tables |
| `results/` | Compact results for the current implementation |
| `configs/envs/`, `configs/args/` | Paper-specific environment and training configurations |
| `tools/` | Data/figure generation, screenshot capture, benchmark and evaluation tools |
| `tests/` | Tests for paper evaluation and benchmark configurations |
| `artifacts/screenshots/` | Original Isaac Lab RGB screenshots and capture metadata |
| `artifacts/rollouts/` | Saved rollout poses and metadata |
| `build/` | Compilation logs and verification records |
| `backups/` | Archived obsolete files and the cleanup manifest |

See [FIGURE_GUIDE.md](FIGURE_GUIDE.md) for figure details and
[generated/README.md](generated/README.md) for data interpretation.

## PARC motion candidates

| Display name | Action | Run ID |
| --- | --- | --- |
| Turning Run | Run up onto a low platform, turn, and run down | `platform20` (PARC `platform_018`) |
| Jump Down | Jump from a raised platform and land on the lower surface | `drop_turn3329` (PARC `teaser_3329`) |

## Regenerate and compile

```bash
python PAPER/tools/build_mira_experiments.py
python PAPER/tools/build_mira_tracking_table.py
python PAPER/tools/build_mira_figures.py
python PAPER/tools/build_mira_supplement.py
python PAPER/tools/build_mira_pipeline_reference.py
python PAPER/tools/build_mira_screenshot_figure.py
cd PAPER
mkdir -p build/latex
/home/y/.local/bin/tectonic --only-cached --outdir build/latex icra2027_paper.tex
cp build/latex/icra2027_paper.pdf mira.pdf
```

Use the Isaac Lab Python environment for simulator capture, benchmark tools,
and evaluation tests. For example:

```bash
python PAPER/tools/benchmark/run_mira.py --help
python PAPER/tools/evaluation/evaluate_checkpoint.py --help
python -m pytest PAPER/tests/test_paper_eval_metrics.py PAPER/tests/test_paper_eval_artifacts.py
```

## Relocation and provenance

[relocation_manifest.json](relocation_manifest.json) records the earlier
paper cleanup. The manuscript tables describe their original runs. To
regenerate them, keep the evaluation traces in `PAPER/build/` and make the
historical training runs available through either of these locations:

- Set `MIRA_RUNS_DIR` to the directory containing the archived run
  directories. On the original machine this is
  `/home/y/my_project/MimicKit-archive-20261202/output`.
- Use the local `output/archive` symlink to that directory.

The paper tools look in local `output/` first. Older Backflip manifests
also resolve to `mira_backflip_2000_8192_seed0_20261128`. Historical records
retain their original paths and contents. To rerun a historical checkpoint that uses
an older model schema, use the source snapshot saved with that run. Large
artifacts and build outputs stay out of Git.
