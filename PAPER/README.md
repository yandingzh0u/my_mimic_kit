# MIRA paper

The manuscript, figures and paper tools live in this directory. The training
code uses the historical CMNN MIRA (schema 4): MixedELU, learned diagonal
normalization, and a learned zero-error score. The [Backflip result](results/backflip.json)
is a record of the later schema-30 experiment and its Loewner comparison.
New runs and restored historical runs are in `output/` at the repository root.
Run the commands below from the repository root.

| Location | Contents |
| --- | --- |
| `icra2027_paper.tex`, `mira.pdf` | Main manuscript and compiled paper |
| `experiments_mira.tex`, `appendix_mira.tex` | Experiment section and supplementary material |
| `figures/` | Current figures, editable PowerPoint sources, and simulator illustration assets |
| `generated/` | Measured data exports, provenance, and native LaTeX tables |
| `results/` | Compact results for recorded experiments |
| `configs/envs/`, `configs/args/` | Paper-specific environment and training configurations |
| `tools/` | Data/figure generation, screenshot capture, benchmark and evaluation tools |
| `tests/` | Tests for paper evaluation and benchmark configurations |
| `artifacts/screenshots/` | Original Isaac Lab RGB screenshots and capture metadata |
| `artifacts/rollouts/` | Saved rollout poses and metadata |
| `build/` | Compilation logs and verification records |
| `backups/` | Archived obsolete files and the cleanup manifest |

See [FIGURE_GUIDE.md](FIGURE_GUIDE.md) for figure details and
[generated/README.md](generated/README.md) for data interpretation.

## Current six-motion benchmark

| Display name | Action | Run ID |
| --- | --- | --- |
| Sofa Sit | Sit on the sofa and settle | `sofa003` |
| Box Carry | Lift, transport, and place the box | `carry_box` |
| Soccer | Run up and kick a dynamic ball | `soccer_cmu_10_02` |
| Backflip | Complete an airborne backward rotation | `backflip` |
| Turning Run | Run up onto a low platform, turn, and run down | `platform20` (PARC `platform_018`) |
| Jump Down | Jump from a raised platform and land on the lower surface | `drop_turn3329` (PARC `teaser_3329`) |

Section V reports tracking error, pose precision, and motion quality
for matched simulations, with Backflip ablations, replay diagnostics, and a GPU cost comparison.
The appendix provides RMSE/P90/P95, leave-one-motion-out and phase
analyses, full ablation data, and four-motion frozen-policy push tests.
[The precision report](results/mira_tracking_precision.json) records the
new metric values, definitions, and source hashes. Raw traces are under
`build/`.

## Regenerate and compile

```bash
python PAPER/tools/build_mira_supplement.py
python PAPER/tools/evaluation/build_appendix_nominal.py --table-only
python PAPER/tools/evaluation/build_mira_precision.py
python PAPER/tools/build_mira_main_frames.py
python PAPER/tools/build_mira_main_tracking_figure.py
python PAPER/tools/evaluation/plot_appendix_errors.py
python PAPER/tools/evaluation/plot_mira_phase_ablation.py
python PAPER/tools/evaluation/plot_mira_sensitivity.py --column --out PAPER/figures/mira_main_sensitivity.pdf
cd PAPER
mkdir -p build/latex
/home/y/.local/bin/tectonic --only-cached --outdir build/latex icra2027_paper.tex
cp build/latex/icra2027_paper.pdf mira.pdf
```

Use the Isaac Lab Python environment for simulator capture, benchmark tools,
and evaluation tests. For example:

```bash
python PAPER/tools/benchmark/run_mira.py --help
python PAPER/tools/benchmark/run_mira.py --motion soccer_cmu_10_02 --updates 3 --out-dir output/mira_soccer_smoke
python PAPER/tools/evaluation/evaluate_checkpoint.py --help
python PAPER/tools/evaluation/run_appendix_challenges.py
python PAPER/tools/evaluation/run_randomized_root_pushes.py --publish
python PAPER/tools/evaluation/plot_mira_root_pushes.py
python PAPER/tools/evaluation/benchmark_mira_constraints.py --out PAPER/results/mira_constraint_cost.json
python -m pytest PAPER/tests/test_paper_eval_metrics.py PAPER/tests/test_paper_eval_artifacts.py
```

To regenerate the Soccer offset traces, run `tools/evaluation/evaluate_interactions.py`
with task `soccer_cmu_10_02`, each of the four methods, and
`--ball-offset-grid --num-envs 8`. Use
`PAPER/build/appendix_soccer_offsets/<method>` as the destination. The
guide uses method `MIRA` with `--controller guide` and destination
`PAPER/build/appendix_soccer_offsets/guide`.

## Relocation and provenance

[relocation_manifest.json](relocation_manifest.json) records the earlier
paper cleanup. The manuscript tables describe their original runs. To
regenerate them, keep the evaluation traces in `PAPER/build/` and make the
historical training runs available in `output/` or through one of these locations:

- Set `MIRA_RUNS_DIR` to the directory containing the archived run
  directories. On the original machine this is
  `/home/y/my_project/MimicKit-archive-20261202/output`.
- Use the local `output/archive` symlink to that directory.

The paper tools look in local `output/` first. Older q-free Backflip manifests
also resolve to `mira_backflip_2000_8192_seed0_20261128`. Historical records
retain their original paths and contents. Evaluate schema-4 checkpoints with
the matching archived configs. To load a schema-30 checkpoint, use the source
snapshot saved with that run. Large artifacts and build outputs stay out of Git.
