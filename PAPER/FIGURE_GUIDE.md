# MIRA manuscript figures

The compiled manuscript is [mira.pdf](mira.pdf). Tables use native LaTeX.

| Asset | Generation source | Contents |
| --- | --- | --- |
| `mira_teaser.pdf` | `tools/build_mira_teaser.py` | Four Isaac Lab frames with the seven-error and pose-precision summaries across five aligned motions. |
| `mira_pipeline_reference.pdf` | `tools/build_mira_pipeline_reference.py` and the editable `mira_pipeline_reference.pptx` | Synchronized observations, physical error groups, the effective forward form in Section IV, and the PPO reward. |
| `mira_reward_concept.pdf` | `tools/build_mira_reward_concept.py` | Illustrative reward curves along one normalized error direction. |
| `mira_main_sim_frames.pdf` | `tools/capture_mira_screenshots.py`, `tools/build_mira_main_frames.py` | Six seed-0 policies, captured in Isaac Lab at native 1600 × 950 resolution. Backflip spans two rows. |
| `mira_main_tracking_quality.pdf` | `tools/build_mira_main_tracking_figure.py` | Five-motion error tolerance curves and measured Soccer root speed and contact timing. |
| `mira_appendix_phase_errors.pdf`, `mira_main_ablation_intervals.pdf`, `mira_appendix_ablation_bars.pdf` | `tools/evaluation/plot_mira_phase_ablation.py` | Motion phase means and Backflip ablations on matched windows, used in the main text. |
| `mira_main_sensitivity.pdf` | `tools/evaluation/plot_mira_sensitivity.py` | Frozen discriminator responses on shared Backflip replay, with an offset-alignment check. |
| `mira_randomized_root_pushes.pdf` | `tools/evaluation/plot_mira_root_pushes.py` | Seven ERR reductions by push magnitude across four motions. |

Capture provenance for the six-motion filmstrip is in
[`mira_main_sim_frames_provenance.json`](results/mira_main_sim_frames_provenance.json).
Terrain top and face shading and edge outlines are renderer decorations.
In the Soccer plot, time strips show contact in at least half of the
replicas at each step; the support IoU table uses all replicas, feet,
and steps.

See [README.md](README.md) for compilation and
[generated/README.md](generated/README.md) for metric regeneration.
