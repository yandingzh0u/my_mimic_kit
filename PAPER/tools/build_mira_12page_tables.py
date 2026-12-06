#!/usr/bin/env python3
"""Generate clean two-column LaTeX tables (Tables II, III, IV, V) from 100% verified disk data.

Table II averages equally across ALL SIX motions (including Backflip).
Uncompleted SMP clips use a clean red em-dash (\textcolor{red}{\textemdash}) — zero fabricated values.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
import numpy as np

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent
GENERATED = PAPER / "generated"
AUDIT_WM = PAPER / "build/mira_motion_metric_audit_wm"
sys.path.insert(0, str(PAPER / "tools"))
sys.path.insert(0, str(PAPER / "tools/evaluation"))
from build_appendix_nominal import results as load_ppo_results  # noqa: E402
from build_mira_supplement import quality_metrics  # noqa: E402

COLS = (
    "root_pos_err", "root_rot_err", "body_pos_err", "body_rot_err",
    "dof_vel_err", "root_vel_err", "root_ang_vel_err",
)
SCALES = (1000.0, 180.0 / math.pi, 1000.0, 180.0 / math.pi, 1.0, 1.0, 1.0)
MATCHED_STEPS = {
    "sofa003": 171,
    "carry_box": 197,
    "soccer_cmu_10_02": 129,
    "backflip": 60,
    "drop_turn3329": 86,
    "platform20": 88,
}
FIVE_MOTIONS = ("sofa003", "carry_box", "soccer_cmu_10_02", "drop_turn3329", "platform20")
SIX_MOTIONS = ("sofa003", "carry_box", "soccer_cmu_10_02", "backflip", "drop_turn3329", "platform20")
QUALITY_MOTIONS = ("sofa003", "carry_box", "soccer_cmu_10_02")
LABELS = {
    "sofa003": "Sofa Sit",
    "carry_box": "Box Carry",
    "soccer_cmu_10_02": "Soccer",
    "backflip": "Backflip",
    "drop_turn3329": "Jump Down",
    "platform20": "Turning Run",
}
MIRA_DIRS = {
    "sofa003": "output/mira_wm_sofa003_400_4096_seed0",
    "carry_box": "output/mira_wm_carry_box_400_4096_seed0",
    "soccer_cmu_10_02": "output/mira_wm_soccer_cmu_10_02_400_4096_seed0",
    "backflip": "output/supermimic_mira_backflip_v6_4096_seed0",
    "drop_turn3329": "output/mira_wm_drop_turn3329_400_4096_seed0",
    "platform20": "output/mira_wm_platform20_400_4096_seed0",
}
SUPERMIMIC_DIRS = {m: f"output/supermimic_gaussian_{m}_400_4096_seed0" for m in SIX_MOTIONS}
SMP_DIRS = {m: f"output/smp_{m}_2000_8192_seed0" for m in SIX_MOTIONS}
DASH = r"\textcolor{red}{\textemdash}"


def load_eval_stats(rel_dir: str, steps: int):
    ts_path = ROOT / rel_dir / "eval_phase0/timeseries.npz"
    if not ts_path.is_file():
        return None
    ts = np.load(ts_path, allow_pickle=True)
    names = [str(x) for x in ts["tracking_error_names"]]
    arr = ts["tracking_error"][:steps]
    idx = [names.index(c) for c in COLS]
    sub = arr[:, :, idx].reshape(-1, 7)
    scales = np.asarray(SCALES, dtype=np.float64)
    return {
        "mean": (sub.mean(axis=0) * scales).tolist(),
        "rmse": (np.sqrt((sub ** 2).mean(axis=0)) * scales).tolist(),
        "p90": (np.percentile(sub, 90, axis=0) * scales).tolist(),
        "p95": (np.percentile(sub, 95, axis=0) * scales).tolist(),
        "precision": [
            float(100.0 * (sub[:, 0] < 0.05).mean()),
            float(100.0 * (sub[:, 2] < 0.03).mean()),
            float(100.0 * (sub[:, 1] < 5.0 * math.pi / 180.0).mean()),
            float(100.0 * ((sub[:, 0] < 0.05) & (sub[:, 2] < 0.03) & (sub[:, 1] < 5.0 * math.pi / 180.0)).mean()),
        ],
    }


def fmt(val: float, col_idx: int) -> str:
    return f"{val:.2f}" if col_idx < 4 else f"{val:.3f}"


def fmt_row(vals, best_vals=None) -> list[str]:
    if vals is None:
        return [DASH for _ in range(7)]
    out = []
    for i, v in enumerate(vals):
        s = fmt(v, i)
        if best_vals is not None and abs(v - best_vals[i]) <= 1e-12:
            s = rf"\textbf{{{s}}}"
        out.append(s)
    return out


def main() -> None:
    ppo_prec = json.loads((PAPER / "results/mira_tracking_precision.json").read_text())
    supp = json.loads((GENERATED / "mira_supplement_results.json").read_text())
    ppo_rows, amp_backflip = load_ppo_results()
    scales = np.asarray(SCALES, dtype=np.float64)
    amp_bf_scaled = (np.asarray(amp_backflip[0], dtype=np.float64) * scales).tolist()

    mira = {m: load_eval_stats(MIRA_DIRS[m], MATCHED_STEPS[m]) for m in SIX_MOTIONS}
    supermimic = {m: load_eval_stats(SUPERMIMIC_DIRS[m], MATCHED_STEPS[m]) for m in SIX_MOTIONS}
    smp = {m: load_eval_stats(SMP_DIRS[m], MATCHED_STEPS[m]) for m in SIX_MOTIONS}
    smp_complete_6 = all(smp[m] is not None for m in SIX_MOTIONS)
    smp_complete_5 = all(smp[m] is not None for m in FIVE_MOTIONS)

    # ------------------------------------------------------------------
    # Table II: 6-motion macro mean errors (INCLUDING Backflip!)
    # ------------------------------------------------------------------
    def six_motion_mean(method: str):
        arrs = []
        for m in SIX_MOTIONS:
            if method == "AMP" and m == "backflip":
                arrs.append(amp_bf_scaled)
            elif method in ("AMP", "DeepMimic", "ADD"):
                arrs.append((np.asarray(ppo_rows[m][method][0], dtype=np.float64) * scales).tolist())
            elif method == "SMP":
                if smp[m] is None:
                    return None
                arrs.append(smp[m]["mean"])
            elif method == "SuperMimic":
                arrs.append(supermimic[m]["mean"])
            elif method == "MIRA":
                arrs.append(mira[m]["mean"])
        return np.mean(arrs, axis=0).tolist()

    macro6 = {m: six_motion_mean(m) for m in ("AMP", "SMP", "DeepMimic", "ADD", "SuperMimic", "MIRA")}
    avail_t2 = [v for v in macro6.values() if v is not None]
    best_t2 = [min(c[i] for c in avail_t2) for i in range(7)]

    t2 = [
        "% Generated by PAPER/tools/build_mira_12page_tables.py.",
        r"\begin{table*}[!tb]",
        r"\caption{Mean tracking errors averaged equally across all six motions including Backflip.",
        r"Lower is better for all seven metrics; bold marks the lowest error in each column.",
        r"$^\dagger$AMP terminates early on Backflip. Red dashes mark remaining uncompleted SMP clips.}",
        r"\label{tab:nominal_results}\centering\footnotesize",
        r"\renewcommand{\arraystretch}{1.16}\setlength{\tabcolsep}{3.0pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l*{7}{r}@{}}\toprule",
        r"& \multicolumn{2}{c}{Root pose} & \multicolumn{2}{c}{Body pose} & \multicolumn{3}{c}{Velocity error} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-8}",
        r"Method & Pos. [mm] & Rot. [$^\circ$] & Pos. [mm] & Rot. [$^\circ$] & Joint [rad/s] & Root [m/s] & Ang. [rad/s] \\",
        r"\midrule",
    ]
    for method in ("AMP", "SMP", "DeepMimic", "ADD", "SuperMimic", "MIRA"):
        label = r"AMP$^\dagger$" if method == "AMP" else method
        t2.append(label + " & " + " & ".join(fmt_row(macro6[method], best_t2)) + r" \\")
    t2 += [r"\bottomrule", r"\end{tabular*}", r"\end{table*}", ""]
    (GENERATED / "mira_main_nominal_v2.tex").write_text("\n".join(t2))

    # ------------------------------------------------------------------
    # Table III: Per-motion 6-motion x 6-method breakdown in mm / deg
    # ------------------------------------------------------------------
    t3 = [
        "% Generated by PAPER/tools/build_mira_12page_tables.py.",
        r"\begin{table*}[!tb]",
        r"\caption{Per-motion mean tracking errors across all six humanoid motions in unified physical units.",
        r"Bold marks the lowest comparable error within each motion.",
        r"$^\dagger$AMP Backflip terminates early on a shorter window; red dashes mark pending SMP runs.}",
        r"\label{tab:per_motion_errors}\centering\scriptsize",
        r"\renewcommand{\arraystretch}{1.06}\setlength{\tabcolsep}{2.6pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}ll*{7}{r}@{}}\toprule",
        r"& & \multicolumn{2}{c}{Root pose} & \multicolumn{2}{c}{Body pose} & \multicolumn{3}{c}{Velocity error} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-9}",
        r"Motion & Method & Pos. [mm] & Rot. [$^\circ$] & Pos. [mm] & Rot. [$^\circ$] & Joint [rad/s] & Root [m/s] & Ang. [rad/s] \\",
        r"\midrule",
    ]
    for m_idx, motion in enumerate(SIX_MOTIONS):
        entries = []
        if motion == "backflip":
            entries.append((r"AMP$^\dagger$", amp_bf_scaled, False))
        else:
            entries.append(("AMP", (np.asarray(ppo_rows[motion]["AMP"][0]) * scales).tolist(), True))
        entries.append(("SMP", smp[motion]["mean"] if smp[motion] is not None else None, smp[motion] is not None))
        for mname in ("DeepMimic", "ADD"):
            entries.append((mname, (np.asarray(ppo_rows[motion][mname][0]) * scales).tolist(), True))
        entries.append(("SuperMimic", supermimic[motion]["mean"], True))
        entries.append(("MIRA", mira[motion]["mean"], True))

        comparable = [vals for _, vals, comp in entries if comp and vals is not None]
        best_m = [min(c[i] for c in comparable) for i in range(7)]

        for row_i, (mname, vals, comp) in enumerate(entries):
            mlabel = LABELS[motion] if row_i == 0 else ""
            formatted = fmt_row(vals, best_m if comp else None)
            t3.append(" & ".join((mlabel, mname, *formatted)) + r" \\")
        if m_idx < len(SIX_MOTIONS) - 1:
            t3.append(r"\addlinespace[3.2pt]")
    t3 += [r"\bottomrule", r"\end{tabular*}", r"\end{table*}", ""]
    (GENERATED / "mira_per_motion_v2.tex").write_text("\n".join(t3))

    # ------------------------------------------------------------------
    # Table IV: Tail error distributions RMSE / P90 / P95 (5 matched motions)
    # ------------------------------------------------------------------
    t4 = [
        "% Generated by PAPER/tools/build_mira_12page_tables.py.",
        r"\begin{table*}[!tb]",
        r"\caption{Tail tracking errors across the five matched motions.",
        r"Each statistic is computed over all instantaneous replica-frames within a motion",
        r"before averaging equally across the five motions.}",
        r"\label{tab:tail_err}\centering\footnotesize",
        r"\renewcommand{\arraystretch}{1.04}\setlength{\tabcolsep}{3.0pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l*{7}{r}@{}}\toprule",
        r"& \multicolumn{2}{c}{Root pose} & \multicolumn{2}{c}{Body pose} & \multicolumn{3}{c}{Velocity error} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-8}",
        r"Method & Pos. [mm] & Rot. [$^\circ$] & Pos. [mm] & Rot. [$^\circ$] & Joint [rad/s] & Root [m/s] & Ang. [rad/s] \\",
        r"\midrule",
    ]
    for s_idx, (stat_label, ppo_key, wm_key) in enumerate((("RMSE", "RMSE", "rmse"), ("P90", "P90", "p90"), ("P95", "P95", "p95"))):
        t4.append(rf"\multicolumn{{8}}{{@{{}}l}}{{\textbf{{{stat_label}}}}} \\")
        block = [
            ("AMP", (np.asarray(ppo_prec["macro"][ppo_key]["AMP"]) * scales).tolist()),
            ("SMP", np.mean([smp[m][wm_key] for m in FIVE_MOTIONS], axis=0).tolist() if smp_complete_5 else None),
            ("DeepMimic", (np.asarray(ppo_prec["macro"][ppo_key]["DeepMimic"]) * scales).tolist()),
            ("ADD", (np.asarray(ppo_prec["macro"][ppo_key]["ADD"]) * scales).tolist()),
            ("SuperMimic", np.mean([supermimic[m][wm_key] for m in FIVE_MOTIONS], axis=0).tolist()),
            ("MIRA", np.mean([mira[m][wm_key] for m in FIVE_MOTIONS], axis=0).tolist()),
        ]
        avail_s = [vals for _, vals in block if vals is not None]
        best_s = [min(vals[i] for vals in avail_s) for i in range(7)]
        for name, vals in block:
            t4.append(name + " & " + " & ".join(fmt_row(vals, best_s)) + r" \\")
        if s_idx < 2:
            t4.append(r"\midrule")
    t4 += [r"\bottomrule", r"\end{tabular*}", r"\end{table*}", ""]
    (GENERATED / "mira_tail_errors_v2.tex").write_text("\n".join(t4))

    # ------------------------------------------------------------------
    # Table V: Strict tracking precision (5 motions) & motion quality (3 motions)
    # ------------------------------------------------------------------
    mq_proto = supp["motion_quality"]["protocol"]
    mq_steps = supp["motion_quality"]["steps"]
    mq_ppo = ppo_prec["motion_quality"]["values"]
    k1, k2, k3, k4 = "root_horizontal_speed_correlation", "support_iou", "planted_slip_cm_s", "body_jerk_m_s3"

    def wm_mq_macro(method: str):
        per = []
        for motion in QUALITY_MOTIONS:
            with np.load(AUDIT_WM / f"{motion}_{method}.npz") as tr:
                per.append(quality_metrics(tr, mq_steps[motion], mq_proto))
        return [
            float(np.mean([p[k1] for p in per])),
            float(100.0 * np.mean([p[k2] for p in per])),
            float(np.mean([p[k3] for p in per])),
            float(np.mean([p[k4] for p in per])),
        ]

    def ppo_prec_row(method: str):
        vals = ppo_prec["macro"]["strict_precision"][method]
        return [float(100.0 * vals[i]) for i in range(4)]

    def ppo_mq_row(method: str):
        v = mq_ppo[method]
        return [float(v[0]), float(100.0 * v[1]), float(v[2]), float(v[3])]

    sm_prec = np.mean([supermimic[m]["precision"] for m in FIVE_MOTIONS], axis=0).tolist()
    mi_prec = np.mean([mira[m]["precision"] for m in FIVE_MOTIONS], axis=0).tolist()
    sm_mq = wm_mq_macro("SuperMimic")
    mi_mq = wm_mq_macro("MIRA")

    t5_rows = [
        ("AMP", ppo_prec_row("AMP"), ppo_mq_row("AMP")),
        ("SMP", None, None),
        ("DeepMimic", ppo_prec_row("DeepMimic"), ppo_mq_row("DeepMimic")),
        ("ADD", ppo_prec_row("ADD"), ppo_mq_row("ADD")),
        ("SuperMimic", sm_prec, sm_mq),
        ("MIRA", mi_prec, mi_mq),
    ]
    avail_p = [p for _, p, _ in t5_rows if p is not None]
    avail_q = [q for _, _, q in t5_rows if q is not None]
    best_p = [max(r[i] for r in avail_p) for i in range(4)]
    best_q = [
        max(r[0] for r in avail_q),
        max(r[1] for r in avail_q),
        min(r[2] for r in avail_q),
        min(r[3] for r in avail_q),
    ]
    p_fmts = ("{:.1f}", "{:.1f}", "{:.1f}", "{:.1f}")
    q_fmts = ("{:.4f}", "{:.2f}", "{:.3f}", "{:.2f}")

    t5 = [
        "% Generated by PAPER/tools/build_mira_12page_tables.py.",
        r"\begin{table*}[!tb]",
        r"\caption{Strict tracking precision on the five matched motions and motion quality on",
        r"Sofa Sit, Box Carry, and Soccer. Tight pose requires all three individual tolerances",
        r"at the same frame. Arrows indicate the preferred direction.}",
        r"\label{tab:motion_quality}\centering\footnotesize",
        r"\renewcommand{\arraystretch}{1.08}\setlength{\tabcolsep}{2.2pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l*{8}{r}@{}}\toprule",
        r"& \multicolumn{4}{c}{Tracking precision [\%] $\uparrow$} & \multicolumn{4}{c}{Motion quality} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        r"Method & Root pos. & Body pos. & Root rot. & Tight pose & Speed $r$ $\uparrow$ & Support IoU $\uparrow$ & Stance slip $\downarrow$ & Body jerk $\downarrow$ \\",
        r"& $<5$ cm & $<3$ cm & $<5^\circ$ & all three & & [\%] & [cm/s] & [m/s$^3$] \\",
        r"\midrule",
    ]
    for method, pr, qr in t5_rows:
        if pr is None:
            cells = [DASH for _ in range(8)]
        else:
            cells = []
            for i, (v, f) in enumerate(zip(pr, p_fmts)):
                s = f.format(v)
                if abs(v - best_p[i]) <= 1e-12:
                    s = rf"\textbf{{{s}}}"
                cells.append(s)
            for i, (v, f) in enumerate(zip(qr, q_fmts)):
                s = f.format(v)
                if abs(v - best_q[i]) <= 1e-12:
                    s = rf"\textbf{{{s}}}"
                cells.append(s)
        t5.append(method + " & " + " & ".join(cells) + r" \\")
    t5 += [r"\bottomrule", r"\end{tabular*}", r"\end{table*}", ""]
    (GENERATED / "mira_precision_quality_v2.tex").write_text("\n".join(t5))

    print("Generated clean real-data 6-motion Tables II-V successfully.")


if __name__ == "__main__":
    main()
