"""Pour Water early-fill descriptive CPU report and paper-style curve figure on stored ACWM evaluation files
(design results/lab/design/20261208_ptc_other_datasets/design.md section 24, sha256 c0d199bc64840379; Lab 2026-12-09; Coder1).
CPU only (numpy + matplotlib); reads stored runs/ptc_other/pour/eval/{DINOWM_pour.npz, PTC_pour_s0_e26..e30.npz} without altering them.

Outputs (never overwritten):
  <out_dir>/early_fill_values.json, early_fill_tables.md
  <fig_stem>.png, <fig_stem>.pdf, <fig_stem>.json   (step 4..59 box-band water pixel curves + t_pour vertical lines for Real, Enc-Dec, DINO-WM, PT-C across InD, Low water, High water)
Usage:
  CUDA_VISIBLE_DEVICES= envs/dino_wm/bin/python -B results/ptc_other/early_fill/po_pour_early_fill.py \
    --eval_dir runs/ptc_other/pour/eval \
    --out results/ptc_other/early_fill/out \
    --fig_out results/ptc_other/early_fill/out/fig_pour_early_fill
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("DINO_WORK") or HERE.parents[2])
sys.path.insert(0, str(HERE))
import early_fill_core as EFC  # noqa: E402

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.top": True, "ytick.right": True,
    "legend.frameon": False, "savefig.dpi": 300, "pdf.fonttype": 42,
})

GROUPS = (("ind", "InD ($n{=}50$)"), ("low", "Low water ($n{=}26$)"), ("high", "High water ($n{=}24$)"))
KS = (26, 27, 28, 29, 30)
PALETTE = {"Real": "#111111", "Enc-Dec": "#555555", "DINO-WM": "#8a6d3b", "PT-C": "#1f6f78"}


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def fresh(p):
    p = Path(p)
    if p.exists():
        raise SystemExit(f"{p} exists: never overwritten")
    return p


def load_eval_dir(eval_dir):
    ev = Path(eval_dir)
    base_f = ev / "DINOWM_pour.npz"
    ptc_fs = [ev / f"PTC_pour_s0_e{k}.npz" for k in KS]
    for f in [base_f] + ptc_fs:
        if not f.exists():
            raise SystemExit(f"missing evaluation file: {f}")
    zb = np.load(base_f, allow_pickle=False)
    zps = [np.load(f, allow_pickle=False) for f in ptc_fs]
    # Verify episodes, real, and encdec agree across all 6 files (equal_nan=True for any unused steps 0..3)
    for g, _ in GROUPS:
        for z in zps:
            if not (np.array_equal(zb[f"episodes/{g}"], z[f"episodes/{g}"])
                    and np.array_equal(zb[f"px/band/real/{g}"], z[f"px/band/real/{g}"], equal_nan=True)
                    and np.array_equal(zb[f"px/band/encdec/{g}"], z[f"px/band/encdec/{g}"], equal_nan=True)):
                raise SystemExit(f"group {g}: episodes, real, or encdec differ across evaluation files")
    shas = {base_f.name: EFC.sha256(base_f), **{f.name: EFC.sha256(f) for f in ptc_fs}}
    return zb, zps, shas


def compute_all(zb, zps):
    out = {}
    for g, _ in GROUPS:
        real = np.asarray(zb[f"px/band/real/{g}"], np.float64)
        encdec = np.asarray(zb[f"px/band/encdec/{g}"], np.float64)
        dino = [np.asarray(zb[f"px/band/roll/{g}"], np.float64)]
        ptc = [np.asarray(z[f"px/band/roll/{g}"], np.float64) for z in zps]
        out[g] = EFC.analyze_group(real, encdec, {"DINO-WM": dino, "PT-C": ptc},
                                   require_usable_share=False, pairs=(("PT-C", "DINO-WM"),))
    return out


def fm(x, fmt="{:.3f}"):
    return "–" if x is None else fmt.format(x)


def render_markdown(res):
    L = [
        "# Pour Water 이른 채움 서술 확인 (설계 24절, 사후 서술)",
        "",
        "원본 판정(물 많음 rollout R̄ 가르지 못함)은 바뀌지 않는다. 아래는 저장된 `runs/ptc_other/pour/eval/` 의 상자 띠 물 pixel (model step 4–59) 로 계산한 서술 값이다.",
        "",
        "## V-early-read 및 Group 요약",
        "",
        "| Group | 전체 / 사용 (`t_pour(Real) >= 5`) / 제외 | Real 미도달 | Real `t_pour` 평균 / 중앙값 | `B_end` 평균 (px) | Enc-Dec `P_early` (px) | `|Δt(Enc-Dec)|` 중앙값 | V-early-read |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for g, glbl in (("ind", "InD"), ("low", "물 적음 (low)"), ("high", "물 많음 (high)")):
        r = res["groups"][g]
        ve = r["V_early_read"]
        L.append(
            f"| {glbl} | {r['episodes_total']} / {r['episodes_usable_t_real_ge_5']} / {r['episodes_excluded']} | "
            f"{r['Real_unreached']} | {fm(r['Real_t_pour_mean'], '{:.2f}')} / {fm(r['Real_t_pour_median'], '{:.1f}')} | "
            f"{fm(r['B_end_mean_px'], '{:.1f}')} | {fm(ve['EncDec_P_early_mean_px'], '{:.2f}')} | "
            f"{fm(ve['EncDec_abs_delta_t_median_steps'], '{:.1f}')} | {ve['passed']} |"
        )

    L += [
        "",
        "## 양 1: 붓기 전 상자 띠 물 pixel `P_early` 및 정규화 비 `r_early = P_early / B_end`",
        "",
        "| Group | 행 | `P_early` 평균 [95 % CI] (px) | `r_early` 평균 [95 % CI] |",
        "|---|---|---|---|",
    ]
    for g, glbl in (("ind", "InD"), ("low", "물 적음"), ("high", "물 많음")):
        rows = res["groups"][g]["rows"]
        for nm in ("Real", "Enc-Dec", "DINO-WM", "PT-C"):
            p = rows[nm]["P_early_ci95"]
            rc = rows[nm]["r_early_ci95"]
            L.append(
                f"| {glbl} | {nm} | {fm(p['value'], '{:.1f}')} [{fm(p['lo'], '{:.1f}')}, {fm(p['hi'], '{:.1f}')}] | "
                f"{fm(rc['value'])} [{fm(rc['lo'])}, {fm(rc['hi'])}] |"
            )

    L += [
        "",
        "### 짝 차이 `PT-C − DINO-WM` (episode 짝 bootstrap 10,000 회, 음수 = PT-C 가 덜 미리 참)",
        "",
        "| Group | `Δ_early` (px) [95 % CI] | `Δ_r` [95 % CI] |",
        "|---|---|---|",
    ]
    for g, glbl in (("ind", "InD"), ("low", "물 적음"), ("high", "물 많음")):
        c = res["groups"][g]["comparisons"]["PT-C vs DINO-WM"]
        dp, dr = c["Delta_early_px"], c["Delta_r"]
        L.append(
            f"| {glbl} | {fm(dp['value'], '{:.1f}')} [{fm(dp['lo'], '{:.1f}')}, {fm(dp['hi'], '{:.1f}')}] | "
            f"{fm(dr['value'])} [{fm(dr['lo'])}, {fm(dr['hi'])}] |"
        )

    L += [
        "",
        "## 양 2: 채움 시점 차 `Δt_pour = t_pour(X) − t_pour(Real)` 및 이른 채움 비 `S_early`",
        "",
        "| Group | 행 | 미도달 (평균) | `Δt_pour` 평균 / 중앙값 (step) | `S_early` (`<= -3` step) | 1 step 이상 먼저 (`< 0`) |",
        "|---|---|---|---|---|---|",
    ]
    for g, glbl in (("ind", "InD"), ("low", "물 적음"), ("high", "물 많음")):
        rows = res["groups"][g]["rows"]
        for nm in ("Real", "Enc-Dec", "DINO-WM", "PT-C"):
            tm = rows[nm]["timing"]
            L.append(
                f"| {glbl} | {nm} | {fm(tm['unreached_mean'], '{:.1f}')} | "
                f"{fm(tm['delta_t_mean'], '{:.2f}')} / {fm(tm['delta_t_median'], '{:.1f}')} | "
                f"{fm(tm['S_early_ge3'])} | {fm(tm['S_early_ge1'])} |"
            )
    return "\n".join(L) + "\n"


def draw_figure(groups_data):
    """3-panel time-series figure across InD, Low water, High water:
    x = model step k = 4..59; y = group-mean box-band water pixels (224x224);
    vertical lines at median t_pour(Real) (black dashed) and median t_pour of DINO-WM / PT-C."""
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.45), gridspec_kw={"wspace": 0.28})
    ks = np.arange(4, 60)
    styles = (
        ("Real",    "Real",    "#111111", "-",  1.15, 4),
        ("Enc-Dec", "Enc-Dec", "#666666", ":",  0.90, 3),
        ("DINO-WM", "DINO-WM", "#b8722c", "--", 1.05, 5),
        ("PT-C",    "PT-C",    "#1f6f78", "-",  1.10, 6),
    )
    sublabels = ("(a)", "(b)", "(c)")
    fig_rec = {}
    for idx, ((g, gtitle), ax) in enumerate(zip(GROUPS, axes)):
        gd = groups_data[g]
        t_real_med = gd["Real_t_pour_median"]
        # Shade pre-pour window [4, t_real_med]
        if t_real_med is not None:
            ax.axvspan(4.0, t_real_med, color="#ebebeb", lw=0, zorder=0)
            ax.axvline(t_real_med, color="#111111", lw=0.75, ls="--", zorder=2)
        # Also mark model median t_pour (Real_t_pour_median + delta_t_median gives approximate, or compute exact group median t_pour from mean curve / episodes)
        # Draw curves
        curves_g = {}
        for key, lbl, col, ls, lw, zo in styles:
            curve = gd["rows"][key]["mean_curve_steps_0_59"][4:60]
            curves_g[key] = curve
            ax.plot(ks, curve, color=col, ls=ls, lw=lw, zorder=zo, label=lbl if idx == 0 else None)
        # Horizontal dotted line at group-mean threshold theta
        ax.axhline(gd["theta_mean_px"], color="#888888", lw=0.55, ls=":", zorder=1)
        ax.set_xlim(4, 59)
        ymax = max(max(curves_g[k]) for k in curves_g) * 1.22
        ax.set_ylim(-50, max(ymax, 400.0))
        ax.set_xticks([4, 15, 30, 45, 59])
        ax.minorticks_off()
        ax.set_xlabel("Model step $k$")
        if idx == 0:
            ax.set_ylabel("Box-band water (px)")
            ax.legend(loc="center right", bbox_to_anchor=(0.98, 0.44), handlelength=1.7, borderpad=0.2, labelspacing=0.20, fontsize=6.2)
        if t_real_med is not None:
            ax.text(t_real_med + 1.1, ymax * 0.94, "$t_{\\mathrm{pour}}$", fontsize=6.3, color="#222222", ha="left", va="top")
        n_ep = gd["episodes_total"]
        tag = {"ind": f"InD ($n{{=}}{n_ep}$)", "low": f"Low ($n{{=}}{n_ep}$)", "high": f"High ($n{{=}}{n_ep}$)"}[g]
        ax.text(0.97, 0.22, tag, transform=ax.transAxes, ha="right", va="bottom", fontsize=6.4, color="#333333")
        ax.text(0.5, -0.28, sublabels[idx], transform=ax.transAxes, ha="center", va="top", fontsize=8)
        fig_rec[g] = {
            "steps": list(range(4, 60)),
            "Real_t_pour_median": t_real_med,
            "theta_mean_px": gd["theta_mean_px"],
            "mean_curves_steps_4_59": curves_g,
            "P_early_mean": {k: gd["rows"][k]["P_early_mean"] for k in ("Real", "Enc-Dec", "DINO-WM", "PT-C")},
            "r_early_mean": {k: gd["rows"][k]["r_early_mean"] for k in ("Real", "Enc-Dec", "DINO-WM", "PT-C")},
            "PT_C_vs_DINO_WM": gd["comparisons"]["PT-C vs DINO-WM"],
        }
    return fig, fig_rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eval_dir", default=str(ROOT / "runs" / "ptc_other" / "pour" / "eval"))
    ap.add_argument("--out", default=str(HERE / "out"))
    ap.add_argument("--fig_out", default="")
    a = ap.parse_args(argv)
    out_dir = Path(a.out)
    fig_stem = Path(a.fig_out) if a.fig_out else (out_dir / "fig_pour_early_fill")
    val_p = fresh(out_dir / "early_fill_values.json")
    md_p = fresh(out_dir / "early_fill_tables.md")
    png_p, pdf_p, fjs_p = (fresh(fig_stem.with_suffix(x)) for x in (".png", ".pdf", ".json"))

    zb, zps, input_shas = load_eval_dir(a.eval_dir)
    groups_data = compute_all(zb, zps)
    code_shas = {
        "po_pour_early_fill.py": EFC.sha256(__file__),
        "early_fill_core.py": EFC.sha256(EFC.__file__),
    }
    res = {
        "design": "results/lab/design/20261208_ptc_other_datasets/design.md section 24 (c0d199bc64840379)",
        "scope": "post-hoc descriptive check on stored ACWM Pour Water evaluation files; original verdict unchanged",
        "made_utc": utc(),
        "eval_dir": str(Path(a.eval_dir)),
        "inputs_sha256": input_shas,
        "code_sha256": code_shas,
        "groups": groups_data,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_stem.parent.mkdir(parents=True, exist_ok=True)
    val_p.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    md_p.write_text(render_markdown(res))

    fig, fig_rec = draw_figure(groups_data)
    fig.savefig(png_p, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    fjs_p.write_text(json.dumps({
        "figure": "fig_pour_early_fill",
        "design": res["design"],
        "made_utc": utc(),
        "png": str(png_p),
        "pdf": str(pdf_p),
        "values_json": str(val_p),
        "values_json_sha256": EFC.sha256(val_p),
        "inputs_sha256": input_shas,
        "code_sha256": code_shas,
        "panels": fig_rec,
    }, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {val_p}, {md_p}, {png_p}, {pdf_p}, {fjs_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
