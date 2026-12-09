"""Paper Figure 6 v2: Pour Water early fill, the curves of results/ptc_other/early_fill/out/fig_pour_early_fill (passed, not changed) with the paper's names and colors
(Lab and Paper 2026-12-09; Coder2). CPU, numpy + matplotlib. Nothing is computed from the evaluation files: the curves, t_pour medians and theta come from the passed
v1 figure json (out/fig_pour_early_fill.json) and the group sizes from out/early_fill_values.json; both files are checked against SHA256SUMS_early_fill (sha256).
Changes against v1 (values unchanged): legend "PT-C" -> "Ours"; DINO-WM = the grey of figures 3, 4, 7 as a solid line; Ours = their teal; no orange; Enc-Dec = a
lighter, thinner dotted line, so it is not taken for DINO-WM. Real (black solid), the grey band, the t_pour vertical dashed line and the horizontal theta dotted line are as in v1.
Outputs <out>.png, <out>.pdf, <out>.json (never overwritten).
usage: python results/paper_figures/20261209_verified/fig6_pour_early_fill/fig6_pour_early_fill_v2.py --out results/paper_figures/20261209_verified/fig6_pour_early_fill/out/fig6_pour_early_fill_v2
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VERIFIED = HERE.parent
sys.path.insert(0, str(VERIFIED))
import figcommon as F  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

ROOT = F.ROOT
EF = ROOT / "results" / "ptc_other" / "early_fill"
SUMS = EF / "SHA256SUMS_early_fill"
V1_JSON = EF / "out" / "fig_pour_early_fill.json"
VALUES = EF / "out" / "early_fill_values.json"
GROUPS = ("ind", "low", "high")
# v1 key, legend name, color, linestyle, linewidth, zorder
STYLES = (
    ("Real", "Real", F.PALETTE["real"], "-", 1.15, 4),
    ("Enc-Dec", "Enc-Dec", "#a6a6a6", (0, (1.2, 1.6)), 0.80, 3),
    ("DINO-WM", "DINO-WM", F.PALETTE["dinowm"], "-", 1.05, 5),
    ("PT-C", "Ours", F.PALETTE["ptc"], "-", 1.10, 6),
)
# the sizes and fonts of v1 (po_pour_early_fill.py)
RC = {"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
      "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.8, "ytick.minor.width": 0.8}


def pinned(path):
    """the sha256 of a file listed in SHA256SUMS_early_fill (path relative to the early_fill folder)"""
    rel = str(Path(path).resolve().relative_to(EF))
    want = {l.split()[1]: l.split()[0] for l in open(SUMS) if l.strip()}
    got = F.sha256(path)
    if want.get(rel) != got:
        raise SystemExit(f"{path}: sha256 differs from {SUMS}")
    return got


def load():
    sha = {str(V1_JSON): pinned(V1_JSON), str(VALUES): pinned(VALUES)}
    J, V = json.load(open(V1_JSON)), json.load(open(VALUES))
    if J["values_json_sha256"] != sha[str(VALUES)]:
        raise SystemExit("the v1 figure json names a different early_fill_values.json")
    return J, V, sha


def draw(J, V):
    plt.rcParams.update(RC)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.45), gridspec_kw={"wspace": 0.28})
    ks = np.arange(4, 60)
    for idx, (g, ax) in enumerate(zip(GROUPS, axes)):
        P = J["panels"][g]
        t_med = P["Real_t_pour_median"]
        if t_med is not None:
            ax.axvspan(4.0, t_med, color="#ebebeb", lw=0, zorder=0)
            ax.axvline(t_med, color="#111111", lw=0.75, ls="--", zorder=2)
        for key, name, col, ls, lw, zo in STYLES:
            ax.plot(ks, P["mean_curves_steps_4_59"][key], color=col, ls=ls, lw=lw, zorder=zo, label=name if idx == 0 else None)
        ax.axhline(P["theta_mean_px"], color="#888888", lw=0.55, ls=":", zorder=1)
        ax.set_xlim(4, 59)
        ymax = max(max(P["mean_curves_steps_4_59"][k]) for k in P["mean_curves_steps_4_59"]) * 1.22
        ax.set_ylim(-50, max(ymax, 400.0))
        ax.set_xticks([4, 15, 30, 45, 59])
        ax.minorticks_off()
        ax.set_xlabel("Model step $k$")
        if idx == 0:
            ax.set_ylabel("Box-band water (px)")
            ax.legend(loc="center right", bbox_to_anchor=(0.98, 0.44), handlelength=1.7, borderpad=0.2, labelspacing=0.20, fontsize=6.2)
        if t_med is not None:
            ax.text(t_med + 1.1, ymax * 0.94, "$t_{\\mathrm{pour}}$", fontsize=6.3, color="#222222", ha="left", va="top")
        n_ep = V["groups"][g]["episodes_total"]
        tag = {"ind": f"InD ($n{{=}}{n_ep}$)", "low": f"Low ($n{{=}}{n_ep}$)", "high": f"High ($n{{=}}{n_ep}$)"}[g]
        ax.text(0.97, 0.22, tag, transform=ax.transAxes, ha="right", va="bottom", fontsize=6.4, color="#333333")
        ax.text(0.5, -0.28, ("(a)", "(b)", "(c)")[idx], transform=ax.transAxes, ha="center", va="top", fontsize=8)
    return fig


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output stem (no suffix)")
    a = ap.parse_args(argv)
    J, V, sha = load()
    fig = draw(J, V)
    rec = {"figure": "Pour Water early fill (v2: names and colors of the paper)", "script": str(Path(__file__).resolve()), "script_sha256": F.sha256(__file__),
           "figcommon_sha256": F.sha256(F.__file__), "inputs_sha256": sha, "v1_figure_values_json_sha256": J["values_json_sha256"],
           "legend_names": {k: n for k, n, *_ in STYLES}, "colors": {n: c for _, n, c, *_ in STYLES},
           "linestyles": {n: str(ls) for _, n, _c, ls, *_ in STYLES}, "linewidths": {n: lw for _, n, _c, _ls, lw, _z in STYLES},
           "panels": {g: {"steps": J["panels"][g]["steps"], "Real_t_pour_median": J["panels"][g]["Real_t_pour_median"], "theta_mean_px": J["panels"][g]["theta_mean_px"],
                          "n": V["groups"][g]["episodes_total"],
                          "mean_curves_steps_4_59": {n: J["panels"][g]["mean_curves_steps_4_59"][k] for k, n, *_ in STYLES}} for g in GROUPS}}
    F.save_figure(fig, a.out, rec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
