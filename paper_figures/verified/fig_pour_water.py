"""Paper figure 2 of 2026-12-09 verified results: ACWM-Phys Pour Water (box band, steps 50-59).
Values are read strictly from the sealed reading JSON results/lab/analysis/ptc_other_datasets/po_read_20261209T015658Z.json (sha8 80d40a6d).
Layout:
  (a) Retention R-bar of DINO-WM vs PT-C (seed 0) with Real = 1 reference line, for Both rollout (verdict) and one-step (narrative)
      across High water (judged, n=24) and Low water (secondary, n=26).
  (b) Paired difference D = R-bar(PT-C) - R-bar(DINO-WM) with 95 % bootstrap CI from the sealed JSON, plus +-0.10 and +-0.05 mark lines.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figcommon as F  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

SEALED = F.ROOT / "results" / "lab" / "analysis" / "ptc_other_datasets" / "po_read_20261209T015658Z.json"
SEALED_SHA8 = "80d40a6d"
POUR_KEY = "Pour Water (16, 따로 적는 줄)"
GROUPS = (("band high", "High water\n(judged)"), ("band low", "Low water\n(secondary)"))


def extract(J):
    pw = J[POUR_KEY]
    if not (pw["PTC_pass"] and pw["base_pass"]):
        raise SystemExit("Pour Water gate did not pass in sealed JSON")
    groups = {}
    for gkey, glabel in GROUPS:
        g = pw[gkey]
        groups[gkey] = {
            "label": glabel.replace("\n", " "),
            "V_read": float(g["V-read"]),
            "n_episodes": dict(g["n_episodes"]),
            "n_kept": int(g["n_kept"]),
            "mark": g["mark"],
            "rollout": {k: float(g["rollout"][k]) for k in ("Rbar_DINOWM", "Rbar_PTC", "D", "lo", "hi")},
            "one_step": {k: float(g["one_step"][k]) for k in ("Rbar_DINOWM", "Rbar_PTC", "D", "lo", "hi")},
        }
    return {
        "real_reference": 1.0,
        "PTC_n_pass": int(pw["PTC_n_pass"]),
        "base_pass": bool(pw["base_pass"]),
        "verdict_mark": pw["mark"],
        "groups": groups,
    }


def draw(data):
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(5.6, 2.35), gridspec_kw={"width_ratios": [1.25, 1.0], "wspace": 0.34})

    gx = np.arange(len(GROUPS))
    gkeys = [gk for gk, _ in GROUPS]
    glabels = [gl for _, gl in GROUPS]

    # Panel (a): Retention R-bar (Real = 1, rollout filled markers, one-step open markers)
    ax_a.axhline(1.0, color=F.PALETTE["real"], lw=0.9, ls="-", zorder=2, label="Real")
    ax_a.axhline(0.0, color=F.PALETTE["light_grid"], lw=0.5, ls=":", zorder=1)
    series_a = (
        ("rollout",  "Rbar_DINOWM", "DINO-WM (rollout)",  F.PALETTE["dinowm"], "s", True,  -0.21),
        ("rollout",  "Rbar_PTC",    "PT-C (rollout)",     F.PALETTE["ptc"],    "o", True,  -0.07),
        ("one_step", "Rbar_DINOWM", "DINO-WM (1-step)",   F.PALETTE["dinowm"], "s", False, +0.07),
        ("one_step", "Rbar_PTC",    "PT-C (1-step)",      F.PALETTE["ptc"],    "o", False, +0.21),
    )
    bar_w = 0.12
    for mode, rkey, lbl, col, mk, filled, dx in series_a:
        ys = [data["groups"][gk][mode][rkey] for gk in gkeys]
        if filled:
            ax_a.bar(gx + dx, ys, width=bar_w, color=col, alpha=0.82, edgecolor=col, lw=0.6, zorder=3, label=lbl)
        else:
            ax_a.bar(gx + dx, ys, width=bar_w, facecolor="white", edgecolor=col, lw=0.85, hatch="///", zorder=3, label=lbl)
    ax_a.set_xticks(gx)
    ax_a.set_xticklabels(glabels)
    ax_a.minorticks_off()
    ax_a.set_xlim(-0.48, 1.48)
    ax_a.set_ylim(-0.12, 1.38)
    ax_a.set_ylabel("Retention $\\bar{R}$ (steps 50-59)")
    ax_a.legend(loc="upper left", ncol=2, columnspacing=0.7, handlelength=1.3, handletextpad=0.4,
                borderpad=0.2, labelspacing=0.2, fontsize=6.0)
    ax_a.text(0.5, -0.28, "(a)", transform=ax_a.transAxes, ha="center", va="top", fontsize=8)

    # Panel (b): Paired difference D = R-bar(PT-C) - R-bar(DINO-WM) with 95% CI
    ax_b.axhspan(-0.05, 0.05, color=F.PALETTE["band"], lw=0, zorder=0)
    ax_b.axhline(0.0, color="#666666", lw=0.6, ls="-", zorder=1)
    ax_b.axhline(0.10, color="#666666", lw=0.6, ls="--", zorder=1)
    ax_b.axhline(-0.10, color="#666666", lw=0.6, ls="--", zorder=1)

    for mode, lbl, col, mk, filled, dx in (
        ("rollout",  "Rollout",  F.PALETTE["ptc"],    "o", True,  -0.10),
        ("one_step", "One-step", F.PALETTE["orange"], "^", False, +0.10),
    ):
        for i, gk in enumerate(gkeys):
            rec = data["groups"][gk][mode]
            xp = gx[i] + dx
            mfc = col if filled else "white"
            ax_b.plot([xp, xp], [rec["lo"], rec["hi"]], color=col, lw=0.85, zorder=3)
            ax_b.plot(xp, rec["D"], marker=mk, ms=3.8, mfc=mfc, mec=col, mew=0.75, ls="none", zorder=4,
                      label=lbl if i == 0 else None)

    ax_b.set_xticks(gx)
    ax_b.set_xticklabels(glabels)
    ax_b.minorticks_off()
    ax_b.set_xlim(-0.42, 1.42)
    ax_b.set_ylim(-0.24, 0.24)
    ax_b.set_ylabel("Difference $D$ (PT-C $-$ DINO-WM)")
    ax_b.legend(loc="lower right", handletextpad=0.3, borderpad=0.2, labelspacing=0.22, fontsize=6.5)
    ax_b.text(0.5, -0.28, "(b)", transform=ax_b.transAxes, ha="center", va="top", fontsize=8)

    return fig


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sealed", default=str(SEALED))
    ap.add_argument("--out", default=str(F.HERE / "out" / "fig_pour_water"))
    a = ap.parse_args(argv)
    J, src = F.load_sealed(a.sealed, SEALED_SHA8)
    data = extract(J)
    fig = draw(data)
    F.save_figure(fig, a.out, {"figure": "fig_pour_water", "sources": {"po_read": src}, "data": data})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
