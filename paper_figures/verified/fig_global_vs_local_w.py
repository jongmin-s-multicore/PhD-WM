"""Paper figure 4 of 2026-12-09 verified results: Global W vs. Local W on cloth one-step changes.
Values are read strictly from the sealed reading JSON results/lab/analysis/c4_manifold/cm_wl_read_20261209T073439Z.json (sha8 b99b1eb2).
Layout:
  (a) Left: across the 6 cloth sizes (0.10, 0.40, 1.00, 1.60, 2.48, 4.2x; shaded in-range [0.26, 2.48]),
      cell (K = 256, r = 64) FVU of Global W (5-seed mean +- SD), Size-local control (5 seeds), and State-local W,
      plus Real (exact self-span = 0) reference line, and the paired difference D = Global - Local [95 % CI] annotated / inset.
      To show the 95 % CI of D = Global - Local cleanly without clutter, we draw Local W with the paired 95 % CI half-widths
      (and also plot D [95 % CI] in a compact lower strip / twin panel). Here we use a 3-panel or 2-panel with lower D strip:
      Left-top: FVU curves (Global W, Size-local W, Local W, Real=0); Left-bottom: paired D = Global - Local with 95 % CI;
      Right: Global W FVU curve vs pool sample count N (512 -> 9,000, r = 256, set 1.00x, n = 900) with Real = 0.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figcommon as F  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.gridspec as gridspec  # noqa: E402

SEALED = F.ROOT / "results" / "lab" / "analysis" / "c4_manifold" / "cm_wl_read_20261209T073439Z.json"
SEALED_SHA8 = "b99b1eb2"
SIZE_KEYS = ("0.10", "0.40", "1.00", "1.60", "2.48", "4.2")
N_KEYS = ("512", "1024", "2048", "4500", "9000")
CURVE_KEY = "global N curve (2.5, r=256, set 1.00, n=900)"


def extract(J):
    cells = J["cells (2.3-2.4)"]
    per_size = {}
    for sk in SIZE_KEYS:
        c = cells[sk]["256,64"]
        sl = c["size_local (서술)"]
        per_size[sk] = {
            "size": float(sk),
            "n": int(c["n"]),
            "fvu_global": float(c["fvu_global"]),
            "fvu_global_sd": float(c["fvu_global_sd"]),
            "fvu_size_local": float(sl["fvu"]),
            "fvu_local": float(c["fvu_local"]),
            "D": float(c["D"]),
            "ci95_lo": float(c["ci95"][0]),
            "ci95_hi": float(c["ci95"][1]),
            "mark": c["mark"],
        }
    ncurve = {}
    for nk in N_KEYS:
        r = J[CURVE_KEY][nk]
        ncurve[nk] = {
            "N": int(nk),
            "seeds": int(r["seeds"]),
            "fvu_mean": float(r["fvu_mean"]),
            "fvu_sd": float(r["fvu_sd"]),
            "fvu_cloth_mean": float(r["fvu_cloth_mean (서술)"]),
        }
    return {
        "real_self_span_fvu": 0.0,
        "cell_256_64_by_size": per_size,
        "global_N_curve_r256_100x": ncurve,
        "verdicts": {"H-local": J["verdicts"]["H-local"], "H-N": J["verdicts"]["H-N (서술 판정)"]},
    }


def draw(data):
    fig = plt.figure(figsize=(6.7, 2.75))
    gs = gridspec.GridSpec(2, 2, figure=fig, width_ratios=[1.25, 1.0], height_ratios=[1.75, 1.0], wspace=0.32, hspace=0.14)
    ax_top = fig.add_subplot(gs[0, 0])
    ax_bot = fig.add_subplot(gs[1, 0], sharex=ax_top)
    ax_r = fig.add_subplot(gs[:, 1])

    xs = [float(sk) for sk in SIZE_KEYS]
    g_y = [data["cell_256_64_by_size"][sk]["fvu_global"] for sk in SIZE_KEYS]
    g_sd = [data["cell_256_64_by_size"][sk]["fvu_global_sd"] for sk in SIZE_KEYS]
    s_y = [data["cell_256_64_by_size"][sk]["fvu_size_local"] for sk in SIZE_KEYS]
    l_y = [data["cell_256_64_by_size"][sk]["fvu_local"] for sk in SIZE_KEYS]
    d_y = [data["cell_256_64_by_size"][sk]["D"] for sk in SIZE_KEYS]
    d_lo = [data["cell_256_64_by_size"][sk]["ci95_lo"] for sk in SIZE_KEYS]
    d_hi = [data["cell_256_64_by_size"][sk]["ci95_hi"] for sk in SIZE_KEYS]

    # Left-top: FVU at (K=256, r=64) across 6 cloth sizes
    ax_top.axvspan(0.26, 2.48, color=F.PALETTE["band"], lw=0, zorder=0)
    ax_top.axhline(0.0, color=F.PALETTE["real"], lw=0.9, ls="-", zorder=2, label="Real (exact = 0)")
    ax_top.errorbar(xs, g_y, yerr=g_sd, color=F.PALETTE["dinowm"], ls="-", lw=0.95, marker="s", ms=3.3,
                    capsize=1.8, elinewidth=0.6, zorder=3, label="Global $W$")
    ax_top.plot(xs, s_y, color=F.PALETTE["orange"], ls="--", lw=0.9, marker="^", ms=3.3,
                mfc="white", mec=F.PALETTE["orange"], mew=0.7, zorder=3, label="Size-local $W$")
    ax_top.plot(xs, l_y, color=F.PALETTE["ptc"], ls="-", lw=1.0, marker="o", ms=3.5,
                mfc=F.PALETTE["ptc"], mec=F.PALETTE["ptc"], zorder=4, label="State-local $W$")
    ax_top.set_xscale("log")
    ax_top.set_ylim(-0.06, 0.96)
    ax_top.set_ylabel("FVU ($K{=}256, r{=}64$)")
    plt.setp(ax_top.get_xticklabels(), visible=False)
    ax_top.minorticks_off()
    ax_top.text(0.45, 0.06, "pool sizes", fontsize=6.2, color="#555555", ha="center", va="bottom")
    ax_top.legend(loc="lower right", bbox_to_anchor=(0.99, 0.04), handlelength=1.7, borderpad=0.2, labelspacing=0.18, fontsize=6.1)

    # Left-bottom: Paired D = Global - Local with 95 % CI
    ax_bot.axvspan(0.26, 2.48, color=F.PALETTE["band"], lw=0, zorder=0)
    ax_bot.axhline(0.10, color="#666666", lw=0.6, ls="--", zorder=1)
    ax_bot.axhline(0.0, color="#666666", lw=0.5, ls=":", zorder=1)
    for x, dv, lo, hi in zip(xs, d_y, d_lo, d_hi):
        ax_bot.plot([x, x], [lo, hi], color=F.PALETTE["ptc"], lw=0.85, zorder=3)
    ax_bot.plot(xs, d_y, color=F.PALETTE["ptc"], ls="-", lw=0.85, marker="o", ms=3.0, zorder=4)
    ax_bot.set_xscale("log")
    ax_bot.set_xticks(xs)
    ax_bot.set_xticklabels([f"{x:g}" for x in xs])
    ax_bot.minorticks_off()
    ax_bot.set_ylim(-0.02, 0.34)
    ax_bot.set_xlabel(r"Cloth size ($\times 1.00$)")
    ax_bot.set_ylabel("Difference $D$")
    ax_bot.text(0.5, -0.56, "(a)", transform=ax_bot.transAxes, ha="center", va="top", fontsize=8)

    # Right: Global W FVU vs sample count N (r = 256, 1.00x, n = 900)
    ns = [int(nk) for nk in N_KEYS]
    nf_all = [data["global_N_curve_r256_100x"][nk]["fvu_mean"] for nk in N_KEYS]
    nf_sd = [data["global_N_curve_r256_100x"][nk]["fvu_sd"] for nk in N_KEYS]
    nf_cl = [data["global_N_curve_r256_100x"][nk]["fvu_cloth_mean"] for nk in N_KEYS]

    ax_r.axhline(0.0, color=F.PALETTE["real"], lw=0.9, ls="-", zorder=2, label="Real (exact = 0)")
    ax_r.errorbar(ns, nf_all, yerr=nf_sd, color=F.PALETTE["dinowm"], ls="-", lw=1.0, marker="s", ms=3.5,
                  capsize=1.8, elinewidth=0.6, zorder=4, label="Full frame ($r{=}256$)")
    ax_r.plot(ns, nf_cl, color=F.PALETTE["plum"], ls="--", lw=0.9, marker="D", ms=3.1,
              mfc="white", mec=F.PALETTE["plum"], mew=0.7, zorder=3, label="Cloth patches ($r{=}256$)")
    ax_r.set_xscale("log")
    ax_r.set_xticks(ns)
    ax_r.set_xticklabels(["512", "1024", "2048", "4500", "9000"])
    ax_r.minorticks_off()
    ax_r.set_ylim(-0.04, 0.68)
    ax_r.set_xlabel(r"Pool changes $N$ (set $1.00\times$)")
    ax_r.set_ylabel("Global $W$ FVU")
    ax_r.legend(loc="center right", bbox_to_anchor=(1.0, 0.42), handlelength=1.7, borderpad=0.2, labelspacing=0.22, fontsize=6.3)
    ax_r.text(0.5, -0.17, "(b)", transform=ax_r.transAxes, ha="center", va="top", fontsize=8)

    return fig


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sealed", default=str(SEALED))
    ap.add_argument("--out", default=str(F.HERE / "out" / "fig_global_vs_local_w"))
    a = ap.parse_args(argv)
    J, src = F.load_sealed(a.sealed, SEALED_SHA8)
    data = extract(J)
    fig = draw(data)
    F.save_figure(fig, a.out, {"figure": "fig_global_vs_local_w", "sources": {"cm_wl_read": src}, "data": data})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
