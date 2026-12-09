"""Paper figure 1 of 2026-12-09 verified results: sand_sim multi-amount training (seed 0).
Values are read strictly from the sealed reading JSON results/lab/analysis/multi_amount/ma_read_20261209T024129Z.json (sha8 5e1552d8).
Layout:
  (a) Rollout retention R-bar in W1 (steps 1-9) across sand amounts (0.5, 0.75, 1.25, 1.5, 2.0, 3.0) for DINO-WM single/multi and PT-C single/multi,
      with Real = 1 reference line and shaded multi training range [0.75, 1.5].
  (b) Rollout retention R-bar at the judged 2.0x amount across windows W1 (1-9), W2 (10-25), W3 (26-50), with DINO-WM multi W3 marked as G-long fail (open marker).
  (c) Paired difference D = R-bar(X) - R-bar(Y) with 95 % bootstrap CI across W1, W2, W3 at 2.0x for H-width (DINO-WM), H-width (PT-C), and H-model
      (with W3 unread for pairs involving DINO-WM multi due to G-long).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figcommon as F  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

SEALED = F.ROOT / "results" / "lab" / "analysis" / "multi_amount" / "ma_read_20261209T024129Z.json"
SEALED_SHA8 = "5e1552d8"
AMOUNTS = (("a050", 0.50), ("a075", 0.75), ("a125", 1.25), ("a150", 1.50), ("a200", 2.00), ("a300", 3.00))
WINDOWS = ("W1", "W2", "W3")
WIN_LABELS = ("W1\n(1-9)", "W2\n(10-25)", "W3\n(26-50)")
ROW_ORDER = ("DINOWM_single", "DINOWM_multi", "PTC_single", "PTC_multi")
ROW_STYLE = {
    "DINOWM_single": {"label": "DINO-WM (single)", "color": F.PALETTE["dinowm"], "ls": "--", "marker": "s", "fill": False},
    "DINOWM_multi":  {"label": "DINO-WM (multi)",  "color": F.PALETTE["dinowm"], "ls": "-",  "marker": "s", "fill": True},
    "PTC_single":    {"label": "PT-C (single)",    "color": F.PALETTE["ptc"],    "ls": "--", "marker": "o", "fill": False},
    "PTC_multi":     {"label": "PT-C (multi)",     "color": F.PALETTE["ptc"],    "ls": "-",  "marker": "o", "fill": True},
}
COMP_ORDER = (
    ("H-width (DINO-WM)", "DINO-WM: multi$-$single", F.PALETTE["dinowm"], "s"),
    ("H-width (PT-C)",    "PT-C: multi$-$single",    F.PALETTE["ptc"],    "o"),
    ("H-model",           "Multi: PT-C$-$DINO-WM",   F.PALETTE["orange"], "^"),
)


def extract(J):
    glong = {r: {"W1": True, "W2": bool(J["G_long"][r]["passed_W2"]), "W3": bool(J["G_long"][r]["passed_W3"])} for r in ROW_ORDER}
    by_amount_w1 = {
        r: {f"{val:g}": {"amount_key": ak, "Rbar": float(J["retention"][r][ak]["W1"]["roll"])} for ak, val in AMOUNTS}
        for r in ROW_ORDER
    }
    by_window_a200 = {
        r: {w: {"Rbar": float(J["retention"][r]["a200"][w]["roll"]), "g_long_pass": glong[r][w]} for w in WINDOWS}
        for r in ROW_ORDER
    }
    comps_a200 = {}
    for key, _, _, _ in COMP_ORDER:
        comps_a200[key] = {}
        for w in WINDOWS:
            c = J["comparisons"][key]["a200"][w]
            if "D" in c:
                comps_a200[key][w] = {
                    "D": float(c["D"]), "lo": float(c["lo"]), "hi": float(c["hi"]),
                    "mark": c["mark"], "read_under_g_long": True,
                }
            else:
                comps_a200[key][w] = {
                    "D": None, "lo": None, "hi": None,
                    "mark": c["mark"], "read_under_g_long": False, "unread_rows": list(c.get("rows", [])),
                }
    return {
        "real_reference": 1.0,
        "training_amounts": {"single": [1.0], "multi": [0.75, 1.0, 1.5]},
        "G_long": glong,
        "W1_retention_by_amount": by_amount_w1,
        "a200_retention_by_window": by_window_a200,
        "a200_comparisons_95ci": comps_a200,
        "verdicts": J["verdicts"],
    }


def draw(data):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.55), gridspec_kw={"width_ratios": [1.38, 1.0, 1.05], "wspace": 0.38})
    ax_a, ax_b, ax_c = axes

    # Panel (a): W1 retention across sand amounts
    ax_a.axvspan(0.75, 1.50, color=F.PALETTE["band"], lw=0, zorder=0)
    ax_a.axvline(1.00, color="#b5b5b5", lw=0.6, ls=":", zorder=1)
    ax_a.axhline(1.0, color=F.PALETTE["real"], lw=0.9, ls="-", zorder=2, label="Real")
    xs = [val for _, val in AMOUNTS]
    for r in ROW_ORDER:
        st = ROW_STYLE[r]
        ys = [data["W1_retention_by_amount"][r][f"{val:g}"]["Rbar"] for _, val in AMOUNTS]
        mfc = st["color"] if st["fill"] else "white"
        ax_a.plot(xs, ys, color=st["color"], ls=st["ls"], lw=0.95, marker=st["marker"], ms=3.4,
                  mfc=mfc, mec=st["color"], mew=0.7, zorder=3, label=st["label"])
    ax_a.set_xscale("log")
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels(["0.5", "0.75", "1.25", "1.5", "2", "3"])
    ax_a.minorticks_off()
    ax_a.set_ylim(0.16, 1.15)
    ax_a.set_xlabel(r"Sand amount ($\times 1.0$)")
    ax_a.set_ylabel("Retention $\\bar{R}$ (W1, steps 1-9)")
    ax_a.text(1.06, 1.065, "multi train", fontsize=6.3, color="#555555", ha="center", va="bottom")
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.50, 0.01), ncol=2, columnspacing=0.6,
                handlelength=1.5, handletextpad=0.35, borderpad=0.2, labelspacing=0.18, fontsize=5.8)
    ax_a.text(0.5, -0.30, "(a)", transform=ax_a.transAxes, ha="center", va="top", fontsize=8)

    # Panel (b): 2.0x retention across windows W1, W2, W3
    wx = np.arange(len(WINDOWS))
    ax_b.axhline(1.0, color=F.PALETTE["real"], lw=0.9, ls="-", zorder=1, label="Real")
    ax_b.axhline(0.0, color=F.PALETTE["light_grid"], lw=0.5, ls=":", zorder=0)
    for r in ROW_ORDER:
        st = ROW_STYLE[r]
        ys = [data["a200_retention_by_window"][r][w]["Rbar"] for w in WINDOWS]
        g_ok = [data["a200_retention_by_window"][r][w]["g_long_pass"] for w in WINDOWS]
        mfc_base = st["color"] if st["fill"] else "white"
        if all(g_ok):
            ax_b.plot(wx, ys, color=st["color"], ls=st["ls"], lw=0.95, marker=st["marker"], ms=3.4,
                      mfc=mfc_base, mec=st["color"], mew=0.7, zorder=3)
        else:
            ax_b.plot(wx[:2], ys[:2], color=st["color"], ls=st["ls"], lw=0.95, marker=st["marker"], ms=3.4,
                      mfc=mfc_base, mec=st["color"], mew=0.7, zorder=3)
            ax_b.plot(wx[1:], ys[1:], color=st["color"], ls=":", lw=0.8, zorder=2)
            ax_b.plot(wx[2], ys[2], marker="x", ms=4.6, color=st["color"], mew=0.95, ls="none", zorder=4)
            ax_b.annotate("G-long fail", xy=(wx[2], ys[2]), xytext=(wx[2] - 0.05, ys[2] + 0.13),
                          fontsize=6.0, color="#444444", ha="right", va="bottom",
                          arrowprops={"arrowstyle": "-", "lw": 0.45, "color": "#666666"})
    ax_b.set_xticks(wx)
    ax_b.set_xticklabels(WIN_LABELS)
    ax_b.minorticks_off()
    ax_b.set_xlim(-0.3, 2.35)
    ax_b.set_ylim(-0.08, 1.15)
    ax_b.set_ylabel(r"Retention $\bar{R}$ at $2.0\times$")
    ax_b.text(0.5, -0.30, "(b)", transform=ax_b.transAxes, ha="center", va="top", fontsize=8)

    # Panel (c): Paired differences D with 95% CI at 2.0x across W1-W3
    ax_c.axhspan(-0.05, 0.05, color=F.PALETTE["band"], lw=0, zorder=0)
    ax_c.axhline(0.0, color="#666666", lw=0.6, ls="-", zorder=1)
    ax_c.axhline(0.10, color="#666666", lw=0.6, ls="--", zorder=1)
    offsets = (-0.17, 0.0, 0.17)
    for (key, lbl, col, mk), dx in zip(COMP_ORDER, offsets):
        for i, w in enumerate(WINDOWS):
            rec = data["a200_comparisons_95ci"][key][w]
            xp = wx[i] + dx
            d_val, lo, hi = rec["D"], rec["lo"], rec["hi"]
            if rec["read_under_g_long"]:
                ax_c.plot([xp, xp], [lo, hi], color=col, lw=0.8, zorder=3)
                ax_c.plot(xp, d_val, marker=mk, ms=3.4, mfc=col, mec=col, mew=0.6, ls="none", zorder=4,
                          label=lbl if i == 0 else None)
            else:
                ax_c.plot(xp, -0.095, marker="x", ms=4.2, color=col, mew=0.85, ls="none", zorder=3)
    ax_c.text(1.75, -0.148, "G-long unread", fontsize=5.8, color="#555555", ha="center", va="bottom")
    ax_c.set_xticks(wx)
    ax_c.set_xticklabels(WIN_LABELS)
    ax_c.minorticks_off()
    ax_c.set_xlim(-0.4, 2.45)
    ax_c.set_ylim(-0.17, 0.72)
    ax_c.set_ylabel(r"Difference $D = \bar{R}_X - \bar{R}_Y$ ($2.0\times$)")
    ax_c.legend(loc="upper left", bbox_to_anchor=(0.01, 0.99), handletextpad=0.3, borderpad=0.2, labelspacing=0.2, fontsize=5.9)
    ax_c.text(0.5, -0.30, "(c)", transform=ax_c.transAxes, ha="center", va="top", fontsize=8)

    return fig


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sealed", default=str(SEALED))
    ap.add_argument("--out", default=str(F.HERE / "out" / "fig_sand_multi_amount"))
    a = ap.parse_args(argv)
    J, src = F.load_sealed(a.sealed, SEALED_SHA8)
    data = extract(J)
    fig = draw(data)
    F.save_figure(fig, a.out, {"figure": "fig_sand_multi_amount", "sources": {"ma_read": src}, "data": data})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
