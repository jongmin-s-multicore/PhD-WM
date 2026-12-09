"""Paper figure 3 of 2026-12-09 verified results: LDR on PhyWorld fast balls (one-step and rollout).
Values are read strictly from the sealed reading JSON results/lab/analysis/ldr_dinov2/ldr_read_20261209T015613Z.json (sha8 6b43d94f).
Layout:
  (a) Public LDR checkpoint L0 on the authors' fast-ball clips (|v| > 4, n=88): rollout mean speed (k=1..10) and k=10 speed (n=51)
      against Real = gt_mean_abs (5.291) and the training range upper edge (4.0).
  (b) Frozen DINOv2 PhyWorld rows (D1, D2, D2-TF, PT-C s0, DINO-WM) — fast-ball one-step speed difference d vs DINO-WM (and PT-C s0)
      from the sealed JSON, with 95 % bootstrap CI and explicit gate S pass counts (D2: 0/5 gate fail, open/crossed marker; D1, D2-TF, PT-C s0: 5/5; DINO-WM: 1/1).
  (c) Same frozen DINOv2 rows — fast-ball rollout (k=10) speed difference d vs DINO-WM with 95 % bootstrap CI and gate S status.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figcommon as F  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

SEALED = F.ROOT / "results" / "lab" / "analysis" / "ldr_dinov2" / "ldr_read_20261209T015613Z.json"
SEALED_SHA8 = "6b43d94f"


def extract(J):
    l0_fast = J["L0"]["sides"]["fast"]
    l0_in = J["L0"]["sides"]["in_range"]
    pw = J["PhyWorld"]
    nar = pw["narrative"]["vs DINO-WM (서술)"]

    # Exact identity from sealed JSON (both on all 176 fast videos in one-step):
    # d_one(PT-C s0 - DINO-WM) = d_one(D1 - DINO-WM) - d_one(D1 - PT-C s0) = d_one(D2 - DINO-WM) - d_one(D2 - PT-C s0)
    d1_dino_one = float(nar["D1"]["one"]["d"])
    d1_ptc_one = float(pw["D1 vs PT-C (서술 when D2 fails)"]["one"]["d"])
    d2_dino_one = float(nar["D2"]["one"]["d"])
    d2_ptc_one = float(pw["D2 vs PT-C"]["one"]["d"])
    ptc_vs_dino_from_d1 = d1_dino_one - d1_ptc_one
    ptc_vs_dino_from_d2 = d2_dino_one - d2_ptc_one
    if abs(ptc_vs_dino_from_d1 - ptc_vs_dino_from_d2) > 1e-12:
        raise SystemExit("Sealed JSON one-step differences do not satisfy additive identity on 176 videos")

    rows_pw = {
        "DINO-WM": {
            "gate_label": "1/1", "gate_pass": True, "class": "pulled",
            "one": {"d": 0.0, "lo": None, "hi": None, "videos": 176},
            "roll": {"d": 0.0, "lo": None, "hi": None, "videos": None},
        },
        "PT-C s0": {
            "gate_label": f"{pw['pair']['n_S']}/5", "gate_pass": bool(pw["pair"]["pass"]),
            "class": pw["pair"]["per_ckpt"][0]["class"],
            "one": {"d": float(ptc_vs_dino_from_d1), "lo": None, "hi": None, "videos": 176,
                    "identity": "d(D1 vs DINO-WM) - d(D1 vs PT-C s0) on n=176"},
            "roll": {"d_D1_minus_PTC": float(pw["D1 vs PT-C (서술 when D2 fails)"]["roll"]["d"]),
                     "lo_D1_minus_PTC": float(pw["D1 vs PT-C (서술 when D2 fails)"]["roll"]["lo"]),
                     "hi_D1_minus_PTC": float(pw["D1 vs PT-C (서술 when D2 fails)"]["roll"]["hi"]),
                     "videos": int(pw["D1 vs PT-C (서술 when D2 fails)"]["roll"]["videos"])},
        },
        "D1": {
            "gate_label": f"{pw['rows']['D1_s2']['n_S']}/5", "gate_pass": bool(pw["rows"]["D1_s2"]["pass"]),
            "class": pw["rows"]["D1_s2"]["per_ckpt"][0]["class"],
            "one": {k: float(nar["D1"]["one"][k]) if k != "videos" else int(nar["D1"]["one"][k]) for k in ("d", "lo", "hi", "videos")},
            "roll": {k: float(nar["D1"]["roll"][k]) if k != "videos" else int(nar["D1"]["roll"][k]) for k in ("d", "lo", "hi", "videos")},
        },
        "D2-TF": {
            "gate_label": f"{pw['rows']['D2TF_s2']['n_S']}/5", "gate_pass": bool(pw["rows"]["D2TF_s2"]["pass"]),
            "class": pw["rows"]["D2TF_s2"]["per_ckpt"][0]["class"],
            "one": {k: float(nar["D2-TF"]["one"][k]) if k != "videos" else int(nar["D2-TF"]["one"][k]) for k in ("d", "lo", "hi", "videos")},
            "roll": {k: float(nar["D2-TF"]["roll"][k]) if k != "videos" else int(nar["D2-TF"]["roll"][k]) for k in ("d", "lo", "hi", "videos")},
        },
        "D2": {
            "gate_label": f"{pw['rows']['D2_s2']['n_S']}/5", "gate_pass": bool(pw["rows"]["D2_s2"]["pass"]),
            "class": pw["rows"]["D2_s2"]["per_ckpt"][0]["class"],
            "one": {k: float(nar["D2"]["one"][k]) if k != "videos" else int(nar["D2"]["one"][k]) for k in ("d", "lo", "hi", "videos")},
            "roll": {k: float(nar["D2"]["roll"][k]) if k != "videos" else int(nar["D2"]["roll"][k]) for k in ("d", "lo", "hi", "videos")},
        },
    }
    return {
        "L0_fast": {
            "real_gt_mean_abs": float(l0_fast["gt_mean_abs"]),
            "roll_mean_k1_10": float(l0_fast["mean"]),
            "roll_k10": float(l0_fast["k10"]),
            "slope": float(l0_fast["slope"]),
            "clips": int(l0_fast["clips"]),
            "k10_clips": int(l0_fast["k10_clips"]),
            "class": J["L0"]["class"],
            "follows_threshold": float(J["L0"]["thresholds"]["follows_mean"]),
            "pulled_threshold": float(J["L0"]["thresholds"]["pulled_mean"]),
            "in_range_upper_edge": 4.0,
            "in_range_gt_mean": float(l0_in["gt_mean_abs"]),
            "in_range_roll_mean": float(l0_in["mean"]),
        },
        "PhyWorld_vs_DINOWM": rows_pw,
        "D1_vs_PTC_s0": {
            "one": {k: float(pw["D1 vs PT-C (서술 when D2 fails)"]["one"][k]) if k != "videos" else int(pw["D1 vs PT-C (서술 when D2 fails)"]["one"][k])
                    for k in ("d", "lo", "hi", "videos")},
            "roll": {k: float(pw["D1 vs PT-C (서술 when D2 fails)"]["roll"][k]) if k != "videos" else int(pw["D1 vs PT-C (서술 when D2 fails)"]["roll"][k])
                     for k in ("d", "lo", "hi", "videos")},
        },
        "verdicts": pw["verdicts"],
    }


def draw(data):
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(7.2, 2.55), gridspec_kw={"width_ratios": [0.85, 1.32, 1.32], "wspace": 0.38})

    # Panel (a): L0 public checkpoint on fast balls (Real = gt_mean_abs)
    l0 = data["L0_fast"]
    ax_a.axhspan(1.0, 4.0, color=F.PALETTE["band"], lw=0, zorder=0)
    ax_a.axhline(l0["real_gt_mean_abs"], color=F.PALETTE["real"], lw=0.9, ls="-", zorder=4, label="Real")
    ax_a.axhline(l0["follows_threshold"], color="#666666", lw=0.6, ls="--", zorder=2)
    xs_a = [0, 1]
    ys_a = [l0["roll_mean_k1_10"], l0["roll_k10"]]
    ax_a.bar(xs_a, ys_a, width=0.38, color=F.PALETTE["olive"], alpha=0.80, edgecolor=F.PALETTE["olive"], lw=0.7, zorder=3, label="L0 (native)")
    ax_a.set_xticks(xs_a)
    ax_a.set_xticklabels(["k=1-10\nmean", "k=10"])
    ax_a.minorticks_off()
    ax_a.set_xlim(-0.55, 1.55)
    ax_a.set_ylim(0.0, 6.6)
    ax_a.set_ylabel("Fast-ball speed")
    ax_a.text(0.5, 2.50, "train\n[1, 4]", fontsize=6.0, color="#444444", ha="center", va="center", zorder=5,
              bbox={"facecolor": F.PALETTE["band"], "edgecolor": "none", "pad": 1.2, "alpha": 0.9})
    ax_a.legend(loc="upper right", bbox_to_anchor=(0.99, 0.99), handlelength=1.3, borderpad=0.2, labelspacing=0.18, fontsize=6.0)
    ax_a.text(0.5, -0.28, "(a)", transform=ax_a.transAxes, ha="center", va="top", fontsize=8)

    # Panel (b): Frozen DINOv2 rows - One-step speed diff d vs DINO-WM
    order_b = ("DINO-WM", "PT-C s0", "D1", "D2-TF", "D2")
    xlabels_b = [
        "DINO-\nWM\n(1/1)",
        "PT-C\ns0\n(5/5)",
        "D1\n\n(5/5)",
        "D2-TF\n\n(5/5)",
        "D2\n(0/5\nfail)",
    ]
    cols = {
        "DINO-WM": F.PALETTE["dinowm"],
        "PT-C s0": F.PALETTE["ptc"],
        "D1":      F.PALETTE["olive"],
        "D2-TF":   F.PALETTE["orange"],
        "D2":      F.PALETTE["plum"],
    }
    mks = {"DINO-WM": "s", "PT-C s0": "o", "D1": "D", "D2-TF": "^", "D2": "X"}

    xb = np.arange(len(order_b))
    ax_b.axhspan(-0.15, 0.15, color=F.PALETTE["band"], lw=0, zorder=0)
    ax_b.axhline(0.0, color=F.PALETTE["dinowm"], lw=0.7, ls="-", zorder=1)
    ax_b.axhline(0.30, color="#666666", lw=0.55, ls="--", zorder=1)
    ax_b.axhline(-0.30, color="#666666", lw=0.55, ls="--", zorder=1)
    for i, rk in enumerate(order_b):
        r = data["PhyWorld_vs_DINOWM"][rk]
        one = r["one"]
        c = cols[rk]
        passed = r["gate_pass"]
        if one["lo"] is not None:
            ax_b.plot([i, i], [one["lo"], one["hi"]], color=c, lw=0.85 if passed else 0.7,
                      ls="-" if passed else ":", zorder=3)
        ax_b.plot(i, one["d"], marker=mks[rk], ms=4.2,
                  mfc=c if passed else "white", mec=c, mew=0.85, ls="none", zorder=4)
        dy_txt = 0.09 if one["d"] >= 0 else -0.13
        ax_b.text(i, one["d"] + dy_txt, r["class"],
                  ha="center", va="bottom" if one["d"] >= 0 else "top", fontsize=5.8, color="#333333")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(xlabels_b, fontsize=5.9)
    ax_b.minorticks_off()
    ax_b.set_xlim(-0.55, len(order_b) - 0.45)
    ax_b.set_ylim(-1.05, 1.12)
    ax_b.set_ylabel(r"One-step $d$ vs. DINO-WM")
    ax_b.text(0.5, -0.32, "(b)", transform=ax_b.transAxes, ha="center", va="top", fontsize=8)

    # Panel (c): Frozen DINOv2 rows - Rollout (k=10) speed diff d
    items_c = (
        ("DINO-\nWM\n(1/1)",  0.0, None, None, F.PALETTE["dinowm"], "s", True),
        ("D1 vs.\nDINO\n(5/5)", data["PhyWorld_vs_DINOWM"]["D1"]["roll"]["d"],
                              data["PhyWorld_vs_DINOWM"]["D1"]["roll"]["lo"],
                              data["PhyWorld_vs_DINOWM"]["D1"]["roll"]["hi"], F.PALETTE["olive"], "D", True),
        ("D1 vs.\nPT-C\n(5/5)", data["D1_vs_PTC_s0"]["roll"]["d"],
                              data["D1_vs_PTC_s0"]["roll"]["lo"],
                              data["D1_vs_PTC_s0"]["roll"]["hi"], F.PALETTE["ptc"], "o", True),
        ("D2-TF\n\n(5/5)",    data["PhyWorld_vs_DINOWM"]["D2-TF"]["roll"]["d"],
                              data["PhyWorld_vs_DINOWM"]["D2-TF"]["roll"]["lo"],
                              data["PhyWorld_vs_DINOWM"]["D2-TF"]["roll"]["hi"], F.PALETTE["orange"], "^", True),
        ("D2\n(0/5\nfail)",   data["PhyWorld_vs_DINOWM"]["D2"]["roll"]["d"],
                              data["PhyWorld_vs_DINOWM"]["D2"]["roll"]["lo"],
                              data["PhyWorld_vs_DINOWM"]["D2"]["roll"]["hi"], F.PALETTE["plum"], "X", False),
    )
    xc = np.arange(len(items_c))
    ax_c.axhspan(-0.15, 0.15, color=F.PALETTE["band"], lw=0, zorder=0)
    ax_c.axhline(0.0, color=F.PALETTE["dinowm"], lw=0.7, ls="-", zorder=1)
    ax_c.axhline(0.30, color="#666666", lw=0.55, ls="--", zorder=1)
    ax_c.axhline(-0.30, color="#666666", lw=0.55, ls="--", zorder=1)
    for i, (_, val, lo, hi, c, mk, passed) in enumerate(items_c):
        if lo is not None:
            ax_c.plot([i, i], [lo, hi], color=c, lw=0.85 if passed else 0.7, ls="-" if passed else ":", zorder=3)
        ax_c.plot(i, val, marker=mk, ms=4.2, mfc=c if passed else "white", mec=c, mew=0.85, ls="none", zorder=4)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([it[0] for it in items_c], fontsize=5.9)
    ax_c.minorticks_off()
    ax_c.set_xlim(-0.55, len(items_c) - 0.45)
    ax_c.set_ylim(-2.70, 0.75)
    ax_c.set_ylabel(r"Rollout ($k{=}10$) $d$")
    ax_c.text(0.5, -0.32, "(c)", transform=ax_c.transAxes, ha="center", va="top", fontsize=8)

    return fig


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sealed", default=str(SEALED))
    ap.add_argument("--out", default=str(F.HERE / "out" / "fig_ldr_phyworld"))
    a = ap.parse_args(argv)
    J, src = F.load_sealed(a.sealed, SEALED_SHA8)
    data = extract(J)
    fig = draw(data)
    F.save_figure(fig, a.out, {"figure": "fig_ldr_phyworld", "sources": {"ldr_read": src}, "data": data})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
