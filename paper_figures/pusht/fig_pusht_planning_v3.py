"""Paper figure, chapter 3, PushT planning, version 3 (fig_pusht_planning_v2.py, sent for V, not changed; Lab and Paper 2026-12-09 ~11:55Z; Coder0):
only the names drawn change, no value and no layout change. "PT-C" is drawn as "Ours" (legend of (a) and (b), and the right-hand axis label) and the D-eq row is drawn as
"DINO-WM" (legend of (a) and (b), and the axis label); the rows are the same ones (keys ptc and deq, the sealed sources of version 2). The one-frame control keeps its name
"DINO-WM, one frame". The values drawn are the same as version 2's (tests/test_fig_pusht_planning_v3.py compares the json values and the source sha256).
Version 2's description follows.
Paper figure, chapter 3, PushT planning with PT-C, version 2 (fig_pusht_planning.py, sent for V, not changed; Paper 2026-12-08 ~13:15Z: three small
changes, no value changes: (1) the k/n labels smaller, so "36/50" does not touch the next bar; (2) (b) x axis "model step (env steps)" with ticks
"1 (5)", "5 (25)", "10 (50)" from openloop.json's env_steps; (3) the Delta = 0 marks lighter, with a small "Delta=0" beside the last one).
Version 1's description follows.
Paper figure, chapter 3, PushT planning with PT-C: one row of two panels (Lab 2026-12-08 ~13:08Z; labels and names from Paper; Coder1 2026-12-08).

(a) planning success rate per cell (A 25 steps, B 50 steps, C farther) for PT-C and DINO-WM (D-eq); cell A also has the one-frame D-eq control (41/50,
    hatched). On a right-hand axis: Delta = PT-C - D-eq with its 95 % interval (the trajectory bootstrap of design 6.1/16.3; Lab: only the passed Delta
    intervals are drawn, no new per-row interval). Cell C is the corrected interval of the Analyst's sealed reading ([0.048, 0.375], result.md 2) and is
    labelled "value only" (design 6.2: no mark).
(b) open-loop visual latent q MSE against model step (1, 5, 10) for PT-C, D-eq and the public checkpoint (dotted, reference).

Values are read only from outputs that passed the Engineer's value V (PushT record 24) or the sealed reading:
  results/lab/analysis/pusht_planning_ptc/pp_read_20261208T121234Z.json   successes, n, Delta and its interval per cell; the one-frame D-eq rate
  results/lab/design/20261206_pusht_planning_ptc/designer_calc/pp_calc.json the one-frame D-eq count (A_history.k_deq_one) and the counts (cross-check)
  runs/pusht_planning_ptc_3060/openloop/openloop.json                       rows ptc, deq, pub: report/<1|5|10>/visual_mse
The sha256 of each is written to fig_pusht_planning.json with every value drawn. Checks (asserts): the counts of pp_read and pp_calc agree; rate = k / n;
cell C's interval rounds to [0.048, 0.375]; the drawn values round to result.md 1.1 / 1.3 (the table numbers are written below as the check).
Look (figure-design-style): Computer Modern (cmr10 + mathtext cm), the muted palette (PT-C teal, DINO-WM dark grey, reference grey), inward ticks, small
labels, no title, (a) / (b) under the panels.
usage: python3 results/pusht_planning_ptc/paper_fig/fig_pusht_planning_v3.py   (any python with matplotlib and numpy; CPU)
"""
import hashlib
import json
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
READ = ROOT / "results/lab/analysis/pusht_planning_ptc/pp_read_20261208T121234Z.json"
CALC = ROOT / "results/lab/design/20261206_pusht_planning_ptc/designer_calc/pp_calc.json"
OPEN = ROOT / "runs/pusht_planning_ptc_3060/openloop/openloop.json"
OUT = HERE / "fig_pusht_planning_v3"

CELLS = (("A", "A (25 steps)"), ("B", "B (50 steps)"), ("C", "C (farther, value only)"))
STEPS = (1, 5, 10)
# result.md 1.1 / 1.3 / 2 (the check of what is drawn; not drawn from here)
RESULT_MD = {"rates": {"A": (0.84, 0.72), "B": (0.40, 0.17), "C": (0.20, 0.00)}, "delta": {"A": (0.12, 0.00, 0.25), "B": (0.23, 0.03, 0.43)},
             "C_interval": (0.048, 0.375), "one_frame": (41, 50),
             "openloop": {"ptc": (0.143, 0.381, 0.392), "deq": (0.071, 0.368, 0.516), "pub": (0.064, 0.221, 0.343)}}

TEAL, GREY, LIGHT, INK, FAINT = "#1f6f78", "#4d4d4d", "#9a9a9a", "#1a1a1a", "#c4c4c4"
KN_SIZE = 5.3


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def values():
    r, c, o = json.load(open(READ)), json.load(open(CALC)), json.load(open(OPEN))
    v = {"cells": {}, "openloop": {}}
    for k, _ in CELLS:
        x = r["cells"][k]
        n, kp, kd = int(x["n"]), int(x["PT-C"]["successes"]), int(x["D-eq"]["successes"])
        assert (n, kp, kd) == (int(c[k]["n"]), int(c[k]["k_ptc"]), int(c[k]["k_deq"])), k
        assert abs(x["PT-C"]["rate"] - kp / n) < 1e-12 and abs(x["D-eq"]["rate"] - kd / n) < 1e-12, k
        d = x["Delta"]
        assert abs(d["value"] - (kp - kd) / n) < 1e-12, k
        v["cells"][k] = {"n": n, "ptc": {"k": kp, "rate": kp / n}, "deq": {"k": kd, "rate": kd / n},
                         "delta": {"value": float(d["value"]), "lo": float(d["lo"]), "hi": float(d["hi"]), "thrown_away": int(d["thrown_away"])}}
        assert (round(kp / n, 2), round(kd / n, 2)) == RESULT_MD["rates"][k], k
    for k in ("A", "B"):
        d = v["cells"][k]["delta"]
        assert (round(d["value"], 2), round(d["lo"], 2), round(d["hi"], 2)) == RESULT_MD["delta"][k], k
    dc = v["cells"]["C"]["delta"]
    assert (round(dc["lo"], 3), round(dc["hi"], 3)) == RESULT_MD["C_interval"], "cell C: the corrected interval of result.md 2"
    k1, n1 = int(c["A_history"]["k_deq_one"]), int(c["A_history"]["n"])
    assert (k1, n1) == RESULT_MD["one_frame"] and abs(r["history_control"]["D-eq one frame rate"] - k1 / n1) < 1e-12
    v["one_frame"] = {"k": k1, "n": n1, "rate": k1 / n1}
    for row in ("ptc", "deq", "pub"):
        rep = o["rows"][row]["report"]
        ys = [float(rep[str(s)]["visual_mse"]) for s in STEPS]
        assert [int(rep[str(s)]["model_step"]) for s in STEPS] == list(STEPS)
        assert tuple(round(y, 3) for y in ys) == RESULT_MD["openloop"][row], row
        v["openloop"][row] = {"model_step": list(STEPS), "env_steps": [int(rep[str(s)]["env_steps"]) for s in STEPS], "visual_mse": ys,
                              "n": [int(rep[str(s)]["n"]) for s in STEPS]}
    return v


def style():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
                         "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                         "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42, "axes.unicode_minus": True})


def draw(v):
    style()
    fig = plt.figure(figsize=(7.0, 2.6))
    ax = fig.add_axes([0.075, 0.19, 0.44, 0.62])
    bx = fig.add_axes([0.655, 0.19, 0.33, 0.62])
    w = 0.22
    for i, (k, _) in enumerate(CELLS):
        c = v["cells"][k]
        xs = {"ptc": i - w, "deq": i}
        ax.bar(xs["ptc"], c["ptc"]["rate"], w, color=TEAL, edgecolor=INK, linewidth=0.5, zorder=2, label="Ours" if i == 0 else None)
        ax.bar(xs["deq"], c["deq"]["rate"], w, color=GREY, edgecolor=INK, linewidth=0.5, zorder=2, label="DINO-WM" if i == 0 else None)
        for r, x in xs.items():
            ax.text(x, c[r]["rate"] + 0.02, f"{c[r]['k']}/{c['n']}", ha="center", va="bottom", fontsize=KN_SIZE)
        if k == "A":
            o = v["one_frame"]
            ax.bar(i + w, o["rate"], w, color="white", edgecolor=GREY, hatch="////", linewidth=0.5, zorder=2, label="DINO-WM, one frame")
            ax.text(i + w, o["rate"] + 0.02, f"{o['k']}/{o['n']}", ha="center", va="bottom", fontsize=KN_SIZE)
    ax.set_xticks(range(len(CELLS)))
    ax.set_xticklabels([lab for _, lab in CELLS])
    ax.set_xlim(-0.55, len(CELLS) - 0.35)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("success rate")
    dx = ax.twinx()
    for i, (k, _) in enumerate(CELLS):
        d = v["cells"][k]["delta"]
        x = i + 2 * w if k == "A" else i + w
        dx.errorbar(x, d["value"], yerr=[[d["value"] - d["lo"]], [d["hi"] - d["value"]]], fmt="D", ms=3.2, color=INK, mfc="white", mew=0.7,
                    elinewidth=0.7, capsize=2, zorder=3, label=r"$\Delta$ [95%]" if i == 0 else None)
    for i, (k, _) in enumerate(CELLS):                       # Delta = 0, only next to each Delta marker (not across the bars)
        x = i + 2 * w if k == "A" else i + w
        dx.plot([x - 0.09, x + 0.09], [0, 0], color=FAINT, lw=0.5, ls=(0, (2, 1.5)), zorder=1)
    dx.text(len(CELLS) - 1 + w + 0.11, 0, r"$\Delta{=}0$", color=LIGHT, fontsize=5.3, ha="left", va="center")
    dx.set_ylim(-0.25, 0.75)
    dx.set_ylabel(r"$\Delta$ = Ours $-$ DINO-WM")
    dx.tick_params(direction="in", width=0.6, length=2.5, labelsize=7)
    for s in ("top",):
        dx.spines[s].set_visible(False)
        ax.spines[s].set_visible(False)
    hs, ls = [], []
    for a in (ax, dx):
        h, lab = a.get_legend_handles_labels()
        hs += h
        ls += lab
    ax.legend(hs, ls, loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False, ncol=4, handlelength=1.2, columnspacing=1.0, borderaxespad=0.1)
    # (b)
    sty = {"ptc": dict(color=TEAL, ls="-", marker="o", label="Ours"), "deq": dict(color=GREY, ls="-", marker="s", label="DINO-WM"),
           "pub": dict(color=LIGHT, ls=":", marker="^", label="public checkpoint (ref.)")}
    for row in ("ptc", "deq", "pub"):
        q = v["openloop"][row]
        bx.plot(q["model_step"], q["visual_mse"], lw=1.0, ms=3.2, mfc="white", mew=0.8, **sty[row])
    env = v["openloop"]["ptc"]["env_steps"]
    assert all(v["openloop"][r]["env_steps"] == env for r in v["openloop"]) and env == [5, 25, 50], env
    bx.set_xticks(STEPS)
    bx.set_xticklabels([f"{s} ({e})" for s, e in zip(STEPS, env)])
    bx.set_xlim(0.3, 10.7)
    bx.set_ylim(0, 0.6)
    bx.set_xlabel("model step (env steps)")
    bx.set_ylabel("visual latent $q$ MSE")
    for s in ("top", "right"):
        bx.spines[s].set_visible(False)
    bx.legend(loc="upper left", frameon=False, handlelength=1.8, borderaxespad=0.2)
    fig.text(0.295, 0.015, "(a)", ha="center", fontsize=8)
    fig.text(0.82, 0.015, "(b)", ha="center", fontsize=8)
    return fig


def main():
    v = values()
    fig = draw(v)
    for ext, kw in (("png", {"dpi": 300}), ("pdf", {})):
        tmp = OUT.with_suffix(f".tmp.{ext}")
        fig.savefig(tmp, **kw)
        os.replace(tmp, OUT.with_suffix(f".{ext}"))
    rec = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "script": str(Path(__file__).relative_to(ROOT)), "script_sha256": sha256(__file__),
           "request": "Lab 2026-12-08 ~13:08Z: paper chapter 3 PushT figure, panels (a) success rates with Delta 95 % intervals, (b) open-loop visual latent q MSE; "
           "labels from Paper; version 3 (2026-12-09): names only, PT-C drawn as Ours and D-eq as DINO-WM, values unchanged", "sources": {str(p.relative_to(ROOT)): sha256(p) for p in (READ, CALC, OPEN)},
           "checks": ["counts of pp_read = pp_calc", "rate = k / n", "Delta = (k_ptc - k_deq) / n", "cell C interval = result.md 2 [0.048, 0.375]",
                      "rates, Delta A/B, one frame 41/50 and open-loop values round to result.md 1.1 / 1.3"],
           "drawn_names": {"ptc": "Ours", "deq": "DINO-WM", "one_frame": "DINO-WM, one frame", "pub": "public checkpoint (ref.)"}, "values": v, "outputs": {e: sha256(OUT.with_suffix(f".{e}")) for e in ("png", "pdf")}}
    tmp = OUT.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(rec, indent=1) + "\n")
    os.replace(tmp, OUT.with_suffix(".json"))
    print(f"wrote {OUT}.png, .pdf, .json")


if __name__ == "__main__":
    main()
