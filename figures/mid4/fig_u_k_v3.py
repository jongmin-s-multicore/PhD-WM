"""Paper figure 4 v3 (u(k) for the 4.2 and 2.48 cloth): fig_u_k.py --source mid4 (passed, not changed) plus the R-TF row with three seeds (Paper 2026-12-09; Coder2).
R-TF (R1 seeds 0, 1, 2) is drawn as the other rows are: one thin line per seed and the mean of the seeds as a thick line with markers. Legend names: PT-C -> "Ours",
M -> "DINO-WM, rollout-trained", R-TF -> "Ours, teacher-forced"; DINO-WM and Real unchanged. The values of B, M, C are those of v1 / v2. R-TF: r1row_v3.py.
usage: python results/paper_figures/mid4/fig_u_k_v3.py --out results/paper_figures/mid4/out/fig_u_k_v3
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figcommon as F  # noqa: E402
import fig_u_k as FK  # noqa: E402
import r1row_v3 as R1  # noqa: E402

NAMES = {"M": "DINO-WM, rollout-trained", "C": "Ours"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output stem (no suffix)")
    ap.add_argument("--kmax", type=int, default=9)
    a = ap.parse_args(argv)
    assert 1 <= a.kmax <= 9, "mid4 has k = 1..9"
    inputs = R1.checked_files()
    out, check, src, code = FK.mid4_rows(a.kmax)
    D, R, RF = R1.load_data()
    V = json.load(open(FK.M4F))
    r1 = {p: {"seeds": {k: v[: a.kmax] for k, v in r["seeds"].items()}, "mean": r["mean"][: a.kmax]} for p, r in R1.step_u(D, R, V).items()}
    for r, n in NAMES.items():
        F.ROWS[r]["name"] = n
    fig = FK.draw(out, a.kmax)
    k = np.arange(1, a.kmax + 1)
    c, mk = R1.STYLE["color"], R1.STYLE["marker"]
    for ax, (_, short, _l) in zip(fig.axes, FK.PANELS):
        for v in r1[short]["seeds"].values():
            ax.plot(k, v, color=c, lw=0.5, alpha=0.55)
        ax.plot(k, r1[short]["mean"], color=c, lw=1.1, marker=mk, ms=2.8, label=R1.LABEL)
    ax0 = fig.axes[0]
    if ax0.get_legend() is not None:
        ax0.get_legend().remove()
    h, lb = ax0.get_legend_handles_labels()
    fig.legend(h, lb, loc="lower center", bbox_to_anchor=(0.52, 0.90), ncol=3, handlelength=2.2, columnspacing=1.4, fontsize=6.5)
    rec = {"figure": "u(k) for the 4.2 and 2.48 cloth, with R-TF three seeds (v3)", "script": str(Path(__file__).resolve()), "script_sha256": F.sha256(__file__),
           "modules_sha256": {n: F.sha256(m.__file__) for n, m in (("figcommon.py", F), ("fig_u_k.py", FK), ("r1row_v3.py", R1))},
           "kmax": a.kmax, "u": "u(k) = g(k) / d, k = 1..9 = model steps 4..12", "self_fed_line_k": FK.SELF_FED, "g_by_step_check": check,
           "legend_names": {"B": "DINO-WM", "M": NAMES["M"], "C": NAMES["C"], "R-TF": R1.LABEL},
           "inputs_sha256": {**src, **inputs, **{str(R1.list_path(s)): F.sha256(R1.list_path(s)) for s in R1.SEEDS}}, "code_sha256": code,
           "panels": {short: {"rows": {F.ROWS[r]["name"]: v for r, v in out[short]["rows"].items()}, R1.LABEL: r1[short], "d": out[short]["d"]}
                      for _, short, _l in FK.PANELS}}
    F.save(fig, a.out, rec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
