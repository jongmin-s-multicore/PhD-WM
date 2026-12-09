"""Paper figure 3 v3 (cloth size read from the rollout): fig_size_readout.py (passed, not changed) plus the R-TF row with three seeds (Paper 2026-12-09; Coder2).
R-TF (R1 seeds 0, 1, 2) is drawn as the other rows are: the seed values as small open markers with their intervals, the mean of the seeds as a line with filled markers.
Legend names: PT-C -> "Ours", M -> "DINO-WM, rollout-trained", R-TF -> "Ours, teacher-forced"; DINO-WM and Real unchanged. The values of B, M, C are those of v1 / v2.
R-TF values and checks: r1row_v3.py. Outputs <out>.png, <out>.pdf, <out>.json (never overwritten).
usage: python results/paper_figures/mid4/fig_size_readout_v3.py --out results/paper_figures/mid4/out/fig_size_readout_v3
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figcommon as F  # noqa: E402
import fig_size_readout as FS  # noqa: E402
import r1row_v3 as R1  # noqa: E402

NAMES = {"M": "DINO-WM, rollout-trained", "C": "Ours"}


def add_r1(ax, pts):
    c, mk = R1.STYLE["color"], R1.STYLE["marker"]
    xs = sorted(pts)
    for x in xs:
        for p in pts[x]["seeds"].values():
            xx = x * R1.SHIFT
            if p["lo"] is not None:
                ax.plot([xx, xx], [p["lo"], p["hi"]], color=c, lw=0.5, alpha=0.8, zorder=2)
            ax.plot(xx, p["value"], marker=mk, ms=2.6, mfc="white", mec=c, mew=0.6, ls="none", zorder=3)
    ax.plot(xs, [pts[x]["mean"] for x in xs], color=c, lw=1.0, marker=mk, ms=3.0, mec=c, zorder=4, label=R1.LABEL)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output stem (no suffix)")
    ap.add_argument("--values", default=str(FS.VALUES))
    a = ap.parse_args(argv)
    V = json.load(open(a.values))
    out, seeds_read, base_seeds = FS.collect(V)
    inputs = R1.checked_files()
    D, R, RF = R1.load_data()
    pts, check = R1.size_points(D, R, RF, V)
    for r, n in NAMES.items():
        F.ROWS[r]["name"] = n
    fig = FS.draw(out, [])
    ax = fig.axes[0]
    add_r1(ax, pts)
    ax.get_legend().remove()
    ax.legend(loc="upper right", handlelength=2.2, borderaxespad=0.4, fontsize=6.5)
    src = {"m4f_values.json": {"path": str(Path(a.values).resolve()), "sha256": F.sha256(a.values)},
           **{f"R1_s{s}_eval.sha256": {"path": str(R1.list_path(s)), "sha256": F.sha256(R1.list_path(s))} for s in R1.SEEDS}}
    rec = {"figure": "cloth mid4: cloth size read from the rollout, with R-TF three seeds (v3)", "script": str(Path(__file__).resolve()),
           "script_sha256": F.sha256(__file__), "modules_sha256": {n: F.sha256(m.__file__) for n, m in (("figcommon.py", F), ("fig_size_readout.py", FS), ("r1row_v3.py", R1))},
           "y": "P_roll / P_EncDec over steps 4-12 (Real = 1)", "legend_names": {"B": "DINO-WM", "M": NAMES["M"], "C": NAMES["C"], "R-TF": R1.LABEL},
           "sources": src, "r1_files_sha256": inputs, "r1_check": check,
           "code_sha256": {"m4_report.py": F.sha256(R.__file__), "m4_report_f.py": F.sha256(RF.__file__)},
           "seeds": {"Ours": seeds_read["C"], "DINO-WM, rollout-trained": seeds_read["M"], "DINO-WM": base_seeds, R1.LABEL: [str(s) for s in R1.SEEDS]},
           "rows": {F.ROWS[r]["name"]: {f"{x:g}": v for x, v in sorted(out[r].items())} for r in ("B", "M", "C")},
           R1.LABEL: {f"{x:g}": p for x, p in sorted(pts.items())}}
    F.save(fig, a.out, rec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
