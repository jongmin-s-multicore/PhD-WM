"""CPU test of the Paper PushT planning figure version 3 (fig_pusht_planning_v3.py; Lab and Paper 2026-12-09; Coder0). No result value is printed. Nothing is written
next to the script: the script is imported and drawn into a temporary folder.
  1 the values the script reads from the sealed sources equal version 2's json values (all counts, rates, Delta intervals, open-loop MSE)
  2 the source sha256 in version 3's json equal version 2's
  3 the drawn names: "Ours", "DINO-WM", "DINO-WM, one frame" in the legend of (a), "Ours" and "DINO-WM" in (b), the axis label "Ours - DINO-WM"; "PT-C" and "D-eq" appear nowhere
    among the drawn texts
  4 drawing again gives the stored version 3 PNG byte for byte; the stored json lists the same png sha256
  5 against version 2's PNG: the plot area of (a) (bars, counts, Delta marks) and the lower 60 % of (b) are bit-equal (only the legends and the axis label changed)
  6 version 2 and version 1 files are untouched (SHA256SUMS_fig_pusht, SHA256SUMS_fig_pusht_v2)
usage: CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python -B results/pusht_planning_ptc/paper_fig/tests/test_fig_pusht_planning_v3.py
"""
import hashlib
import importlib.util
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
FIGDIR = HERE.parent
ROOT = FIGDIR.parents[2]
TD = Path(tempfile.mkdtemp(prefix="figpp3_"))
FAILS, N = [], [0]


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-300:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(name):
    spec = importlib.util.spec_from_file_location(name, FIGDIR / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    v3 = load("fig_pusht_planning_v3")
    j2 = json.load(open(FIGDIR / "fig_pusht_planning_v2.json"))
    j3 = json.load(open(FIGDIR / "fig_pusht_planning_v3.json"))
    v = v3.values()
    check("1 values equal version 2's json values", v == j2["values"] and j3["values"] == j2["values"])
    check("2 source sha256 equal version 2's", j3["sources"] == j2["sources"] and {k: sha(ROOT / k) for k in j3["sources"]} == j3["sources"])
    fig = v3.draw(v)
    texts = [t.get_text() for a in fig.axes for t in a.texts + [a.yaxis.label, a.xaxis.label]]
    for a in fig.axes:
        lg = a.get_legend()
        if lg:
            texts += [t.get_text() for t in lg.get_texts()]
    flat = " | ".join(texts)
    legs = [[t.get_text() for t in a.get_legend().get_texts()] for a in fig.axes if a.get_legend()]
    check("3 legend of (a) and (b) and the axis label", legs == [["Ours", "DINO-WM", "DINO-WM, one frame", r"$\Delta$ [95%]"], ["Ours", "DINO-WM", "public checkpoint (ref.)"]]
          and r"$\Delta$ = Ours $-$ DINO-WM" in texts, legs)
    check("3 no PT-C and no D-eq among the drawn texts", "PT-C" not in flat and "D-eq" not in flat, flat)
    out = TD / "t.png"
    fig.savefig(out, dpi=300)
    check("4 drawing again gives the stored PNG byte for byte", sha(out) == sha(FIGDIR / "fig_pusht_planning_v3.png") == j3["outputs"]["png"])
    a = np.asarray(Image.open(FIGDIR / "fig_pusht_planning_v3.png"))
    b = np.asarray(Image.open(FIGDIR / "fig_pusht_planning_v2.png"))
    ok_shape = a.shape == b.shape
    check("5 same size as version 2", ok_shape, (a.shape, b.shape))
    if ok_shape:
        H, W = a.shape[:2]
        ya0, ya1, xa0, xa1 = int(0.20 * H), int(0.80 * H), int(0.08 * W), int(0.51 * W)  # plot area of (a), inside the axes box
        check("5 plot area of (a) bit-equal to version 2", np.array_equal(a[ya0:ya1, xa0:xa1], b[ya0:ya1, xa0:xa1]))
        yb0, yb1, xb0, xb1 = int(0.45 * H), int(0.80 * H), int(0.66 * W), int(0.98 * W)  # lower part of (b), below the legend
        check("5 lower 60 % of (b) bit-equal to version 2", np.array_equal(a[yb0:yb1, xb0:xb1], b[yb0:yb1, xb0:xb1]))
        check("5 the legends differ from version 2 (new names drawn)", not np.array_equal(a[: int(0.19 * H)], b[: int(0.19 * H)]))
    r = [subprocess.run(["sha256sum", "-c", f], cwd=str(FIGDIR), capture_output=True, text=True) for f in ("SHA256SUMS_fig_pusht", "SHA256SUMS_fig_pusht_v2")]
    check("6 SHA256SUMS_fig_pusht and _v2 verify", all(x.returncode == 0 for x in r), r[0].stdout + r[1].stdout)
    print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
