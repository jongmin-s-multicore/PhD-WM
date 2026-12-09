"""CPU test of Paper Figure 5 version 2 (fig5_cloth42_qual_v2.py; Lab and Paper 2026-12-09; Coder0). Writes to a temporary folder. No result value is printed.
  1 wide3x5 writes .png, .pdf, .json into a fresh --out; a second run into the same --out stops (never overwritten)
  2 the json: column heads GT | DINO-WM | DINO-WM, rollout-trained | Ours | Ours, teacher-forced; internal order GT, DINO-WM, M, PT-C, R-TF as in v1
  3 the whole provenance (stored-token sha pins, decoder, frame sha256 of every model and step, all checks) equals v1's wide json
  4 the v2 PNG is bit-equal to v1's stored wide PNG from the first row's top edge downward (all tiles, the spines and the row labels); the heads above differ;
    width and the left, right and bottom edges are v1's, only the top moved up by extra_top_px whole pixels; v1's stored PNG has the sha256 sealed in SHA256SUMS_fig5
  5 the PDF embeds Computer Modern (cmr10)
  6 a wrong pinned sha8 (--tamper_check_sha8) stops with a non-zero exit and writes nothing
  7 --row 3 is refused; the rows5x3 layout is not offered (the wide layout is the only one made)
  8 v1's script, test and README and the passed figure folder are untouched: SHA256SUMS_fig5 and SHA256SUMS_paper_20261209 verify
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python -B results/paper_figures/20261209_verified/fig5_cloth42_qual/tests/test_fig5_cloth42_qual_v2.py
"""
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
FIG = HERE.parent
VER = FIG.parent
ROOT = FIG.parents[3]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
SCRIPT = FIG / "fig5_cloth42_qual_v2.py"
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), OMP_NUM_THREADS="4")
TD = Path(tempfile.mkdtemp(prefix="fig5v2_", dir=Path(os.environ.get("TMPDIR") or tempfile.gettempdir())))
FAILS, N = [], [0]
HEADS = ["GT", "DINO-WM", "DINO-WM, rollout-trained", "Ours", "Ours, teacher-forced"]
TITLE_ROWS = 40  # v1-aligned pixel rows above this hold only the column heads (the first row's top edge starts below)


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-400:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def run(*args):
    return subprocess.run([str(PY), "-B", str(SCRIPT), *[str(a) for a in args]], capture_output=True, text=True, env=ENV, cwd=str(ROOT))


def exts(base):
    return [Path(str(base) + x) for x in (".png", ".pdf", ".json")]


def sealed(path_rel):
    for line in (FIG / "SHA256SUMS_fig5").read_text().splitlines():
        h, n = line.split()
        if n == path_rel:
            return h
    return None


def main():
    base = TD / "a"
    r = run("--out", base)
    png, pdf, js = exts(base)
    check("1 wide3x5: png, pdf, json written", r.returncode == 0 and all(p.is_file() for p in (png, pdf, js)), r.stderr)
    check("1 second run into the same --out stops", run("--out", base).returncode != 0)
    if js.is_file():
        J = json.load(open(js))
        v1j = json.load(open(FIG / "out" / "fig5_cloth42_qual_wide.json"))
        check("2 column heads and order", J["column_heads"] == HEADS and J["methods_order"] == ["GT", "DINO-WM", "M", "PT-C", "R-TF"] and J["orientation"] == "wide3x5")
        check("3 provenance equals v1's wide json", J["provenance"] == v1j["provenance"])
        check("3 v1 script sha256 recorded equals the file", J["v1_script_sha256"] == v1j["script_sha256"])
        a = np.asarray(Image.open(png))
        v1p = FIG / "out" / "fig5_cloth42_qual_wide.png"
        b = np.asarray(Image.open(v1p))
        k = int(J["extra_top_px"])
        check("4 width equal and height = v1 + extra_top_px", a.shape[1] == b.shape[1] and a.shape[0] == b.shape[0] + k and a.shape[2] == b.shape[2] and k >= 0, (a.shape, b.shape, k))
        if a.shape[1] == b.shape[1] and a.shape[0] == b.shape[0] + k:
            check("4 bit-equal to v1 from the first row's top edge downward", np.array_equal(a[k + TITLE_ROWS:], b[TITLE_ROWS:]))
            check("4 the heads differ from v1 (the new names are drawn)", not np.array_equal(a[k:k + TITLE_ROWS], b[:TITLE_ROWS]))
        import hashlib
        check("4 v1's stored wide PNG is the sealed file", hashlib.sha256(v1p.read_bytes()).hexdigest() == sealed("out/fig5_cloth42_qual_wide.png"))
        check("5 pdf embeds cmr10", pdf.is_file() and b"cmr10" in pdf.read_bytes().lower())
    t = TD / "tamper"
    r = run("--tamper_check_sha8", "00000000", "--out", t)
    check("6 wrong pinned sha8 stops and writes nothing", r.returncode != 0 and not any(p.exists() for p in exts(t)))
    check("7 --row 3 is refused", run("--row", "3", "--out", TD / "r3").returncode != 0)
    check("7 rows5x3 is refused", run("--orientation", "rows5x3", "--out", TD / "rows").returncode != 0)
    p1 = subprocess.run(["sha256sum", "-c", "SHA256SUMS_fig5"], cwd=str(FIG), capture_output=True, text=True)
    p2 = subprocess.run(["sha256sum", "-c", "SHA256SUMS_paper_20261209"], cwd=str(VER), capture_output=True, text=True)
    check("8 SHA256SUMS_fig5 and SHA256SUMS_paper_20261209 verify", p1.returncode == 0 and p2.returncode == 0, p1.stdout[-300:] + p2.stdout[-300:])
    print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
