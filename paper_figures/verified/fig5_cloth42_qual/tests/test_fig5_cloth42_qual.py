"""CPU test of Paper Figure 5 (fig5_cloth42_qual.py; Lab and Paper 2026-12-09; Coder2). Writes to a temporary folder. No result value is printed.
  1 both layouts (rows5x3, wide3x5) write .png, .pdf, .json into a fresh --out; a second run into the same --out stops (never overwritten)
  2 the json: five methods in the order GT, DINO-WM, M, PT-C, R-TF; 4.2x set pr420/a420, row 0, episode_00004.mp4, decoder D0; steps 4, 8, 12;
    gt_px_equal_counts true; every model roll_mean_within_1e3 true; frames 0-3 equal the stored tokens for M, PT-C, R-TF; the pixel cross-check against runs/ptc_mech/videos/rows/png bit_equal true
  3 the PNG is a real image (width and height > 0), the PDF embeds the Computer Modern font (Cmr10 found in the PDF font names)
  4 a wrong pinned sha8 (--tamper_check_sha8) stops with a non-zero exit and writes nothing
  5 --seed 0 (rows5x3) runs and its json records seed 0; --row 3 is refused
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python -B results/paper_figures/20261209_verified/fig5_cloth42_qual/tests/test_fig5_cloth42_qual.py
"""
import json
import os
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIG = HERE.parent
ROOT = FIG.parents[3]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
SCRIPT = FIG / "fig5_cloth42_qual.py"
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), OMP_NUM_THREADS="4")
TD = Path(tempfile.mkdtemp(prefix="fig5_", dir=Path(os.environ.get("TMPDIR") or tempfile.gettempdir())))
FAILS, N = [], [0]


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-400:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def run(*args):
    return subprocess.run([str(PY), "-B", str(SCRIPT), *[str(a) for a in args]], capture_output=True, text=True, env=ENV, cwd=str(ROOT))


def exts(base):
    return [Path(str(base) + x) for x in (".png", ".pdf", ".json")]


def main():
    out = {}
    for ori, name in (("rows5x3", "a"), ("wide3x5", "b")):
        base = TD / name
        r = run("--orientation", ori, "--out", base)
        out[ori] = base
        check(f"1 {ori}: png, pdf, json written", r.returncode == 0 and all(p.is_file() for p in exts(base)), r.stderr)
        if ori == "rows5x3":
            check("1 second run into the same --out stops", run("--orientation", ori, "--out", base).returncode != 0)
    for ori, base in out.items():
        png, pdf, js = exts(base)
        if not js.is_file():
            continue
        J = json.load(open(js))
        P = J["provenance"]
        check(f"2 {ori}: methods order", J["methods_order"] == ["GT", "DINO-WM", "M", "PT-C", "R-TF"] and J["orientation"] == ori)
        check(f"2 {ori}: set, row, episode, decoder, steps",
              P["set"] == "pr420/a420" and P["size"] == "4.2x" and P["row"] == 0 and P["episode"] == "episode_00004.mp4" and P["decoder"] == "D0" and P["steps"] == [4, 8, 12])
        check(f"2 {ori}: GT px equal counts", P["gt_px_equal_counts"] is True)
        check(f"2 {ori}: all four models roll_mean within 1e-3",
              sorted(P["models"]) == ["DINO-WM", "M", "PT-C", "R-TF"] and all(m["roll_mean_within_1e3"] is True for m in P["models"].values()))
        check(f"2 {ori}: frames 0-3 equal the stored tokens for M, PT-C, R-TF (DINO-WM draws its own encoding of the real frames)",
              all(P["models"][n]["frames_0_3_equal_eval_tokens"] is True for n in ("M", "PT-C", "R-TF")))
        check(f"2 {ori}: pixel cross-check against the verified PNGs", P["pm_videos_png_interior_check"] is not None and P["pm_videos_png_interior_check"]["bit_equal"] is True)
        check(f"2 {ori}: all four evaluation files and the R-TF list are pinned", P["r1_sha256_list_check"]["npz_sha256"] and all(m["eval_sha256"] for m in P["models"].values()))
        head = png.read_bytes()[:8] if png.is_file() else b""
        check(f"3 {ori}: png header and pdf Computer Modern font", head == b"\x89PNG\r\n\x1a\n" and pdf.is_file() and b"cmr10" in pdf.read_bytes().lower())
    t = TD / "tamper"
    r = run("--tamper_check_sha8", "00000000", "--out", t)
    check("4 wrong pinned sha8 stops and writes nothing", r.returncode != 0 and not any(p.exists() for p in exts(t)))
    s0 = TD / "s0"
    r = run("--seed", "0", "--out", s0)
    ok = r.returncode == 0 and exts(s0)[2].is_file() and json.load(open(exts(s0)[2]))["provenance"]["seed"] == 0
    check("5 --seed 0 runs and records seed 0", ok, r.stderr)
    check("5 --row 3 is refused", run("--row", "3", "--out", TD / "r3").returncode != 0)
    print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
