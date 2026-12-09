"""Test of Paper Figure 6 v2 (fig6_pour_early_fill_v2.py; Lab and Paper 2026-12-09; Coder2). CPU, temporary folder. Only pass / fail is printed.
  1 SHA256SUMS_fig6 holds the files and verifies; the passed SHA256SUMS_early_fill (the v1 figure and its values) unchanged
  2 png, pdf, json written into a fresh --out; a second run into the same --out stops; the png is a PNG and the pdf embeds Computer Modern only
  3 the curves (Real, Enc-Dec, DINO-WM, Ours), the t_pour medians, theta and n of every panel equal the v1 figure json (PT-C curve = Ours curve), exactly
  4 names and colors: legend Real, Enc-Dec, DINO-WM, Ours (no PT-C); DINO-WM = the grey and Ours = the teal of figures 3, 4 (mid4 figcommon ROWS B and C), DINO-WM solid;
    no orange (#b8722c) anywhere in the json; Enc-Dec is lighter and thinner than DINO-WM and not solid
  5 a changed pinned sha256 (the v1 json copied with one byte changed and named in SUMS) stops; a v1 figure json naming another values json stops
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python -B results/paper_figures/20261209_verified/fig6_pour_early_fill/tests/test_fig6_pour_early_fill_v2.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIG = HERE.parent
ROOT = FIG.parents[3]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
SCRIPT = FIG / "fig6_pour_early_fill_v2.py"
EF = ROOT / "results" / "ptc_other" / "early_fill"
MID4 = ROOT / "results" / "paper_figures" / "mid4"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="fig6_", dir=base))
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), OMP_NUM_THREADS="4")
FAILS, N = [], [0]


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-400:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def run(*args, code=None):
    cmd = [str(PY), "-B"] + (["-c", code] if code else [str(SCRIPT)]) + [str(a) for a in args]
    return subprocess.run(cmd, capture_output=True, text=True, env=ENV, cwd=str(ROOT))


def lum(h):
    r, g, b = (int(h[i:i + 2], 16) for i in (1, 3, 5))
    return 0.299 * r + 0.587 * g + 0.114 * b


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_fig6"], cwd=FIG, capture_output=True, text=True)
    check("1 SHA256SUMS_fig6 verifies", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(FIG / "SHA256SUMS_fig6") if l.strip()}
    check("1 SHA256SUMS_fig6 files", {"fig6_pour_early_fill_v2.py", "tests/test_fig6_pour_early_fill_v2.py", "README.md", "out/fig6_pour_early_fill_v2.png",
                                      "out/fig6_pour_early_fill_v2.pdf", "out/fig6_pour_early_fill_v2.json"} == names, names)
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_early_fill"], cwd=EF, capture_output=True, text=True)
    check("1 the passed SHA256SUMS_early_fill unchanged", p.returncode == 0, p.stdout[-300:])


def t2_5():
    out = TD / "v2"
    r = run("--out", out)
    ex = [Path(str(out) + x) for x in (".png", ".pdf", ".json")]
    check("2 png, pdf, json written", r.returncode == 0 and all(p.is_file() for p in ex), r.stderr[-400:])
    check("2 a second run into the same --out stops", run("--out", out).returncode != 0)
    if not all(p.is_file() for p in ex):
        return
    pdf = ex[1].read_bytes().lower()
    check("2 png header; pdf has Computer Modern fonts only", ex[0].read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and b"cmr10" in pdf and b"dejavu" not in pdf and b"helvetica" not in pdf)
    a, b = json.load(open(EF / "out" / "fig_pour_early_fill.json")), json.load(open(ex[2]))
    V = json.load(open(EF / "out" / "early_fill_values.json"))
    bad = []
    for g in ("ind", "low", "high"):
        A, B = a["panels"][g], b["panels"][g]
        c1, c2 = A["mean_curves_steps_4_59"], B["mean_curves_steps_4_59"]
        for old, new in (("Real", "Real"), ("Enc-Dec", "Enc-Dec"), ("DINO-WM", "DINO-WM"), ("PT-C", "Ours")):
            if c1[old] != c2[new]:
                bad.append((g, new))
        if (A["Real_t_pour_median"], A["theta_mean_px"], A["steps"]) != (B["Real_t_pour_median"], B["theta_mean_px"], B["steps"]) or B["n"] != V["groups"][g]["episodes_total"]:
            bad.append((g, "scalars"))
    check("3 curves, t_pour medians, theta, n equal the v1 figure json", bad == [], bad)
    sys.path.insert(0, str(MID4))
    import figcommon as MF
    names = b["legend_names"]
    check("4 legend names Real, Enc-Dec, DINO-WM, Ours (no PT-C)", list(names.values()) == ["Real", "Enc-Dec", "DINO-WM", "Ours"] and "PT-C" not in names.values())
    col = b["colors"]
    check("4 DINO-WM and Ours colors equal figures 3, 4; Real black", col["DINO-WM"] == MF.ROWS["B"]["color"] and col["Ours"] == MF.ROWS["C"]["color"] and col["Real"] == MF.ROWS["Real"]["color"], col)
    ls, lw = b["linestyles"], b["linewidths"]
    check("4 DINO-WM, Ours, Real solid; Enc-Dec not solid", ls["DINO-WM"] == "-" and ls["Ours"] == "-" and ls["Real"] == "-" and ls["Enc-Dec"] != "-", ls)
    check("4 Enc-Dec lighter and thinner than DINO-WM", lum(col["Enc-Dec"]) > lum(col["DINO-WM"]) + 20 and lw["Enc-Dec"] < lw["DINO-WM"], (col, lw))
    check("4 no orange in the json", "#b8722c" not in json.dumps(b).lower())
    # 5 tamper: a copy of the SUMS that names a changed v1 json stops the loader
    code = ("import sys, shutil; sys.path.insert(0, sys.argv[1]); import fig6_pour_early_fill_v2 as M\n"
            "from pathlib import Path\n"
            "t = Path(sys.argv[2]); t.write_bytes(M.V1_JSON.read_bytes().replace(b'fig_pour_early_fill', b'fig_pour_early_filX', 1))\n"
            "M.V1_JSON = t\n"
            "try:\n    M.pinned(t); print('RESULT no-stop')\nexcept (SystemExit, ValueError):\n    print('RESULT stopped')\n")
    r = run(str(FIG), str(TD / "tampered.json"), code=code)
    check("5 a changed v1 figure json stops", "RESULT stopped" in r.stdout, r.stdout[-200:] + r.stderr[-300:])
    code = ("import sys, json; sys.path.insert(0, sys.argv[1]); import fig6_pour_early_fill_v2 as M\n"
            "from pathlib import Path\n"
            "J = json.load(open(M.V1_JSON)); J['values_json_sha256'] = '0' * 64\n"
            "p = Path(sys.argv[2]); p.write_text(json.dumps(J)); M.pinned = lambda path: M.F.sha256(path)\n"
            "M.V1_JSON = p\n"
            "try:\n    M.load(); print('RESULT no-stop')\nexcept SystemExit:\n    print('RESULT stopped')\n")
    r = run(str(FIG), str(TD / "other_values.json"), code=code)
    check("5 a v1 figure json naming another values json stops", "RESULT stopped" in r.stdout, r.stdout[-200:] + r.stderr[-300:])


try:
    for t in (t1, t2_5):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
