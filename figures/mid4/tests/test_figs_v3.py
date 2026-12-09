"""Test of the v3 mid4 paper figures with the R-TF row of three seeds (r1row_v3.py, fig_size_readout_v3.py, fig_u_k_v3.py; Paper 2026-12-09; Coder2). CPU, temporary
folder. Only pass / fail is printed.
  1 SHA256SUMS_paper_mid4_v3 holds the new files; the passed v1 and v2 sets and the passed mid4 report sets unchanged
  2 checked_files: the 15 R1 files have the sha256 of Hardware's lists; a list with a changed hash stops
  3 figure 3 v3: B, M, C values equal those of the v2 figure's json (legend names aside); r1_check passed; R-TF has the 11 sizes with seeds 0, 1, 2; the legend names are
    DINO-WM, "DINO-WM, rollout-trained", Ours, "Ours, teacher-forced"; R-TF in range equals exp(mean ln(sum roll / sum enc-dec)) from the npz and vread.npz per seed
    and in the mean; R-TF out of range u = g / d (seed values and mean) equals the Analyst's readings (small: reading_r1seeds_small 392e9073 json, large: pm_r1seeds json
    of result.md 19.1) within 1e-12
  4 figure 4 v3: B, M, C equal the v2 figure's json; R-TF u(k) per seed and in the mean equals -ln(sum roll / sum enc-dec) / d per step computed here from the npz
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/paper_figures/mid4/tests/test_figs_v3.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FIG = HERE.parent
ROOT = FIG.parents[2]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
R1DIR = ROOT / "runs" / "ptc_mech" / "eval"
VREAD = ROOT / "runs" / "lc6_patch" / "stage0" / "vread.npz"
M4F = ROOT / "runs" / "cloth_mid4" / "report_f" / "m4f_values.json"
AN = ROOT / "results" / "lab" / "analysis" / "ptc_mechanism"
SMALL = AN / "pm_r1seeds_small_20261209T104539Z.json"
LARGE = AN / "pm_r1seeds_20261209T015017Z.json"
LABEL = "Ours, teacher-forced"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="paper_mid4_v3_", dir=base))
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), OMP_NUM_THREADS="4")
FAILS, N = [], [0]
IN = {"nine/a060": "0.6", "nine/a080": "0.8", "nine/ind": "1", "nine/a125": "1.25", "nine/a160": "1.6"}
OUT = {"ln1/a010": "0.1", "nine/a026": "0.26", "nine/a040": "0.4", "nine/a200": "2", "nine/a248": "2.48", "pr420/a420": "4.2"}
READ_KEY = {"0.1": "0.10", "0.26": "0.26", "0.4": "0.40", "2": "2.00", "2.48": "2.48", "4.2": "4.2"}
OLD = {"DINO-WM": "DINO-WM", "M (DINO-WM + PT-C recipe)": "DINO-WM, rollout-trained", "PT-C": "Ours"}


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-500:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def run(script, args):
    return subprocess.run([str(PY), "-B", str(FIG / script)] + [str(a) for a in args], capture_output=True, text=True, env=ENV, cwd=str(ROOT))


def renamed(rows):
    """the v2 rows dict keyed by the v3 legend names"""
    return {OLD[k]: v for k, v in rows.items()}


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_paper_mid4_v3", "SHA256SUMS_paper_mid4_v2", "SHA256SUMS_paper_mid4"], cwd=FIG, capture_output=True, text=True)
    check("1 sha256 of the v3 set and the passed v1, v2 sets", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(FIG / "SHA256SUMS_paper_mid4_v3") if l.strip()}
    want = {"r1row_v3.py", "fig_size_readout_v3.py", "fig_u_k_v3.py", "tests/test_figs_v3.py", "README_v3.md"}
    check("1 SHA256SUMS_paper_mid4_v3 files", want <= names, names)
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_m4_stage2", "SHA256SUMS_m4_f"], cwd=ROOT / "results" / "cloth_mid4", capture_output=True, text=True)
    check("1 the passed mid4 report sets unchanged", p.returncode == 0)


def t2():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import r1row_v3 as R\n"
            "assert len(R.checked_files()) == 15\n"
            "from pathlib import Path\n"
            "orig = R.list_path(2); txt = open(orig).read()\n"
            "h = [l.split()[0] for l in txt.splitlines() if 'R1_s2_e28.npz' in l][0]\n"
            "bad = Path(sys.argv[2]); bad.write_text(txt.replace(h, h[:-1] + ('0' if h[-1] != '0' else '1')))\n"
            "R.list_path = lambda s: bad if s == 2 else orig if s == 2 else R.LISTS / f'R1_s{s}_eval.sha256'\n"
            "try:\n    R.checked_files(); print('RESULT no-stop')\nexcept SystemExit:\n    print('RESULT stopped')\n")
    p = subprocess.run([str(PY), "-c", code, str(FIG), str(TD / "bad.sha256")], capture_output=True, text=True, env=ENV, cwd=str(ROOT))
    check("2 the 15 R1 files match the lists; a changed hash stops", p.returncode == 0 and "RESULT stopped" in p.stdout, p.stderr[-300:] + p.stdout[-200:])


def own_sums(seed, s, k0, k1):
    v = np.load(VREAD, allow_pickle=False)
    out = []
    for j in (26, 27, 28, 29, 30):
        z = np.load(R1DIR / f"R1_s{seed}_e{j}.npz", allow_pickle=False)
        out.append((z[f"px/roll/{s}"], v[f"px_pair/{s}"]))
    return out


def g_steps(seed, s, sg):
    return np.mean([[sg * np.log(r[:, k].sum() / e[:, k].sum()) for k in range(4, 13)] for r, e in own_sums(seed, s, 4, 13)], 0)


def t3():
    p2 = run("fig_size_readout_v2.py", ["--out", TD / "v2"])
    p = run("fig_size_readout_v3.py", ["--out", TD / "v3"])
    ok = p2.returncode == 0 and p.returncode == 0 and (TD / "v3.png").exists() and (TD / "v3.pdf").exists()
    check("3 figure 3 v3 written", ok, p.stderr[-400:])
    if not ok:
        return
    a, b = json.load(open(TD / "v2.json")), json.load(open(TD / "v3.json"))
    check("3 B, M, C equal the v2 figure", renamed(a["rows"]) == b["rows"])
    check("3 r1_check passed", b["r1_check"]["passed"] is True)
    check("3 legend names", b["legend_names"] == {"B": "DINO-WM", "M": "DINO-WM, rollout-trained", "C": "Ours", "R-TF": LABEL})
    row = b[LABEL]
    check("3 R-TF has the 11 sizes with seeds 0, 1, 2", len(row) == 11 and all(sorted(v["seeds"]) == ["0", "1", "2"] for v in row.values()), sorted(row))
    v = np.load(VREAD, allow_pickle=False)
    bad = []
    for s, x in IN.items():
        per = []
        for seed in (0, 1, 2):
            lv = [np.log(r[:, 4:13].sum() / e[:, 4:13].sum()) for r, e in own_sums(seed, s, 4, 13)]
            per.append(np.exp(np.mean(lv)))
            if abs(row[x]["seeds"][str(seed)]["value"] - per[-1]) > 1e-9:
                bad.append((s, seed))
        if abs(row[x]["mean"] - np.exp(np.mean(np.log(per)))) > 1e-9:
            bad.append((s, "mean"))
    check("3 R-TF in range equals the own computation (seeds and mean)", bad == [], bad)
    V = json.load(open(M4F))
    J = {"small": json.load(open(SMALL)), "large": json.load(open(LARGE))}
    bad, worst = [], 0.0
    for s, x in OUT.items():
        d = V["sizes"][s]["d"]["value"]
        if x in ("0.1", "0.26", "0.4"):
            rd = J["small"]["sizes"][READ_KEY[x]]
            ref_u, ref_seed = rd["rows"]["R1"]["u"], rd["rows"]["R1"]["seed_values"]
        else:
            rr = J["large"]["rows_60.2"][READ_KEY[x]]["R1"]
            ref_u, ref_seed = rr["u"], rr["seed_values"]
        diffs = [abs(row[x]["mean_g"] / d - ref_u)] + [abs(row[x]["seeds"][k]["g"] / d - ref_seed[k]) for k in ("0", "1", "2")]
        worst = max(worst, max(diffs))
        if max(diffs) > 1e-12:
            bad.append((s, max(diffs)))
    check("3 R-TF out of range u equals the Analyst's readings within 1e-12", bad == [], bad)


def t4():
    p2 = run("fig_u_k_v2.py", ["--out", TD / "u2"])
    p = run("fig_u_k_v3.py", ["--out", TD / "u3"])
    ok = p2.returncode == 0 and p.returncode == 0 and (TD / "u3.png").exists() and (TD / "u3.pdf").exists()
    check("4 figure 4 v3 written", ok, p.stderr[-400:])
    if not ok:
        return
    a, b = json.load(open(TD / "u2.json")), json.load(open(TD / "u3.json"))
    check("4 B, M, C equal the v2 figure", all(renamed(a["panels"][s]["rows"]) == b["panels"][s]["rows"] for s in ("a420", "a248")))
    check("4 legend names", b["legend_names"] == {"B": "DINO-WM", "M": "DINO-WM, rollout-trained", "C": "Ours", "R-TF": LABEL})
    bad = []
    for short, s in (("a420", "pr420/a420"), ("a248", "nine/a248")):
        P = b["panels"][short]
        R = P[LABEL]
        per = {str(k): g_steps(k, s, -1.0) / P["d"] for k in (0, 1, 2)}
        for k, want in per.items():
            if len(R["seeds"][k]) != 9 or np.max(np.abs(np.array(R["seeds"][k]) - want)) > 1e-9:
                bad.append((short, k))
        if np.max(np.abs(np.array(R["mean"]) - np.mean(list(per.values()), 0))) > 1e-9:
            bad.append((short, "mean"))
    check("4 R-TF u(k) per seed and mean equals the own computation", bad == [], bad)


try:
    for t in (t1, t2, t3, t4):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
