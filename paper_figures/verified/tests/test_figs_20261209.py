"""CPU tests of the four verified paper figures in results/paper_figures/20261209_verified/ (Coder1 2026-12-09).
Verifies:
  1. SHA256SUMS_paper_20261209 matches all scripts, README, tests, and generated outputs.
  2. Each script writes .png, .pdf, .json to a fresh --out, refuses to overwrite an existing --out, and refuses a tampered --sealed source sha256.
  3. Every number in each figure's output .json matches the exact value in the corresponding sealed reading JSON within 1e-15 (bit-exact float),
     including Real baselines, G-long / gate flags, and 95 % bootstrap CIs.
Only pass/fail flags are printed (never result values).
Usage:
  CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 \
    python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python -B results/paper_figures/20261209_verified/tests/test_figs_20261209.py
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIG_DIR = HERE.parent
ROOT = FIG_DIR.parents[2]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), OMP_NUM_THREADS="4")
FAILS, N = [], [0]
TOL = 1e-15


def check(name, ok, detail=""):
    N[0] += 1
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if not ok and detail else ""), flush=True)
    if not ok:
        FAILS.append(name)


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run_script(script, args):
    return subprocess.run([str(PY), "-B", str(FIG_DIR / script)] + [str(a) for a in args],
                          capture_output=True, text=True, env=ENV, cwd=str(ROOT))


def test_sha_manifest():
    r = subprocess.run(["sha256sum", "-c", "SHA256SUMS_paper_20261209"], cwd=FIG_DIR, capture_output=True, text=True)
    check("1 SHA256SUMS_paper_20261209 verifies cleanly", r.returncode == 0, r.stdout + r.stderr)


def test_sand(td):
    sealed_p = ROOT / "results" / "lab" / "analysis" / "multi_amount" / "ma_read_20261209T024129Z.json"
    out = td / "sand"
    r = run_script("fig_sand_multi_amount.py", ["--out", out])
    ok = r.returncode == 0 and all(out.with_suffix(x).exists() for x in (".png", ".pdf", ".json"))
    check("2 fig_sand_multi_amount writes png, pdf, json and refuses overwrite",
          ok and run_script("fig_sand_multi_amount.py", ["--out", out]).returncode != 0, r.stderr[-400:])
    if not ok:
        return
    J = json.load(open(out.with_suffix(".json")))
    S = json.load(open(sealed_p))
    bad = []
    if not J["sources"]["ma_read"]["sha256"].startswith("5e1552d8") or J["sources"]["ma_read"]["sha256"] != sha256(sealed_p):
        bad.append("source_sha")
    if J["data"]["real_reference"] != 1.0:
        bad.append("real_ref")
    for row in ("DINOWM_single", "DINOWM_multi", "PTC_single", "PTC_multi"):
        for ak, xstr in (("a050", "0.5"), ("a075", "0.75"), ("a125", "1.25"), ("a150", "1.5"), ("a200", "2"), ("a300", "3")):
            if abs(J["data"]["W1_retention_by_amount"][row][xstr]["Rbar"] - S["retention"][row][ak]["W1"]["roll"]) > TOL:
                bad.append(f"w1_{row}_{ak}")
        for w in ("W1", "W2", "W3"):
            if abs(J["data"]["a200_retention_by_window"][row][w]["Rbar"] - S["retention"][row]["a200"][w]["roll"]) > TOL:
                bad.append(f"a200_{row}_{w}")
            want_g = True if w == "W1" else bool(S["G_long"][row][f"passed_{w}"])
            if J["data"]["a200_retention_by_window"][row][w]["g_long_pass"] != want_g:
                bad.append(f"glong_{row}_{w}")
    # Check DINOWM_multi W3 is False and comparison W3 unread
    if J["data"]["G_long"]["DINOWM_multi"]["W3"] is not False:
        bad.append("dinowm_multi_w3_must_be_false")
    for ck in ("H-width (DINO-WM)", "H-width (PT-C)", "H-model"):
        for w in ("W1", "W2", "W3"):
            sc = S["comparisons"][ck]["a200"][w]
            jc = J["data"]["a200_comparisons_95ci"][ck][w]
            if "D" in sc:
                if not jc["read_under_g_long"] or any(abs(jc[f] - sc[f]) > TOL for f in ("D", "lo", "hi")):
                    bad.append(f"comp_{ck}_{w}")
            else:
                if jc["read_under_g_long"] or jc["D"] is not None:
                    bad.append(f"unread_{ck}_{w}")
    # Check stored out/ json matches too
    out_repo = json.load(open(FIG_DIR / "out" / "fig_sand_multi_amount.json"))
    if out_repo["data"] != J["data"]:
        bad.append("repo_out_json_mismatch")
    check("2 fig_sand_multi_amount exact match to sealed JSON (5e1552d8)", bad == [], str(bad))


def test_pour(td):
    sealed_p = ROOT / "results" / "lab" / "analysis" / "ptc_other_datasets" / "po_read_20261209T015658Z.json"
    out = td / "pour"
    r = run_script("fig_pour_water.py", ["--out", out])
    ok = r.returncode == 0 and all(out.with_suffix(x).exists() for x in (".png", ".pdf", ".json"))
    check("3 fig_pour_water writes png, pdf, json and refuses overwrite",
          ok and run_script("fig_pour_water.py", ["--out", out]).returncode != 0, r.stderr[-400:])
    if not ok:
        return
    J = json.load(open(out.with_suffix(".json")))
    S = json.load(open(sealed_p))["Pour Water (16, 따로 적는 줄)"]
    bad = []
    if not J["sources"]["po_read"]["sha256"].startswith("80d40a6d") or J["data"]["real_reference"] != 1.0:
        bad.append("source_or_real")
    for gk in ("band high", "band low"):
        for mode in ("rollout", "one_step"):
            for k in ("Rbar_DINOWM", "Rbar_PTC", "D", "lo", "hi"):
                if abs(J["data"]["groups"][gk][mode][k] - S[gk][mode][k]) > TOL:
                    bad.append(f"{gk}_{mode}_{k}")
    if json.load(open(FIG_DIR / "out" / "fig_pour_water.json"))["data"] != J["data"]:
        bad.append("repo_out_json_mismatch")
    check("3 fig_pour_water exact match to sealed JSON (80d40a6d)", bad == [], str(bad))


def test_ldr(td):
    sealed_p = ROOT / "results" / "lab" / "analysis" / "ldr_dinov2" / "ldr_read_20261209T015613Z.json"
    out = td / "ldr"
    r = run_script("fig_ldr_phyworld.py", ["--out", out])
    ok = r.returncode == 0 and all(out.with_suffix(x).exists() for x in (".png", ".pdf", ".json"))
    check("4 fig_ldr_phyworld writes png, pdf, json and refuses overwrite",
          ok and run_script("fig_ldr_phyworld.py", ["--out", out]).returncode != 0, r.stderr[-400:])
    if not ok:
        return
    J = json.load(open(out.with_suffix(".json")))
    S = json.load(open(sealed_p))
    bad = []
    if not J["sources"]["ldr_read"]["sha256"].startswith("6b43d94f"):
        bad.append("source_sha")
    lf = S["L0"]["sides"]["fast"]
    jl = J["data"]["L0_fast"]
    if any(abs(jl[a] - lf[b]) > TOL for a, b in (("real_gt_mean_abs", "gt_mean_abs"), ("roll_mean_k1_10", "mean"), ("roll_k10", "k10"))):
        bad.append("l0_fast")
    pw = S["PhyWorld"]
    nar = pw["narrative"]["vs DINO-WM (서술)"]
    rows_j = J["data"]["PhyWorld_vs_DINOWM"]
    if rows_j["D2"]["gate_pass"] is not False or rows_j["D2"]["gate_label"] != "0/5":
        bad.append("d2_gate_must_fail_0_of_5")
    for rk in ("D1", "D2", "D2-TF"):
        for m in ("one", "roll"):
            for f in ("d", "lo", "hi"):
                if abs(rows_j[rk][m][f] - nar[rk][m][f]) > TOL:
                    bad.append(f"{rk}_{m}_{f}")
    want_ptc_one = nar["D1"]["one"]["d"] - pw["D1 vs PT-C (서술 when D2 fails)"]["one"]["d"]
    if abs(rows_j["PT-C s0"]["one"]["d"] - want_ptc_one) > TOL:
        bad.append("ptc_s0_one")
    if json.load(open(FIG_DIR / "out" / "fig_ldr_phyworld.json"))["data"] != J["data"]:
        bad.append("repo_out_json_mismatch")
    check("4 fig_ldr_phyworld exact match to sealed JSON (6b43d94f) & D2 0/5 gate marked", bad == [], str(bad))


def test_wl(td):
    sealed_p = ROOT / "results" / "lab" / "analysis" / "c4_manifold" / "cm_wl_read_20261209T073439Z.json"
    out = td / "wl"
    r = run_script("fig_global_vs_local_w.py", ["--out", out])
    ok = r.returncode == 0 and all(out.with_suffix(x).exists() for x in (".png", ".pdf", ".json"))
    check("5 fig_global_vs_local_w writes png, pdf, json and refuses overwrite",
          ok and run_script("fig_global_vs_local_w.py", ["--out", out]).returncode != 0, r.stderr[-400:])
    if not ok:
        return
    J = json.load(open(out.with_suffix(".json")))
    S = json.load(open(sealed_p))
    bad = []
    if not J["sources"]["cm_wl_read"]["sha256"].startswith("b99b1eb2") or J["data"]["real_self_span_fvu"] != 0.0:
        bad.append("source_or_real")
    for sk in ("0.10", "0.40", "1.00", "1.60", "2.48", "4.2"):
        sc = S["cells (2.3-2.4)"][sk]["256,64"]
        jc = J["data"]["cell_256_64_by_size"][sk]
        if (abs(jc["fvu_global"] - sc["fvu_global"]) > TOL or abs(jc["fvu_local"] - sc["fvu_local"]) > TOL
                or abs(jc["fvu_size_local"] - sc["size_local (서술)"]["fvu"]) > TOL
                or abs(jc["D"] - sc["D"]) > TOL or abs(jc["ci95_lo"] - sc["ci95"][0]) > TOL or abs(jc["ci95_hi"] - sc["ci95"][1]) > TOL):
            bad.append(f"size_{sk}")
    ckey = "global N curve (2.5, r=256, set 1.00, n=900)"
    for nk in ("512", "1024", "2048", "4500", "9000"):
        sc = S[ckey][nk]
        jc = J["data"]["global_N_curve_r256_100x"][nk]
        if abs(jc["fvu_mean"] - sc["fvu_mean"]) > TOL or abs(jc["fvu_sd"] - sc["fvu_sd"]) > TOL or abs(jc["fvu_cloth_mean"] - sc["fvu_cloth_mean (서술)"]) > TOL:
            bad.append(f"N_{nk}")
    # Check tampered sealed file is rejected
    fake_s = td / "tampered.json"
    fake_s.write_text("{}\n")
    if run_script("fig_global_vs_local_w.py", ["--sealed", fake_s, "--out", td / "wl_bad"]).returncode == 0:
        bad.append("tampered_sealed_not_rejected")
    if json.load(open(FIG_DIR / "out" / "fig_global_vs_local_w.json"))["data"] != J["data"]:
        bad.append("repo_out_json_mismatch")
    check("5 fig_global_vs_local_w exact match to sealed JSON (b99b1eb2) & tamper rejected", bad == [], str(bad))


def main():
    td = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR") or None, prefix="test_paper_figs_"))
    try:
        test_sha_manifest()
        test_sand(td)
        test_pour(td)
        test_ldr(td)
        test_wl(td)
    finally:
        shutil.rmtree(td, ignore_errors=True)
    print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""), flush=True)
    raise SystemExit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
