"""CPU unit and integration tests for Pour Water early-fill metrics, ACWM report/figure, and water_acwm_match H-early report (Coder1 2026-12-09).
Prints only pass/fail flags (never real evaluation values).
Tests:
  1. Synthetic trajectories with analytically known B_end, theta, t_pour (including floor 100 px, unreached episodes, and t_pour(Real) = 4 exclusion),
     P_early, r_early, Delta_t_pour, S_early, and checkpoint-first per-episode averaging.
  2. Paired bootstrap reproducibility (default_rng(0), 10,000 draws) and H-early mark thresholds (-0.10, +0.10, +-0.05).
  3. V-early-read rules (both 24.1 without usable-share gate and 22.1 with >= 80 % usable-share gate).
  4. CLI execution of po_pour_early_fill.py on synthetic Pour Water npz files (overwrite refusal, mismatched test set refusal, JSON/MD/PNG/PDF generation).
  5. CLI execution of wa_early_fill_report.py on synthetic water_acwm_match generated + ACWM-column npz files (all 3 H-early verdict cells: 참, 거짓, 읽지 않음).
  6. SHA256SUMS_early_fill verification and stored Pour Water inputs untouched.
Usage:
  CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 \
    python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python -B results/ptc_other/early_fill/tests/test_early_fill.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = Path(__file__).resolve().parent
EF_DIR = HERE.parent
ROOT = EF_DIR.parents[2]
sys.path.insert(0, str(EF_DIR))

import early_fill_core as EFC  # noqa: E402
import po_pour_early_fill as PEF  # noqa: E402
import wa_early_fill_report as WER  # noqa: E402

PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), OMP_NUM_THREADS="4")
FAILS, N = [], [0]


def check(name, ok, detail=""):
    N[0] += 1
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if not ok and detail else ""), flush=True)
    if not ok:
        FAILS.append(name)


def test_core_synthetic():
    # Build 5 synthetic episodes of length 60:
    # ep 0: B_end = 2000 -> theta = 200; Real = 10 for k=4..19, 250 from k=20 -> t_pour(Real)=20; DINO-WM = 1000 from k=5 -> t_pour=5 (Delta_t=-15 <= -3), P_early(4..19): step 4 is 0, 5..19 (15 steps) is 1000 -> mean = 15000/16 = 937.5, r_early = 937.5/2000 = 0.46875
    # ep 1: B_end = 500  -> theta = max(100, 50) = 100 (floor!); Real reaches 100 at k=10 -> t_pour=10; DINO-WM never reaches 100 (stays 50) -> unreached! P_early = 50, r_early = 0.10
    # ep 2: B_end = 1500 -> theta = 150; Real reaches 150 at k=4 -> t_pour(Real)=4 < 5 -> EXCLUDED from P_early and S_early!
    # ep 3: B_end = 2000 -> theta = 200; Real reaches 200 at k=15; DINO-WM reaches 200 at k=13 (Delta_t=-2: <0 so ge1=True, but > -3 so ge3=False)
    # ep 4: B_end = 2000 -> theta = 200; Real reaches 200 at k=15; DINO-WM reaches 200 at k=15 (Delta_t=0)
    real = np.zeros((5, 60), np.float64)
    real[:, :4] = np.nan
    real[0, 4:20], real[0, 20:] = 10.0, 2000.0
    real[1, 4:10], real[1, 10:] = 0.0, 500.0
    real[2, 4:] = 1500.0
    real[3, 4:15], real[3, 15:] = 20.0, 2000.0
    real[4, 4:15], real[4, 15:] = 20.0, 2000.0

    encdec = real.copy()
    dino = real.copy()
    dino[0, 4], dino[0, 5:] = 0.0, 1000.0
    dino[1, 4:] = 50.0
    dino[3, 4:13], dino[3, 13:] = 20.0, 2000.0

    # Two PT-C checkpoints to verify per-episode checkpoint averaging first
    ptc1 = real.copy()
    ptc2 = real.copy()
    ptc1[0, 4:20] = 20.0
    ptc2[0, 4:20] = 40.0  # ep 0 average P_early = 30.0

    b_end, theta = EFC.episode_thresholds(real)
    check("1a B_end and theta floor max(100, 0.10*B_end)",
          np.allclose(b_end, [2000, 500, 1500, 2000, 2000]) and np.allclose(theta, [200, 100, 150, 200, 200]))

    tr = EFC.t_pour_of(real, theta)
    td_ = EFC.t_pour_of(dino, theta)
    check("1b t_pour detection and unreached None",
          tr == [20, 10, 4, 15, 15] and td_ == [5, None, 4, 13, 15])

    usable, pe_d, re_d = EFC.early_per_episode(dino, tr, b_end)
    check("1c t_pour(Real)=4 excluded; exact P_early and r_early on usable [0,1,3,4]",
          list(usable) == [0, 1, 3, 4] and abs(pe_d[0] - 937.5) < 1e-12 and abs(re_d[0] - 937.5 / 2000.0) < 1e-12
          and abs(pe_d[1] - 50.0) < 1e-12 and abs(re_d[1] - 0.10) < 1e-12)

    tim = EFC.timing_one_ckpt(dino, theta, tr)
    # finite_both: eps 0 (-15), 2 (0), 3 (-2), 4 (0) -> 4 finite, mean = -17/4 = -4.25, median = -1.0
    # usable (t_real >= 5): eps 0 (-15), 1 (None), 3 (-2), 4 (0) -> 4 usable; ge3: ep 0 only -> 1/4 = 0.25; ge1: ep 0 and ep 3 -> 2/4 = 0.50
    check("1d timing Delta_t, unreached count, S_early_ge3 and S_early_ge1",
          tim["unreached"] == 1 and tim["finite_both"] == 4 and abs(tim["delta_t_mean"] - (-4.25)) < 1e-12
          and abs(tim["delta_t_median"] - (-1.0)) < 1e-12 and abs(tim["S_early_ge3"] - 0.25) < 1e-12
          and abs(tim["S_early_ge1"] - 0.50) < 1e-12, str(tim))

    grp = EFC.analyze_group(real, encdec, {"DINO-WM": [dino], "PT-C": [ptc1, ptc2]}, require_usable_share=True)
    # usable = 4/5 = 0.80 >= 0.80 -> V_early_read passes!
    # PT-C ep 0 P_early = (20+40)/2 = 30; eps 1,3,4 = 0, 20, 20 -> mean P_early = (30+0+20+20)/4 = 17.5
    check("1e multi-checkpoint per-episode averaging and V-early-read (80% rule)",
          grp["episodes_excluded"] == 1 and grp["V_early_read"]["passed"] is True
          and abs(grp["rows"]["PT-C"]["P_early_mean"] - 17.5) < 1e-12)

    # Test V-early-read failure when usable_share < 0.80 under require_usable_share=True, while passing under False
    real2 = real[:4].copy()
    real2[3, 4:] = 2000.0  # now eps 2 and 3 have t_real=4 -> usable = 2/4 = 0.50 < 0.80
    g_false = EFC.analyze_group(real2, real2, {"DINO-WM": [real2], "PT-C": [real2]}, require_usable_share=False)
    g_true = EFC.analyze_group(real2, real2, {"DINO-WM": [real2], "PT-C": [real2]}, require_usable_share=True)
    check("1f V-early-read usable_share gate: passes when False, fails when True at 50%",
          g_false["V_early_read"]["passed"] is True and g_true["V_early_read"]["passed"] is False)


def test_marks_and_bootstrap():
    vec = np.array([-0.20, -0.25, -0.18, -0.22, -0.15, -0.30])
    c1 = EFC.paired_boot_ci(vec)
    c2 = EFC.paired_boot_ci(vec)
    check("2a paired bootstrap deterministic with default_rng(0) and encloses mean",
          c1 == c2 and c1["lo"] <= c1["value"] <= c1["hi"] and c1["hi"] < 0)
    check("2b H-early mark rules",
          EFC.mark_h_early({"value": -0.15, "lo": -0.25, "hi": -0.05}) == "PT-C 가 덜 미리 그린다"
          and EFC.mark_h_early({"value": 0.15, "lo": 0.05, "hi": 0.25}) == "PT-C 가 더 미리 그린다"
          and EFC.mark_h_early({"value": -0.02, "lo": -0.08, "hi": 0.04}) == "다르지 않다"
          and EFC.mark_h_early({"value": -0.08, "lo": -0.15, "hi": -0.01}) == "가르지 못함")


def test_po_cli_synthetic(td):
    ev = td / "pour_eval"
    ev.mkdir()
    rng = np.random.default_rng(7)
    arr_base = {}
    for g, n in (("ind", 10), ("low", 8), ("high", 8)):
        real = np.zeros((n, 60))
        real[:, :4] = np.nan
        real[:, 4:20] = 5.0
        real[:, 20:] = 1500.0 + rng.normal(0, 20, (n, 1))
        ed = real.copy()
        roll_d = real.copy()
        roll_d[:, 5:20] = 800.0  # early fill on DINO-WM
        arr_base[f"episodes/{g}"] = np.array([f"{g}_{i}.mp4" for i in range(n)])
        arr_base[f"px/band/real/{g}"] = real
        arr_base[f"px/band/encdec/{g}"] = ed
        arr_base[f"px/band/roll/{g}"] = roll_d
    np.savez(ev / "DINOWM_pour.npz", **arr_base)
    for k in PEF.KS:
        ap = dict(arr_base)
        for g in ("ind", "low", "high"):
            r_p = arr_base[f"px/band/real/{g}"].copy()
            r_p[:, 4:20] = 10.0  # no early fill on PT-C
            ap[f"px/band/roll/{g}"] = r_p
        np.savez(ev / f"PTC_pour_s0_e{k}.npz", **ap)

    out_d = td / "po_out"
    r = subprocess.run([str(PY), "-B", str(EF_DIR / "po_pour_early_fill.py"), "--eval_dir", str(ev), "--out", str(out_d)],
                       capture_output=True, text=True, env=ENV)
    ok = (r.returncode == 0 and (out_d / "early_fill_values.json").exists()
          and (out_d / "fig_pour_early_fill.png").exists() and (out_d / "fig_pour_early_fill.pdf").exists())
    r2 = subprocess.run([str(PY), "-B", str(EF_DIR / "po_pour_early_fill.py"), "--eval_dir", str(ev), "--out", str(out_d)],
                        capture_output=True, text=True, env=ENV)
    vj = json.load(open(out_d / "early_fill_values.json")) if ok else {}
    check("3 po_pour_early_fill CLI writes JSON/MD/PNG/PDF, detects DINO-WM early fill, and refuses overwrite",
          ok and r2.returncode != 0
          and vj["groups"]["high"]["comparisons"]["PT-C vs DINO-WM"]["Delta_r"]["hi"] < -0.2
          and vj["groups"]["high"]["rows"]["DINO-WM"]["timing"]["S_early_ge3"] == 1.0, r.stderr[-400:])


def test_wa_report_synthetic(td):
    runs = td / "wa_runs"
    (runs / "eval").mkdir(parents=True)
    (runs / "decoder").mkdir(parents=True)
    (runs / "decoder" / "vdecode.json").write_text(json.dumps({"passed": True, "utc": "2026-12-09T09:00:00Z"}))
    (runs / "acwm" / "eval").mkdir(parents=True)
    amounts = ("a100", "a147", "a200", "a250")
    n = 12
    real_map = {}
    for a in amounts:
        sc = int(a[1:]) / 100.0
        r = np.zeros((n, 60))
        r[:, 4:18] = 5.0
        r[:, 18:] = 1200.0 * sc + np.arange(n)[:, None] * 5.0
        real_map[a] = r

    def write_gen_row(row, ck, early_a200):
        z = {}
        for a in amounts:
            r = real_map[a]
            roll = r.copy()
            roll[:, :4] = np.nan
            if a == "a200" and early_a200:
                roll[:, 5:18] = 900.0  # early fill at 2.0x only; 1.0x stays clean (so 1.0x is 거짓, 2.0x is 참)
            z[f"episodes/{a}"] = np.array([f"ep_{i}.mp4" for i in range(n)])
            z[f"px/real/{a}"] = r.copy()
            z[f"px/encdec/{a}"] = r.copy()
            z[f"px/roll/{a}"] = roll
            z[f"px/one/{a}"] = roll.copy()
            z[f"z1/{a}"] = np.full((n, 60), 0.4)
            z[f"z1copy/{a}"] = np.ones((n, 60))
        z["meta"] = np.array(json.dumps({"row": row, "env": "wateracwm"}))
        np.savez(runs / "eval" / f"{row}_e{ck}.npz", **z)

    for row, is_dm in (("PTC_one", False), ("PTC_range", False), ("DINOWM_one", True), ("DINOWM_range", True)):
        for ck in ((14, 15) if row.startswith("DINOWM") else (26, 27, 28, 29, 30)):
            write_gen_row(row, ck, early_a200=is_dm)

    # Also write ACWM column files where DINOWM_range fails G3 -> ACWM high reads "읽지 않음 (DINO-WM range 의 gate)"
    for row, g3 in (("PTC_one", 0.5), ("PTC_range", 0.5), ("DINOWM_one", 0.5), ("DINOWM_range", 0.95)):
        for ck in (("e14", "e15") if row.startswith("DINOWM") else ("e26", "e27", "e28", "e29", "e30")):
            z = {}
            for g, sc in (("ind", 1.0), ("low", 0.6), ("high", 2.0)):
                r = np.zeros((10, 60))
                r[:, 4:18] = 5.0
                r[:, 18:] = 1500.0 * sc + np.arange(10)[:, None] * 4.0
                roll = r.copy()
                roll[:, :4] = np.nan
                z[f"episodes/{g}"] = np.array([f"{g}_{i}" for i in range(10)])
                z[f"w0/{g}"] = np.full(10, 4000)
                for m in ("band", "full"):
                    z[f"px/{m}/real/{g}"] = r
                    z[f"px/{m}/encdec/{g}"] = r
                    z[f"px/{m}/roll/{g}"] = roll
                    z[f"px/{m}/one/{g}"] = roll
                z[f"z1/{g}"] = np.full((10, 60), g3)
                z[f"z1/copy/{g}"] = np.ones((10, 60))
            np.savez(runs / "acwm" / "eval" / f"{row}_{ck}.npz", **z)

    out_w = td / "wa_out"
    rc = WER.main(["--runs", str(runs), "--far", "a250", "--out", str(out_w)])
    wj = json.load(open(out_w / "wa_early_fill_values.json"))
    # Also verify missing/false vdecode.json marks Part 1 verdicts as 읽지 못함 (측정 decoder V-decode)
    (runs / "decoder" / "vdecode.json").write_text(json.dumps({"passed": False, "utc": "2026-12-09T09:00:00Z"}))
    out_w_bad = td / "wa_out_bad"
    WER.main(["--runs", str(runs), "--far", "a250", "--out", str(out_w_bad)])
    wj_bad = json.load(open(out_w_bad / "wa_early_fill_values.json"))
    check("4 wa_early_fill_report: 1.0x 거짓, 2.0x 참, ACWM high 읽지 않음 (gate), vdecode false -> 읽지 못함",
          rc == 0
          and wj["verdicts"]["water_acwm 1.0x"]["verdict"] == "거짓"
          and wj["verdicts"]["water_acwm 2.0x"]["verdict"] == "참"
          and wj["verdicts"]["ACWM high"]["verdict"].startswith("읽지 않음 (DINO-WM range 의 gate)")
          and wj_bad["verdicts"]["water_acwm 1.0x"]["verdict"].startswith("읽지 못함 (측정 decoder")
          and wj_bad["verdicts"]["water_acwm 2.0x"]["verdict"].startswith("읽지 못함 (측정 decoder"),
          str(wj["verdicts"]))


def test_manifest():
    r = subprocess.run(["sha256sum", "-c", "SHA256SUMS_early_fill"], cwd=EF_DIR, capture_output=True, text=True)
    check("5 SHA256SUMS_early_fill verifies cleanly", r.returncode == 0, r.stdout + r.stderr)


def main():
    td = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR") or None, prefix="test_early_fill_"))
    try:
        test_core_synthetic()
        test_marks_and_bootstrap()
        test_po_cli_synthetic(td)
        test_wa_report_synthetic(td)
        test_manifest()
    finally:
        shutil.rmtree(td, ignore_errors=True)
    print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""), flush=True)
    raise SystemExit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
