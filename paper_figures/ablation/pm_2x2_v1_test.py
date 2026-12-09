"""Analyst: synthetic tests of pm_2x2_v1.py (no real values). Usage: python -I pm_2x2_v1_test.py SCRATCH_DIR
Builds fake COUNTS, vread, stored C files, R1 / R1b / E3 seed files, eye files under SCRATCH_DIR, points the module's path constants there and runs
eight cases with asserts. Prints PASSED lines."""
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np

W = Path(sys.argv[1])
W.mkdir(parents=True, exist_ok=True)
H = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("pm2", H / "pm_2x2_v1.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
rng = np.random.default_rng(3)
n = 20
SETS = M.IN + list(M.OOR)
size = {"nine/a060": .6, "nine/a080": .8, "nine/ind": 1., "nine/a125": 1.25, "nine/a160": 1.6, "nine/a200": 2., "nine/a248": 2.48, "pr420/a420": 4.2}
real = {s: 2000 * size[s] * (1 + 0.05 * rng.standard_normal((n, 13))) for s in SETS}
(W / "lc").mkdir(exist_ok=True)
(W / "lc" / "stage0").mkdir(exist_ok=True)
np.savez(W / "lc" / "counts.npz", **{f"px/{s}": real[s] for s in SETS})
np.savez(W / "lc" / "stage0" / "vread.npz", **{f"px_pair/{s}": real[s] * 1.0 for s in SETS})


def pred(s, keep):
    a = size[s]
    t = a if a <= 1.6 else 1.6 * (a / 1.6) ** keep
    return real[s] * t / a


def ck(keep, bias=1.0, z1=0.5, jit=0.0):
    d = {}
    for s in SETS:
        d[f"px/roll/{s}"] = pred(s, keep) * (bias if s in M.IN else 1.0) * (1 + jit * rng.standard_normal((n, 13)))
        d[f"z1/{s}"] = np.full((n, 13), z1)
        d[f"z1/copy/{s}"] = np.ones((n, 13))
    return d


E4M = W / "e4m"
E4M.mkdir(exist_ok=True)
CKEEP = 0.70
for s_ in (0, 1, 2):
    for k in M.KS:
        np.savez(E4M / f"PTC_s{s_}_e{k}.npz", **ck(CKEEP + 0.01 * s_, jit=0.002))
M.P = types.SimpleNamespace(COUNTS=W / "lc" / "counts.npz", RUNS=W / "lc")
M.E4M = E4M


def case(name, spec_rows, eye_bad=None, div=None, z1_bad=None, bias=None):
    """spec_rows: {row: (keep, [seeds])}; bias: {row: factor}"""
    RUNS = W / f"runs_{name}"
    (RUNS / "eval").mkdir(parents=True, exist_ok=True)
    eye, e2d = {}, W / f"eye2_{name}"
    e2d.mkdir(exist_ok=True)
    bias = bias or {}
    for row, (keep, seeds) in spec_rows.items():
        for sd in seeds:
            for k in M.KS:
                z1 = 0.95 if z1_bad == (row, sd) else 0.5
                np.savez(RUNS / "eval" / f"{row}_s{sd}_e{k}.npz", **ck(keep + 0.005 * sd, bias=bias.get(row, 1.0), z1=z1, jit=0.002))
            bad = eye_bad == (row, sd)
            cks = {f"{row}_s{sd}_e{k}": {"pass": True} for k in M.KS}
            ekey = row if sd == 0 else f"{row}s{sd}"
            eye[ekey] = {"utc": "2026-12-09T13:00:00Z", "checkpoints": cks}
            cks2 = {l: {"pass": (not (bad and l.endswith("_e26")))} for l in cks}
            (e2d / f"vframe_eye2_{row}_s{sd}.json").write_text(json.dumps({"locked_utc": "2026-12-09T12:55:00Z", "checkpoints": cks2}))
    if div is not None:
        r_, s_ = div
        (RUNS / f"{r_.lower()}_s{s_}").mkdir(exist_ok=True)
        (RUNS / f"{r_.lower()}_s{s_}" / f"{r_}_DIVERGED").write_text("")
    (W / f"eye_{name}.json").write_text(json.dumps(eye))
    out = W / f"o_{name}.json"
    sys.argv = ["x", str(RUNS), str(out), "--eye", str(W / f"eye_{name}.json"), "--eye2-dir", str(e2d), "--draws", "300"]
    M.PROB.clear()
    try:
        M.main()
    except SystemExit:
        pass
    return json.load(open(out))


ALL = [0, 1, 2]
# keep k gives u = 1 - k (4.2x): R1 u 0.15, R1b u 0.55, C and E3 u 0.30. full: R1b moves much more than R1; E3 as C (no p effect in rollout) -> H-tf-p 참, H-tf-p-only 참
r = case("full", {"R1": (0.85, ALL), "R1b": (0.45, ALL), "E3": (0.70, ALL)})
assert r["passing_seeds"] == {"R1": [0, 1, 2], "R1b": [0, 1, 2], "E3": [0, 1, 2], "C": [0, 1, 2]}, r["passing_seeds"]
assert r["marks_4.2"]["R1b vs R1"] == "R1b 가 더 옮긴다", r["marks_4.2"]
assert r["marks_4.2"]["E3 vs C"] == "다르지 않다", r["marks_4.2"]
assert r["verdicts"] == {"H-tf-p": "참", "H-tf-p-only": "참"}, r["verdicts"]
assert "(cloth mid4, 세 seed" in r["sentences"]["H-tf-p"], r["sentences"]
assert r["predictions"]["46 new runs (E3 s2, R1b s1, R1b s2) pass the gate"] is True
assert r["predictions"]["47 H-tf-p 참"] is True and r["predictions"]["48 H-tf-p-only 참"] is True
assert r["record_problems"] == []
print("PASSED full", r["marks_4.2"], r["verdicts"])

# same: R1b like R1 -> both 거짓
r = case("same", {"R1": (0.85, ALL), "R1b": (0.85, ALL), "E3": (0.70, ALL)})
assert r["verdicts"]["H-tf-p"] == "거짓" and r["verdicts"]["H-tf-p-only"] == "거짓", r["verdicts"]
assert r["predictions"]["47 H-tf-p 참"] is False
print("PASSED same", r["marks_4.2"], r["verdicts"])

# both rows gain from p removal equally: E3 vs C 더 옮긴다 -> H-tf-p-only 거짓, H-tf-p 참
r = case("both", {"R1": (0.85, ALL), "R1b": (0.45, ALL), "E3": (0.30, ALL)})
assert r["marks_4.2"]["E3 vs C"] == "E3 가 더 옮긴다", r["marks_4.2"]
assert r["verdicts"]["H-tf-p"] == "참" and r["verdicts"]["H-tf-p-only"] == "거짓", r["verdicts"]
print("PASSED both", r["verdicts"])

# partial: E3 s0, s1 and R1b s0, s1; R1 s0-2 (the 14:30Z reading)
r = case("partial", {"R1": (0.85, ALL), "R1b": (0.45, [0, 1]), "E3": (0.70, [0, 1])})
assert r["passing_seeds"]["R1b"] == [0, 1] and r["passing_seeds"]["E3"] == [0, 1]
assert r["verdicts"]["H-tf-p"] == "참", r["verdicts"]
assert r["rows_64.2"]["4.2"]["interaction"]["S"] == [0, 1]
s = r["sentences"]["H-tf-p"]
assert "두 seed" in s and "R1b seed 2 는 읽지 못함" in s and "E3 seed 2 는 읽지 못함" in s, s
assert r["predictions"]["46 new runs (E3 s2, R1b s1, R1b s2) pass the gate"] == "읽지 못함"
print("PASSED partial:", s)

# eye differs for R1b s1 -> state 읽지 못함, R1b one passing seed -> 가르지 못함
r = case("eyediff", {"R1": (0.85, ALL), "R1b": (0.45, [0, 1]), "E3": (0.70, ALL)}, eye_bad=("R1b", 1))
assert r["seed_states"]["R1b"]["1"]["state"] == "읽지 못함" and r["seed_states"]["R1b"]["1"]["note"] == "두 눈 셈이 다름"
assert r["passing_seeds"]["R1b"] == [0]
assert r["verdicts"]["H-tf-p"] == "가르지 못함", r["verdicts"]
assert "R1b" in r["marks_4.2"]["R1b vs R1"], r["marks_4.2"]
print("PASSED eyediff", r["marks_4.2"]["R1b vs R1"])

# E3 eye difference is descriptive only
r = case("e3eye", {"R1": (0.85, ALL), "R1b": (0.45, ALL), "E3": (0.70, ALL)}, eye_bad=("E3", 2))
assert r["seed_states"]["E3"]["2"]["state"] == "pass" and r["seed_states"]["E3"]["2"]["eye_agree"] is False
print("PASSED e3eye")

# gate failure of R1b s2 (G3) and divergence of E3 s2
r = case("gate", {"R1": (0.85, ALL), "R1b": (0.45, ALL), "E3": (0.70, ALL)}, z1_bad=("R1b", 2))
assert r["seed_states"]["R1b"]["2"]["state"] == "gate" and r["passing_seeds"]["R1b"] == [0, 1]
assert "R1b seed 2 는 gate" in r["sentences"]["H-tf-p"], r["sentences"]["H-tf-p"]
assert r["predictions"]["46 new runs (E3 s2, R1b s1, R1b s2) pass the gate"] is False
r = case("div", {"R1": (0.85, ALL), "R1b": (0.45, ALL), "E3": (0.70, [0, 1])}, div=("E3", 2))
assert r["seed_states"]["E3"]["2"]["state"] == "발산" and "E3 seed 2 는 발산" in r["sentences"]["H-tf-p"]
print("PASSED gate / div")

# bias caveat: R1b draws the in-range sets 3 % smaller than R1 -> the arithmetic shift has the sign of D
r = case("bias", {"R1": (0.85, ALL), "R1b": (0.45, ALL), "E3": (0.70, ALL)}, bias={"R1": 1.07, "R1b": 0.94})
sh = r["bias_shift (64.3, 측정 아님)"]["H-tf-p"]
assert sh["flag"] is True and "치우침과 가르지 못함 (측정 아님)" in r["sentences"]["H-tf-p"], (sh, r["sentences"]["H-tf-p"])
print("PASSED bias", {k: round(v, 3) if isinstance(v, float) else v for k, v in sh.items()})
print("ALL pm_2x2_v1 SYNTHETIC TESTS PASSED")
