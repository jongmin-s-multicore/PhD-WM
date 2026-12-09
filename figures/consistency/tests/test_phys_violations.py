"""CPU tests of phys_violations_v1.py (hand-computed small cases, then an independent re-computation of
stored cells from the sealed .npz inputs). Run: python -B tests/test_phys_violations.py   (no GPU, ~20 s)."""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import phys_violations_v1 as PV  # noqa: E402

ROOT = PV.ROOT_DEFAULT
OUT = HERE.parent / "out" / "phys_violations.json"
N = [0, 0]


def check(name, cond):
    N[0] += 1
    if not cond:
        N[1] += 1
    print(("ok   " if cond else "FAIL ") + name, flush=True)


def close(a, b, tol=1e-9):
    return a is not None and abs(a - b) <= tol


# 1. boot_ci_1d: constant vector -> zero-width CI; mean is the point value; seed fixed -> repeatable
c = PV.boot_ci_1d(np.full(20, 0.5))
check("boot constant", close(c["value"], 0.5) and close(c["lo"], 0.5) and close(c["hi"], 0.5) and c["n"] == 20)
v = np.arange(30, dtype=float)
a, b = PV.boot_ci_1d(v), PV.boot_ci_1d(v)
check("boot repeatable", a == b and a["lo"] < a["value"] < a["hi"])
check("boot drops NaN", PV.boot_ci_1d(np.array([1.0, np.nan, 3.0]))["n"] == 2)

# 2. pour: hand case. W(Real) = 100 for t=4..59; X = 100 until t=9, then 150.
wr = np.full((1, 60), 100.0)
wx = wr.copy()
wx[0, 10:] = 150.0
m = PV.pour_episode_vectors_one_ckpt(wx, wr)
n_after = 50  # t = 10..59
check("pour rel err mean", close(m["rel_err_vs_real_mean"][0], 0.5 * n_after / 56))
check("pour rel err max", close(m["rel_err_vs_real_max"][0], 0.5))
check("pour drift max", close(m["initial_drift_max"][0], 0.5))
check("pour signed ratio", close(m["signed_ratio_vs_real_mean"][0], (6 + 1.5 * n_after) / 56))
check("pour traj-sum err", close(m["traj_sum_rel_err_vs_real"][0], 0.5 * n_after / 56))
check("pour area iou", close(m["area_iou_1d"][0], (6 + (100 / 150) * n_after) / 56))
# one jump of +50 at t=10: one non-zero diff of 50 among 55 diffs; mean(Real)=100
check("pour e_temp", close(m["temporal_delta_err"][0], (50.0 / 55) / 100.0))
check("pour c_temp", close(m["temporal_consistency"][0], 1 / (1 + (50.0 / 55) / 100.0)))
# identical rows -> all error metrics 0
m0 = PV.pour_episode_vectors_one_ckpt(wr, wr)
check("pour identical", m0["rel_err_vs_real_mean"][0] == 0 and m0["area_iou_1d"][0] == 1 and m0["temporal_consistency"][0] == 1)
# Real = 0 water: floor of 1 in the denominator, no NaN
z = PV.pour_episode_vectors_one_ckpt(np.full((1, 60), 5.0), np.zeros((1, 60)))
check("pour zero Real floor", close(z["rel_err_vs_real_mean"][0], 5.0) and np.isfinite(z["signed_ratio_vs_real_mean"][0]))

# 3. cloth: hand case over 13 steps (t = 0..12; only 4..12 count)
ar = np.full((1, 13), 200.0)
ax = np.full((1, 13), 100.0)
ax[0, :4] = np.nan  # model rows are NaN on context frames and must not be read
cm = PV.cloth_episode_vectors_one_ckpt(ax, ar)
check("cloth rel err", close(cm["rel_area_err_vs_real"][0], 0.5))
check("cloth signed ratio", close(cm["signed_area_ratio_vs_real"][0], 0.5))
check("cloth step var 0", close(cm["step_area_var_over_A4"][0], 0.0))
ax2 = ar.copy()
ax2[0, :4] = np.nan
ax2[0, 4:] = 100.0 + 10.0 * np.arange(9)  # steps of 10, A(4) = 100
cm2 = PV.cloth_episode_vectors_one_ckpt(ax2, ar)
check("cloth step var", close(cm2["step_area_var_over_A4"][0], 10.0 / 100.0))
check("cloth step var over Real A4", close(cm2["step_area_var_over_RealA4"][0], 10.0 / 200.0))
# zero-area frames: Real 0 on some steps, model A(4) = 0
ar3 = np.full((1, 13), 100.0)
ar3[0, 8:] = 0.0
ax3 = np.full((1, 13), 100.0)
ax3[0, :4] = np.nan
ax3[0, 4] = 0.0
cm3 = PV.cloth_episode_vectors_one_ckpt(ax3, ar3)
check("cloth zero frames finite", all(np.isfinite(cm3[k]).all() for k in ("rel_area_err_vs_real", "step_area_var_over_A4", "signed_area_ratio_vs_real")))
check("cloth pos-only ignores zero Real", np.isfinite(cm3["rel_area_err_vs_real_pos_only"][0]) and cm3["_zero_A4_count"] == 1 and cm3["_zero_real_frames"] == 5)

# 4. mask metrics
rng = np.random.default_rng(1)
f = rng.integers(0, 255, (3, 16, 16, 3), dtype=np.uint8)
mk = rng.random((3, 16, 16)) > 0.5
ctx = rng.integers(0, 255, (16, 16, 3), dtype=np.uint8)
s = PV.mask_and_rgb_metrics_2d(f, f, mk, mk, ctx)
check("2d identical", s["spatial_iou"] == 1.0 and s["rgb_mse"] == 0.0 and s["rgb_l1"] == 0.0 and s["temporal_area_consistency"] == 1.0)
mg = np.zeros((3, 16, 16), bool)
mg[:, :8] = True
mx = np.zeros((3, 16, 16), bool)
mx[:, :4] = True
s2 = PV.mask_and_rgb_metrics_2d(f, f, mx, mg, ctx)
check("2d half overlap iou", close(s2["spatial_iou"], 0.5))
black, white = np.zeros((1, 4, 4, 3), np.uint8), np.full((1, 4, 4, 3), 255, np.uint8)
s3 = PV.mask_and_rgb_metrics_2d(black, white, np.zeros((1, 4, 4), bool), np.zeros((1, 4, 4), bool), np.zeros((4, 4, 3), np.uint8))
check("2d mse l1 black-white", close(s3["rgb_mse"], 1.0) and close(s3["rgb_l1"], 1.0) and s3["spatial_iou"] == 1.0)

# 5. water mask equals a direct HSV test
import cv2  # noqa: E402
img = rng.integers(0, 255, (2, 24, 24, 3), dtype=np.uint8)
wm = PV.water_hsv_mask_u8(img)
ok = True
for i in range(2):
    h = cv2.cvtColor(img[i], cv2.COLOR_RGB2HSV)
    ok &= bool(np.array_equal(wm[i], (h[..., 0] >= 98) & (h[..., 0] <= 110) & (h[..., 1] > 70) & (h[..., 2] > 100)))
check("water mask HSV", ok)

# 6. stored outputs: independent recomputation of cells from the sealed inputs
if OUT.exists():
    R = json.loads(OUT.read_text())
    check("inputs_unchanged flag", R["inputs_unchanged"] is True)
    pe = ROOT / "runs" / "ptc_other" / "pour" / "eval"
    zd = np.load(pe / "DINOWM_pour.npz", allow_pickle=False)
    for g, n_exp in (("ind", 50), ("low", 26), ("high", 24)):
        wr_ = zd[f"px/full/real/{g}"]
        wd_ = zd[f"px/full/roll/{g}"]
        errs = []
        for i in range(wr_.shape[0]):
            e = [abs(wd_[i, t] - wr_[i, t]) / max(wr_[i, t], 1.0) for t in range(4, 60)]
            errs.append(np.mean(e))
        rec = R["pour_water_conservation"]["groups"][g]["rows"]["DINO-WM"]["rel_err_vs_real_mean"]["value"]
        check(f"pour {g} DINO-WM rel err from npz (n={wr_.shape[0]})", wr_.shape[0] == n_exp and close(rec, float(np.mean(errs)), 1e-9))
        check(f"pour {g} Real row error 0", R["pour_water_conservation"]["groups"][g]["rows"]["Real"]["rel_err_vs_real_mean"]["value"] == 0.0)
    counts = np.load(ROOT / "runs" / "lehami_cloth" / "prep" / "counts.npz", allow_pickle=False)
    z = [np.load(ROOT / "runs" / "cloth_mid4" / "eval" / f"PTC_s{s_}_e{k}.npz", allow_pickle=False) for s_ in (0, 1, 2) for k in (26, 27, 28, 29, 30)]
    for skey in ("nine/ind", "ln1/a010", "pr420/a420"):
        ar_ = counts[f"px/{skey}"]
        per_seed = []
        for s_ in (0, 1, 2):
            ep = []
            for i in range(ar_.shape[0]):
                ck = []
                for zz in z[s_ * 5:(s_ + 1) * 5]:
                    x = zz[f"px/roll/{skey}"][i]
                    ck.append(np.mean([abs(x[t] - ar_[i, t]) / max(ar_[i, t], 1.0) for t in range(4, 13)]))
                ep.append(np.mean(ck))
            per_seed.append(ep)
        want = float(np.mean(np.mean(per_seed, axis=0)))
        got = R["cloth_mid4_conservation"]["sizes"][skey]["rows"]["PT-C (C)"]["metrics"]["rel_area_err_vs_real"]["value"]
        check(f"cloth {skey} PT-C rel area err from npz", close(got, want, 1e-9))
        check(f"cloth {skey} n_seeds", R["cloth_mid4_conservation"]["sizes"][skey]["rows"]["PT-C (C)"]["n_seeds"] == 3)
    check("B uses seeds 1,2,3", R["cloth_mid4_conservation"]["sizes"]["nine/ind"]["rows"]["DINO-WM (B)"]["seeds"] == [1, 2, 3])
    check("0.10x has zero-area Real frames recorded", R["cloth_mid4_conservation"]["sizes"]["ln1/a010"]["zero_real_frames_steps_4_12"] >= 0)
else:
    print("note: out/phys_violations.json absent; stored-cell checks skipped")

print(f"{N[0] - N[1]}/{N[0]} passed", flush=True)
sys.exit(1 if N[1] else 0)
