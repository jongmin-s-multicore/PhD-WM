"""Post-hoc physical conservation & Physics-IQ style spatiotemporal rollout metrics on sealed evaluations
(Lab / Paper urgent request 2026-12-09; Coder1). Pure CPU (CUDA_VISIBLE_DEVICES=), read-only on verified outputs.

Computes three post-hoc descriptive sections without modifying any existing file:
  1. [Priority 1-1] ACWM-Phys Pour Water total-water conservation & causal-order summary
     - Reads sealed `runs/ptc_other/pour/eval/{DINOWM_pour.npz, PTC_pour_s0_e26..30.npz}` (`px/full/{real,encdec,roll}/<g>`,
       HSV mask H in [98,110], S > 70, V > 100 over the full 224x224 frame = cup + stream + box, t = 4..59) and
       verified `results/ptc_other/early_fill/out/early_fill_values.json` (sha256 prefix 8fa50a89).
     - Metrics per group (`ind` n=50, `low` n=26, `high` n=24) over rollout steps t = 4..59:
       (a) Initial relative drift: mean_{t=4..59} and max_{t=4..59} of |W_tot(X, t) - W_tot(X, 4)| / max(W_tot(X, 4), 1)
       (b) Relative total-water error vs Real: mean_{t=4..59} and max_{t=4..59} of
           |W_tot(X, t) - W_tot(Real, t)| / max(W_tot(Real, t), 1), and signed ratio W_tot(X, t) / max(W_tot(Real, t), 1)
           (both step-mean and trajectory-sum ratio sum_t W_tot(X, t) / max(sum_t W_tot(Real, t), 1))
       (c) Paired difference `PT-C - DINO-WM` with 10,000-draw episode multinomial bootstrap 95 % CI (`default_rng(0)`).
           For multi-checkpoint PT-C (`e26..e30`), each per-episode metric is computed per checkpoint and averaged across
           the 5 checkpoints first (and also reported on the 5-checkpoint-averaged trajectory in JSON).
     - Side-by-side joint table combining total-water conservation and pre-pour causal-order violation (`r_early`, `S_early`, `Delta_t`).

  2. [Priority 1-2] Cloth `mid4` area conservation violation (`Real`, `Enc-Dec`, `DINO-WM (B)`, `M`, `PT-C (C)`, `R-TF (R1)`)
     - Reads sealed `runs/lehami_cloth/prep/counts.npz`, `runs/lc6_patch/stage0/vread.npz`,
       `runs/cloth_mid4/eval/{dino_mid4.npz, M_s0..2_e26..30.npz, PTC_s0..2_e26..30.npz}`, and
       `runs/ptc_mech/eval/R1_s0..2_e26..30.npz` (B uses the 3 gate-passing seeds 1, 2, 3 of `m4f_values.json`;
       M, C, R1 use seeds 0, 1, 2, 5 checkpoints each).
     - Sizes: `InD (1.00x)` (`nine/ind`), `0.10x` (`ln1/a010`), `4.2x` (`pr420/a420`), plus `0.26x` and `2.48x` in JSON.
     - Metrics over rollout steps t = 4..12:
       (a) Relative area error vs Real: |A(X, t) - A(Real, t)| / max(A(Real, t), 1) (also on A(Real, t) > 0 steps and
           trajectory-sum |sum A(X) - sum A(Real)| / max(sum A(Real), 1), plus signed ratio A(X, t) / max(A(Real, t), 1))
       (b) Step-to-step area variation: mean_{t=5..12} |A(X, t) - A(X, t-1)| / max(A(X, 4), 1)
           (also normalized by max(A(Real, 4), 1) in JSON).
       Reported with 3-seed mean, 10,000-draw paired episode bootstrap 95 % CI (`default_rng(0)`), and 3-seed [min, max].

  3. [Priority 2] Post-hoc Physics-IQ style spatiotemporal rollout metrics (explicitly marked post-hoc descriptive):
     - Full-set 1D area IoU `min(A_X, A_Real) / max(A_X, A_Real, 1)` and temporal area-change consistency
       `e_temp = mean_t |dA_X(t) - dA_Real(t)| / max(mean_t A_Real(t), 1)`, `C_temp = 1 / (1 + e_temp)` on all episodes
       of Pour Water (n=100) and Cloth `mid4` (n=100 per size).
     - 2D pixel/mask metrics (`Spatial IoU`, motion-change `Weighted Spatial IoU`, pixel `MSE`, pixel `L1` in [0, 1]) on:
       (i) Stored Pour Water decoded rollout frames (`runs/paper_videos_20261209/pour_water/frames.npz`, 5 episodes, t=4..59,
           both full-screen water mask and box-band water mask), and
       (ii) Stored Cloth `video_tokens` (`nine/ind`, `ln1/a010`, `pr420/a420` rows 0 & 50, t=4..12) decoded on CPU via
           the official shared decoder pair `D_(num mod 2)` for `Enc-Dec`, `B` (3 seeds), `M` (3 seeds), `C` (3 seeds), `R1` (3 seeds).
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT_DEFAULT = Path(os.environ.get("DINO_WORK") or os.environ.get("LP_ROOT") or HERE.parents[1])

DRAWS = 10_000
POUR_GROUPS = ("ind", "low", "high")
POUR_GROUP_LABELS = {"ind": "InD", "low": "low (물 적음)", "high": "high (물 많음)"}
POUR_CKPTS = (26, 27, 28, 29, 30)
POUR_STEPS = slice(4, 60)      # t = 4..59 (56 rollout steps)
POUR_END = slice(50, 60)       # t = 50..59

CLOTH_PRIMARY_SIZES = (
    ("nine/ind", "InD (1.00x)"),
    ("ln1/a010", "0.10x"),
    ("pr420/a420", "4.2x"),
)
CLOTH_EXTRA_SIZES = (
    ("nine/a026", "0.26x"),
    ("nine/a248", "2.48x"),
)
CLOTH_ALL_SIZES = CLOTH_PRIMARY_SIZES + CLOTH_EXTRA_SIZES
CLOTH_STEPS = slice(4, 13)     # t = 4..12 (9 rollout steps)
B_SEEDS_CKPTS = {1: (15,), 2: (14, 15), 3: (14, 15)}
PT_SEEDS = (0, 1, 2)
PT_CKPTS = (26, 27, 28, 29, 30)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def fl(x):
    if x is None:
        return None
    x = float(x)
    return x if np.isfinite(x) else None


def boot_ci_1d(vec, draws=DRAWS, seed=0):
    """10,000-draw episode multinomial bootstrap 95 % CI on 1D episode vector `vec`."""
    v = np.asarray(vec, dtype=np.float64)
    v_fin = v[np.isfinite(v)]
    n = len(v_fin)
    if n == 0:
        return {"value": None, "lo": None, "hi": None, "n": 0}
    pt = float(v_fin.mean())
    rng = np.random.default_rng(seed)
    w = rng.multinomial(n, np.full(n, 1.0 / n), size=draws).astype(np.float64)
    bs = (w @ v_fin) / n
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"value": fl(pt), "lo": fl(lo), "hi": fl(hi), "n": int(n)}


# ==============================================================================
# 1. Pour Water Total-Water Conservation & Joint Causal-Order Summary
# ==============================================================================

def pour_episode_vectors_one_ckpt(w_x, w_real):
    """w_x, w_real: (n, 60) full-screen water pixel arrays; returns per-episode metric vectors on t = 4..59."""
    wx = np.asarray(w_x, np.float64)[:, POUR_STEPS]       # (n, 56), index 0 is step 4
    wr = np.asarray(w_real, np.float64)[:, POUR_STEPS]    # (n, 56)
    assert np.isfinite(wx).all() and np.isfinite(wr).all()

    w4 = np.maximum(wx[:, 0:1], 1.0)
    drift_step = np.abs(wx - wx[:, 0:1]) / w4             # (n, 56)
    wr_den = np.maximum(wr, 1.0)
    rel_err_step = np.abs(wx - wr) / wr_den               # (n, 56)
    signed_ratio_step = wx / wr_den                       # (n, 56)

    # 1D Area IoU and temporal area-change consistency (Physics-IQ 1D)
    area_iou_step = np.minimum(wx, wr) / np.maximum(np.maximum(wx, wr), 1.0)
    d_wx = np.diff(wx, axis=1)                            # (n, 55), t = 5..59
    d_wr = np.diff(wr, axis=1)
    mean_wr_ep = np.maximum(wr.mean(axis=1), 1.0)
    e_temp = np.abs(d_wx - d_wr).mean(axis=1) / mean_wr_ep
    c_temp = 1.0 / (1.0 + e_temp)

    return {
        "w4_mean_px": wx[:, 0],
        "w_mean_4_59_px": wx.mean(axis=1),
        "w_end_50_59_px": np.asarray(w_x, np.float64)[:, POUR_END].mean(axis=1),
        "initial_drift_mean": drift_step.mean(axis=1),
        "initial_drift_mean_5_59": drift_step[:, 1:].mean(axis=1),
        "initial_drift_max": drift_step.max(axis=1),
        "rel_err_vs_real_mean": rel_err_step.mean(axis=1),
        "rel_err_vs_real_max": rel_err_step.max(axis=1),
        "rel_err_vs_real_end_50_59": rel_err_step[:, 46:56].mean(axis=1),
        "traj_sum_rel_err_vs_real": np.abs(wx.sum(axis=1) - wr.sum(axis=1)) / np.maximum(wr.sum(axis=1), 1.0),
        "signed_ratio_vs_real_mean": signed_ratio_step.mean(axis=1),
        "signed_ratio_vs_real_traj_sum": wx.sum(axis=1) / np.maximum(wr.sum(axis=1), 1.0),
        "area_iou_1d": area_iou_step.mean(axis=1),
        "temporal_delta_err": e_temp,
        "temporal_consistency": c_temp,
    }


def compute_pour_conservation(pour_eval_dir: Path, early_json_path: Path, shas: dict):
    dino_p = pour_eval_dir / "DINOWM_pour.npz"
    ptc_ps = [pour_eval_dir / f"PTC_pour_s0_e{k}.npz" for k in POUR_CKPTS]
    for p in (dino_p, *ptc_ps, early_json_path):
        shas[str(p)] = sha256(p)

    zd = dict(np.load(dino_p, allow_pickle=False))
    zps = [dict(np.load(p, allow_pickle=False)) for p in ptc_ps]
    early_ref = json.loads(early_json_path.read_text())

    # Verify Real and Enc-Dec full-screen arrays match across all 6 files
    for zp in zps:
        for g in POUR_GROUPS:
            assert np.array_equal(zd[f"episodes/{g}"], zp[f"episodes/{g}"])
            assert np.array_equal(zd[f"px/full/real/{g}"], zp[f"px/full/real/{g}"], equal_nan=True)
            assert np.array_equal(zd[f"px/full/encdec/{g}"], zp[f"px/full/encdec/{g}"], equal_nan=True)

    metric_keys = (
        "w4_mean_px",
        "w_mean_4_59_px",
        "w_end_50_59_px",
        "initial_drift_mean",
        "initial_drift_mean_5_59",
        "initial_drift_max",
        "rel_err_vs_real_mean",
        "rel_err_vs_real_max",
        "rel_err_vs_real_end_50_59",
        "traj_sum_rel_err_vs_real",
        "signed_ratio_vs_real_mean",
        "signed_ratio_vs_real_traj_sum",
        "area_iou_1d",
        "temporal_delta_err",
        "temporal_consistency",
    )

    out_groups = {}
    for g in POUR_GROUPS:
        w_real = zd[f"px/full/real/{g}"]
        w_ed = zd[f"px/full/encdec/{g}"]
        w_dino = zd[f"px/full/roll/{g}"]
        w_ptc_cks = [zp[f"px/full/roll/{g}"] for zp in zps]

        cks_map = {
            "Real": [w_real],
            "Enc-Dec": [w_ed],
            "DINO-WM": [w_dino],
            "PT-C": w_ptc_cks,
        }
        ep_vecs = {}
        rows_out = {}
        for rname, cks in cks_map.items():
            per_ck = [pour_episode_vectors_one_ckpt(arr, w_real) for arr in cks]
            avg_ep = {mk: np.mean([c[mk] for c in per_ck], axis=0) for mk in metric_keys}
            ep_vecs[rname] = avg_ep
            row_rec = {"n_checkpoints": len(cks)}
            for mk in metric_keys:
                row_rec[mk] = boot_ci_1d(avg_ep[mk])
            if len(cks) > 1:
                # Also record metric evaluated on checkpoint-averaged trajectory for transparency
                mean_traj = np.mean(cks, axis=0)
                mt_vec = pour_episode_vectors_one_ckpt(mean_traj, w_real)
                row_rec["from_ckpt_mean_traj"] = {mk: fl(mt_vec[mk].mean()) for mk in metric_keys}
            rows_out[rname] = row_rec

        paired = {}
        for mk in metric_keys:
            paired[mk] = boot_ci_1d(ep_vecs["PT-C"][mk] - ep_vecs["DINO-WM"][mk])

        eg = early_ref["groups"][g]
        out_groups[g] = {
            "episodes": int(w_real.shape[0]),
            "rows": rows_out,
            "paired_PTC_minus_DINOWM": paired,
            "causal_early_fill_summary": {
                "usable_episodes": eg["episodes_usable_t_real_ge_5"],
                "V_early_read_passed": eg["V_early_read"]["passed"],
                "Real_r_early": eg["rows"]["Real"]["r_early_mean"],
                "EncDec_r_early": eg["rows"]["Enc-Dec"]["r_early_mean"],
                "DINOWM_P_early_px": eg["rows"]["DINO-WM"]["P_early_mean"],
                "DINOWM_r_early": eg["rows"]["DINO-WM"]["r_early_mean"],
                "DINOWM_S_early_ge3": eg["rows"]["DINO-WM"]["timing"]["S_early_ge3"],
                "DINOWM_delta_t_median": eg["rows"]["DINO-WM"]["timing"]["delta_t_median"],
                "PTC_P_early_px": eg["rows"]["PT-C"]["P_early_mean"],
                "PTC_r_early": eg["rows"]["PT-C"]["r_early_mean"],
                "PTC_S_early_ge3": eg["rows"]["PT-C"]["timing"]["S_early_ge3"],
                "PTC_delta_t_median": eg["rows"]["PT-C"]["timing"]["delta_t_median"],
                "Delta_r_PTC_minus_DINOWM": eg["comparisons"]["PT-C vs DINO-WM"]["Delta_r"],
                "Delta_early_px_PTC_minus_DINOWM": eg["comparisons"]["PT-C vs DINO-WM"]["Delta_early_px"],
            },
        }
    return {
        "mask_definition": "eval_pour_water.water_mask over full 224x224 frame (HSV H in [98,110], S > 70, V > 100; cup + stream + box)",
        "steps": "t = 4..59 (56 rollout steps after real context frames 0..3)",
        "early_fill_ref_sha256": shas[str(early_json_path)],
        "groups": out_groups,
    }


# ==============================================================================
# 2. Cloth `mid4` Area Conservation Violation (3-seed B, M, C, R1 + Real, Enc-Dec)
# ==============================================================================

def cloth_episode_vectors_one_ckpt(a_x, a_real):
    """a_x, a_real: (100, 13) cloth pixel area arrays; evaluates rollout steps t = 4..12."""
    ax = np.asarray(a_x, np.float64)[:, CLOTH_STEPS]      # (n, 9), index 0 is step 4
    ar = np.asarray(a_real, np.float64)[:, CLOTH_STEPS]   # (n, 9)
    assert np.isfinite(ax).all() and np.isfinite(ar).all()

    ar_den = np.maximum(ar, 1.0)
    rel_err_floor1 = np.abs(ax - ar) / ar_den             # (n, 9)

    # Also compute over steps where A(Real, t) > 0 strictly
    pos_mask = ar > 0
    rel_err_pos = np.empty(ax.shape[0], dtype=np.float64)
    for i in range(ax.shape[0]):
        m = pos_mask[i]
        rel_err_pos[i] = float((np.abs(ax[i, m] - ar[i, m]) / ar[i, m]).mean()) if m.any() else np.nan

    signed_ratio = ax / ar_den
    traj_sum_rel_err = np.abs(ax.sum(axis=1) - ar.sum(axis=1)) / np.maximum(ar.sum(axis=1), 1.0)

    # Step-to-step area variation over rollout transitions t = 5..12 (8 transitions: 4->5 .. 11->12)
    d_ax = np.abs(np.diff(ax, axis=1))                    # (n, 8)
    a4_self = np.maximum(ax[:, 0], 1.0)
    a4_real = np.maximum(ar[:, 0], 1.0)
    step_var_self_a4 = d_ax.mean(axis=1) / a4_self
    step_var_real_a4 = d_ax.mean(axis=1) / a4_real

    # 1D Physics-IQ area IoU and temporal delta consistency
    area_iou_1d = (np.minimum(ax, ar) / np.maximum(np.maximum(ax, ar), 1.0)).mean(axis=1)
    e_temp = np.abs(np.diff(ax, axis=1) - np.diff(ar, axis=1)).mean(axis=1) / np.maximum(ar.mean(axis=1), 1.0)
    c_temp = 1.0 / (1.0 + e_temp)

    return {
        "mean_area_px": ax.mean(axis=1),
        "rel_area_err_vs_real": rel_err_floor1.mean(axis=1),
        "rel_area_err_vs_real_pos_only": rel_err_pos,
        "traj_sum_rel_area_err": traj_sum_rel_err,
        "signed_area_ratio_vs_real": signed_ratio.mean(axis=1),
        "step_area_var_over_A4": step_var_self_a4,
        "step_area_var_over_RealA4": step_var_real_a4,
        "area_iou_1d": area_iou_1d,
        "temporal_delta_err": e_temp,
        "temporal_consistency": c_temp,
        "_zero_A4_count": int((ax[:, 0] <= 0).sum()),
        "_zero_real_frames": int((ar <= 0).sum()),
    }


def summarize_seed_row(seed_ckpts_dict, a_real):
    """seed_ckpts_dict: {seed_int: [arr_ckpt1, arr_ckpt2, ...]}.
    Per seed: average episode vectors across checkpoints; across seeds: average seed episode vectors,
    compute 10,000-draw episode bootstrap 95 % CI (`default_rng(0)`) AND per-seed [min, max] + seed SE."""
    vec_keys = (
        "mean_area_px",
        "rel_area_err_vs_real",
        "rel_area_err_vs_real_pos_only",
        "traj_sum_rel_area_err",
        "signed_area_ratio_vs_real",
        "step_area_var_over_A4",
        "step_area_var_over_RealA4",
        "area_iou_1d",
        "temporal_delta_err",
        "temporal_consistency",
    )
    seed_ep_vecs = {}
    zero_a4_per_seed = {}
    for s, cks in sorted(seed_ckpts_dict.items()):
        per_ck = [cloth_episode_vectors_one_ckpt(arr, a_real) for arr in cks]
        seed_ep_vecs[s] = {mk: np.mean([c[mk] for c in per_ck], axis=0) for mk in vec_keys}
        zero_a4_per_seed[str(s)] = [c["_zero_A4_count"] for c in per_ck]

    seeds = sorted(seed_ckpts_dict.keys())
    mean_ep_vec = {mk: np.mean([seed_ep_vecs[s][mk] for s in seeds], axis=0) for mk in vec_keys}
    metrics = {}
    for mk in vec_keys:
        ci = boot_ci_1d(mean_ep_vec[mk])
        s_means = [float(np.nanmean(seed_ep_vecs[s][mk])) for s in seeds]
        se_seed = float(np.std(s_means, ddof=1) / np.sqrt(len(s_means))) if len(s_means) > 1 else 0.0
        metrics[mk] = {
            **ci,
            "per_seed": {str(s): fl(m) for s, m in zip(seeds, s_means)},
            "seed_min": fl(min(s_means)),
            "seed_max": fl(max(s_means)),
            "seed_se": fl(se_seed),
            "seed_norm_ci95": [fl(np.mean(s_means) - 1.96 * se_seed), fl(np.mean(s_means) + 1.96 * se_seed)] if len(s_means) > 1 else [fl(s_means[0]), fl(s_means[0])],
        }
    return {
        "seeds": seeds,
        "n_seeds": len(seeds),
        "zero_A4_counts_per_seed_ckpt": zero_a4_per_seed,
        "metrics": metrics,
        "_ep_vec": mean_ep_vec,
    }


def compute_cloth_conservation(counts_p: Path, vread_p: Path, mid4_eval_dir: Path, pm_eval_dir: Path, shas: dict):
    dino_p = mid4_eval_dir / "dino_mid4.npz"
    for p in (counts_p, vread_p, dino_p):
        shas[str(p)] = sha256(p)
    counts = np.load(counts_p, allow_pickle=False)
    vread = np.load(vread_p, allow_pickle=False)
    zdino = np.load(dino_p, allow_pickle=False)

    pt_files = {"M": {}, "PT-C (C)": {}, "R-TF (R1)": {}}
    for s in PT_SEEDS:
        pt_files["M"][s] = []
        pt_files["PT-C (C)"][s] = []
        pt_files["R-TF (R1)"][s] = []
        for k in PT_CKPTS:
            pm = mid4_eval_dir / f"M_s{s}_e{k}.npz"
            pc = mid4_eval_dir / f"PTC_s{s}_e{k}.npz"
            pr = pm_eval_dir / f"R1_s{s}_e{k}.npz"
            for p in (pm, pc, pr):
                shas[str(p)] = sha256(p)
            pt_files["M"][s].append(np.load(pm, allow_pickle=False))
            pt_files["PT-C (C)"][s].append(np.load(pc, allow_pickle=False))
            pt_files["R-TF (R1)"][s].append(np.load(pr, allow_pickle=False))

    sizes_out = {}
    for skey, slabel in CLOTH_ALL_SIZES:
        a_real = np.asarray(counts[f"px/{skey}"], np.float64)
        a_ed = np.asarray(vread[f"px_pair/{skey}"], np.float64)

        row_defs = {
            "Real": {0: [a_real]},
            "Enc-Dec": {0: [a_ed]},
            "DINO-WM (B)": {s: [np.asarray(zdino[f"px/roll_shared/mid4_s{s}_e{k}/{skey}"], np.float64) for k in cks] for s, cks in B_SEEDS_CKPTS.items()},
            "M": {s: [np.asarray(z[f"px/roll/{skey}"], np.float64) for z in zlist] for s, zlist in pt_files["M"].items()},
            "PT-C (C)": {s: [np.asarray(z[f"px/roll/{skey}"], np.float64) for z in zlist] for s, zlist in pt_files["PT-C (C)"].items()},
            "R-TF (R1)": {s: [np.asarray(z[f"px/roll/{skey}"], np.float64) for z in zlist] for s, zlist in pt_files["R-TF (R1)"].items()},
        }
        summaries = {rname: summarize_seed_row(sdict, a_real) for rname, sdict in row_defs.items()}

        pairs = {}
        for x_nm, y_nm in (("PT-C (C)", "DINO-WM (B)"), ("R-TF (R1)", "PT-C (C)"), ("R-TF (R1)", "DINO-WM (B)"), ("PT-C (C)", "M")):
            vx = summaries[x_nm]["_ep_vec"]
            vy = summaries[y_nm]["_ep_vec"]
            pairs[f"{x_nm} - {y_nm}"] = {
                mk: boot_ci_1d(vx[mk] - vy[mk])
                for mk in ("rel_area_err_vs_real", "step_area_var_over_A4", "signed_area_ratio_vs_real", "area_iou_1d", "temporal_consistency")
            }

        clean_rows = {rname: {k: v for k, v in s.items() if k != "_ep_vec"} for rname, s in summaries.items()}
        sizes_out[skey] = {
            "label": slabel,
            "episodes": int(a_real.shape[0]),
            "zero_real_frames_steps_4_12": int((a_real[:, CLOTH_STEPS] <= 0).sum()),
            "rows": clean_rows,
            "paired_differences": pairs,
        }

    return {
        "steps": "t = 4..12 (9 rollout steps after real context frames 0..3; step-to-step variation over 8 rollout transitions t = 5..12)",
        "B_seeds_used": [1, 2, 3],
        "B_note": "Matches m4f_values.json seeds_used = [1, 2, 3] (seed 0 failed in-range gate in cloth_mid4; s1=[e15], s2=[e14,e15], s3=[e14,e15])",
        "M_C_R1_seeds_used": [0, 1, 2],
        "sizes": sizes_out,
    }


# ==============================================================================
# 3. Priority 2: Physics-IQ Style 2D Spatiotemporal Rollout Metrics (Post-hoc)
# ==============================================================================

def mask_and_rgb_metrics_2d(frames_x_u8, frames_gt_u8, mask_x, mask_gt, ctx_gt_u8):
    """frames_x_u8, frames_gt_u8: (K_roll, H, W, 3) uint8; mask_x, mask_gt: (K_roll, H, W) bool;
    ctx_gt_u8: (H, W, 3) uint8 at context frame 3 (used to weight dynamic regions in Weighted Spatial IoU)."""
    fx = frames_x_u8.astype(np.float64) / 255.0
    fg = frames_gt_u8.astype(np.float64) / 255.0
    f3 = ctx_gt_u8.astype(np.float64) / 255.0
    mx = np.asarray(mask_x, dtype=bool)
    mg = np.asarray(mask_gt, dtype=bool)

    inter = (mx & mg).sum(axis=(-2, -1)).astype(np.float64)
    union = (mx | mg).sum(axis=(-2, -1)).astype(np.float64)
    spatial_iou = np.where(union > 0, inter / np.maximum(union, 1.0), 1.0)

    # Motion-change weight w(t, y, x) = mean_c |I_Real(t) - I_Real(3)| in [0, 1] + 1e-4 floor for numerical stability when static
    w = np.abs(fg - f3[None]).mean(axis=-1)
    w_inter = (w * (mx & mg)).sum(axis=(-2, -1))
    w_union = (w * (mx | mg)).sum(axis=(-2, -1))
    weighted_iou = np.where(w_union > 1e-8, w_inter / np.maximum(w_union, 1e-12), spatial_iou)

    diff = fx - fg
    mse_rgb = (diff ** 2).mean(axis=(-3, -2, -1))
    l1_rgb = np.abs(diff).mean(axis=(-3, -2, -1))

    # Temporal area consistency over consecutive rollout frames
    ax = mx.sum(axis=(-2, -1)).astype(np.float64)
    ag = mg.sum(axis=(-2, -1)).astype(np.float64)
    e_temp = float(np.abs(np.diff(ax) - np.diff(ag)).mean() / max(float(ag.mean()), 1.0)) if len(ax) > 1 else 0.0
    c_temp = 1.0 / (1.0 + e_temp)

    return {
        "spatial_iou": float(spatial_iou.mean()),
        "weighted_spatial_iou": float(weighted_iou.mean()),
        "rgb_mse": float(mse_rgb.mean()),
        "rgb_l1": float(l1_rgb.mean()),
        "temporal_delta_err": float(e_temp),
        "temporal_area_consistency": float(c_temp),
    }


def water_hsv_mask_u8(frames_u8):
    """Exact October eval_pour_water.water_mask (HSV H in [98,110], S > 70, V > 100) on (..., H, W, 3) uint8."""
    import cv2
    orig_shape = frames_u8.shape[:-1]
    flat = frames_u8.reshape(-1, frames_u8.shape[-3], frames_u8.shape[-2], 3)
    out = np.empty((len(flat), flat.shape[1], flat.shape[2]), dtype=bool)
    for i, f in enumerate(flat):
        hsv = cv2.cvtColor(f, cv2.COLOR_RGB2HSV)
        out[i] = (hsv[..., 0] >= 98) & (hsv[..., 0] <= 110) & (hsv[..., 1] > 70) & (hsv[..., 2] > 100)
    return out.reshape(orig_shape)


def compute_pour_physics_iq_2d(frames_npz_path: Path, shas: dict):
    if not frames_npz_path.exists():
        return None
    shas[str(frames_npz_path)] = sha256(frames_npz_path)
    z = np.load(frames_npz_path, allow_pickle=False)
    gt = z["gt"]              # (5, 60, 224, 224, 3) uint8
    dino = z["dino_roll"]
    ptc = z["ptc_roll"]
    groups = [str(x) for x in z["group"]]
    eps = [str(x) for x in z["episode"]]

    # Box band slice at 224x224: x in 87..193, y in 140..187 (same as eval_pour_water.band_count at 224)
    band_y, band_x = slice(140, 187), slice(87, 193)

    per_ep = []
    agg = {r: {"full": [], "band": []} for r in ("DINO-WM", "PT-C")}
    for i in range(len(eps)):
        m_gt = water_hsv_mask_u8(gt[i, POUR_STEPS])
        f_gt = gt[i, POUR_STEPS]
        ctx3 = gt[i, 3]
        rec_ep = {"group": groups[i], "episode": eps[i], "rows": {}}
        for rname, arr in (("DINO-WM", dino), ("PT-C", ptc)):
            f_x = arr[i, POUR_STEPS]
            m_x = water_hsv_mask_u8(f_x)
            full_m = mask_and_rgb_metrics_2d(f_x, f_gt, m_x, m_gt, ctx3)

            mb_gt = np.zeros_like(m_gt)
            mb_x = np.zeros_like(m_x)
            mb_gt[:, band_y, band_x] = m_gt[:, band_y, band_x]
            mb_x[:, band_y, band_x] = m_x[:, band_y, band_x]
            band_m = mask_and_rgb_metrics_2d(
                f_x[:, band_y, band_x], f_gt[:, band_y, band_x],
                m_x[:, band_y, band_x], m_gt[:, band_y, band_x],
                ctx3[band_y, band_x],
            )
            rec_ep["rows"][rname] = {"full_screen": full_m, "box_band": band_m}
            agg[rname]["full"].append(full_m)
            agg[rname]["band"].append(band_m)
        per_ep.append(rec_ep)

    def mean_dict(lst):
        keys = lst[0].keys()
        return {k: fl(np.mean([d[k] for d in lst])) for k in keys}

    summary = {
        rname: {
            "full_screen_mean": mean_dict(agg[rname]["full"]),
            "box_band_mean": mean_dict(agg[rname]["band"]),
            "high_only_box_band_mean": mean_dict([ep["rows"][rname]["box_band"] for ep in per_ep if ep["group"] == "high"]),
            "high_only_full_screen_mean": mean_dict([ep["rows"][rname]["full_screen"] for ep in per_ep if ep["group"] == "high"]),
        }
        for rname in ("DINO-WM", "PT-C")
    }
    return {
        "note": "저장된 rollout 기반 Physics-IQ 스타일 사후 서술 지표 (runs/paper_videos_20261209/pour_water/frames.npz, 5 대표 episode, t=4..59)",
        "episodes_count": len(eps),
        "summary": summary,
        "per_episode": per_ep,
    }


def compute_cloth_physics_iq_2d(root: Path, mid4_eval_dir: Path, pm_eval_dir: Path, shas: dict, threads=8):
    """Decode stored `video_tokens` (rows 0 & 50 of nine/ind, ln1/a010, pr420/a420) on CPU via shared decoder pair D0/D1."""
    import h5py
    import torch
    torch.set_num_threads(threads)
    dev = torch.device("cpu")

    lc6p_dir = str(root / "results" / "lc6_patch")
    lc_dir = str(root / "results" / "lehami_cloth")
    for d in (lc6p_dir, lc_dir):
        if d not in sys.path:
            sys.path.insert(0, d)
    # cloth_size_eval2 imports plan -> gym/mujoco_py: run this script through results/ptc_other/py_with_stubs.sh
    import lc6p_common as P
    import lc6p_decoder as D
    import lc6p_vread as VR
    P.dino_env()
    from cloth_size_eval2 import objects

    dec_dir = Path(P.DEC)
    for q in (0, 1):
        shas[str(dec_dir / f"D{q}" / "decoder.pt")] = sha256(dec_dir / f"D{q}" / "decoder.pt")
    decs = {q: D.load_decoder(dec_dir / f"D{q}" / "decoder.pt", dev) for q in (0, 1)}
    ev_index_p = Path(P.EVTOK) / "index.json"
    eval_h5_p = Path(P.EVAL_H5)
    shas[str(ev_index_p)] = sha256(ev_index_p)
    ev_idx = json.loads(ev_index_p.read_text())

    zdino = np.load(mid4_eval_dir / "dino_mid4.npz", allow_pickle=False)
    zm = {s: np.load(mid4_eval_dir / f"M_s{s}_e30.npz", allow_pickle=False) for s in PT_SEEDS}
    zc = {s: np.load(mid4_eval_dir / f"PTC_s{s}_e30.npz", allow_pickle=False) for s in PT_SEEDS}
    zr1 = {s: np.load(pm_eval_dir / f"R1_s{s}_e30.npz", allow_pickle=False) for s in PT_SEEDS}

    def cloth_mask_stack(imgs_u8):
        # objects(frames) -> (dict of per-frame values, cloth masks (n, h, w))
        return np.asarray(objects(np.asarray(imgs_u8))[1], dtype=bool)

    sets_2d = (("nine/ind", "InD (1.00x)"), ("ln1/a010", "0.10x"), ("pr420/a420", "4.2x"))
    rows_idx = (0, 50)
    out_sets = {}
    max_px_diff_vs_stored = 0

    with h5py.File(eval_h5_p, "r") as eh:
        for skey, slabel in sets_2d:
            tok_f = np.load(Path(P.EVTOK) / ev_idx["sets"][skey]["file"], mmap_mode="r")
            per_row_model = {rname: [] for rname in ("Enc-Dec", "DINO-WM (B)", "M", "PT-C (C)", "R-TF (R1)")}
            ep_records = []
            for r in rows_idx:
                num = int(ev_idx["sets"][skey]["numbers"][r])
                q = num % 2
                gt_all = eh[skey + "/pixels"][r * P.L.T_RAW:(r + 1) * P.L.T_RAW][P.L.RAW5]  # (13, 224, 224, 3) uint8
                f_gt = gt_all[CLOTH_STEPS]
                ctx3 = gt_all[3]
                m_gt = cloth_mask_stack(f_gt)

                # Enc-Dec from stored evaluation real tokens
                tok_real = np.asarray(tok_f[r][P.L.RAW5], np.float32)
                im_ed = VR.draw(decs[q], tok_real[CLOTH_STEPS], dev)
                m_ed = cloth_mask_stack(im_ed)
                ed_m = mask_and_rgb_metrics_2d(im_ed, f_gt, m_ed, m_gt, ctx3)
                per_row_model["Enc-Dec"].append(ed_m)

                def eval_seed_list(tok_list, stored_px_list):
                    nonlocal max_px_diff_vs_stored
                    seed_ms = []
                    for tk, st_px in zip(tok_list, stored_px_list):
                        im = VR.draw(decs[q], np.asarray(tk, np.float32)[CLOTH_STEPS], dev)
                        mk = cloth_mask_stack(im)
                        px_here = mk.sum(axis=(-2, -1)).astype(np.float64)
                        max_px_diff_vs_stored = max(max_px_diff_vs_stored, int(np.max(np.abs(px_here - st_px))))
                        seed_ms.append(mask_and_rgb_metrics_2d(im, f_gt, mk, m_gt, ctx3))
                    return {mk_k: float(np.mean([sm[mk_k] for sm in seed_ms])) for mk_k in seed_ms[0]}

                b_m = eval_seed_list(
                    [zdino[f"video_tokens/mid4_s{s}_e15/{skey}/{r}"] for s in (1, 2, 3)],
                    [zdino[f"px/roll_shared/mid4_s{s}_e15/{skey}"][r, CLOTH_STEPS] for s in (1, 2, 3)],
                )
                m_m = eval_seed_list(
                    [zm[s][f"video_tokens/{skey}/{r}"] for s in PT_SEEDS],
                    [zm[s][f"px/roll/{skey}"][r, CLOTH_STEPS] for s in PT_SEEDS],
                )
                c_m = eval_seed_list(
                    [zc[s][f"video_tokens/{skey}/{r}"] for s in PT_SEEDS],
                    [zc[s][f"px/roll/{skey}"][r, CLOTH_STEPS] for s in PT_SEEDS],
                )
                r1_m = eval_seed_list(
                    [zr1[s][f"video_tokens/{skey}/{r}"] for s in PT_SEEDS],
                    [zr1[s][f"px/roll/{skey}"][r, CLOTH_STEPS] for s in PT_SEEDS],
                )
                for rname, mdict in (("DINO-WM (B)", b_m), ("M", m_m), ("PT-C (C)", c_m), ("R-TF (R1)", r1_m)):
                    per_row_model[rname].append(mdict)
                ep_records.append({"row": r, "episode_number": num, "decoder_parity": q, "Enc-Dec": ed_m, "DINO-WM (B)": b_m, "M": m_m, "PT-C (C)": c_m, "R-TF (R1)": r1_m})

            out_sets[skey] = {
                "label": slabel,
                "episodes_decoded": list(rows_idx),
                "mean": {
                    rname: {k: fl(np.mean([d[k] for d in dlist])) for k in dlist[0]}
                    for rname, dlist in per_row_model.items()
                },
                "per_episode": ep_records,
            }

    return {
        "note": "저장된 rollout 기반 Physics-IQ 스타일 사후 서술 지표 (각 평가 npz 내 저장된 video_tokens row 0, 50 을 공유 디코더 D0/D1 로 CPU 복원, t=4..12; B 는 seed 1-3 e15 평균, M/C/R1 은 seed 0-2 e30 평균)",
        "max_abs_cloth_px_diff_cpu_vs_gpu_eval": int(max_px_diff_vs_stored),
        "sizes": out_sets,
    }


# ==============================================================================
# Markdown Formatting
# ==============================================================================

def f3(x):
    return "–" if x is None else f"{x:.3f}"


def f4(x):
    return "–" if x is None else f"{x:.4f}"


def f1(x):
    return "–" if x is None else f"{x:.1f}"


def fmt_ci(d, digits=3):
    fn = f3 if digits == 3 else f4 if digits == 4 else f1
    if d is None or d.get("value") is None:
        return "–"
    return f"{fn(d['value'])} [{fn(d['lo'])}, {fn(d['hi'])}]"


def render_markdown(res):
    L = [
        "# 물리 보존 위반 및 Physics-IQ 스타일 시공간 롤아웃 사후 서술 지표 (`2026-12-09`)",
        "",
        "이미 검증·봉인된 평가 출력(`.npz`, `early_fill_values.json`, 저장 영상 프레임·토큰)만 CPU 에서 읽어 계산한 **사후 서술 지표(post-hoc descriptive metrics)** 이다.",
        "",
        "## 1. [1순위-1] ACWM-Phys Pour Water: 전체 화면 물 총량 보존 위반 및 붓기 전 인과 순서 위반 통합 표 (`t = 4..59`)",
        "",
        "- **총 물 픽셀 `W_tot(t)`**: 10월 검증 마스크(`HSV H ∈ [98, 110], S > 70, V > 100`)로 측정한 전체 `224×224` 화면(컵 + 물줄기 + 상자) 물 픽셀 수.",
        "- **보존 위반 지표**: (a) 초기 대비 상대 드리프트 `|W_tot(t) - W_tot(4)| / max(W_tot(4), 1)` 의 step `4..59` 평균·최대, (b) Real 대비 상대 총량 오차 `|W_tot(X, t) - W_tot(Real, t)| / max(W_tot(Real, t), 1)` 평균 및 부호 있는 비 `W_tot(X, t) / max(W_tot(Real, t), 1)` 평균, (c) `PT-C − DINO-WM` 짝 차이(10,000회 episode multinomial bootstrap 95 % CI, `default_rng(0)`).",
        "- **인과 순서 위반 병기**: 검증 완료된 `early_fill_values.json` (`8fa50a89`) 의 붓기 전(`k = 4 .. t_pour(Real)-1`) 상자 띠 정규화 비 `r_early` 및 3-step 이상 이른 채움 비율 `S_early`.",
        "",
        "### 1.1 통합 요약 표 (총량 보존 위반 + 인과 순서 위반)",
        "",
        "| Group (`n`) | 행 | 초기 드리프트 평균 (`max`) | Real 대비 총량 상대오차 [95 % CI] | 부호 있는 총량 비 `W_tot(X)/W_tot(Real)` | 붓기 전 이른 채움 `r_early` (`S_early`) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    pour = res["pour_water_conservation"]
    for g in ("high", "low", "ind"):
        gd = pour["groups"][g]
        ef = gd["causal_early_fill_summary"]
        ef_map = {
            "Real": f"{f3(ef['Real_r_early'])} (0.000)",
            "Enc-Dec": f"{f3(ef['EncDec_r_early'])} (0.000)",
            "DINO-WM": f"{f3(ef['DINOWM_r_early'])} ({f3(ef['DINOWM_S_early_ge3'])})",
            "PT-C": f"{f3(ef['PTC_r_early'])} ({f3(ef['PTC_S_early_ge3'])})",
        }
        for rname in ("Real", "Enc-Dec", "DINO-WM", "PT-C"):
            rr = gd["rows"][rname]
            dm = rr["initial_drift_mean"]["value"]
            dx = rr["initial_drift_max"]["value"]
            re_ci = fmt_ci(rr["rel_err_vs_real_mean"]) if rname not in ("Real",) else "0.000 [0.000, 0.000]"
            sr = f3(rr["signed_ratio_vs_real_mean"]["value"])
            L.append(
                f"| {POUR_GROUP_LABELS[g]} (`{gd['episodes']}`) | {rname} | `{f3(dm)}` (`{f3(dx)}`) | `{re_ci}` | `{sr}` | `{ef_map[rname]}` |"
            )
        pd = gd["paired_PTC_minus_DINOWM"]
        dr_ef = ef["Delta_r_PTC_minus_DINOWM"]
        L.append(
            f"| {POUR_GROUP_LABELS[g]} (`{gd['episodes']}`) | **짝 차이 (`PT-C − DINO-WM`)** | "
            f"`{fmt_ci(pd['initial_drift_mean'])}` (max `{fmt_ci(pd['initial_drift_max'])}`) | "
            f"`{fmt_ci(pd['rel_err_vs_real_mean'])}` | `{fmt_ci(pd['signed_ratio_vs_real_mean'])}` | "
            f"`Δ_r = {fmt_ci(dr_ef)}` |"
        )

    L += [
        "",
        "## 2. [1순위-2] Cloth `mid4` 면적 보존 위반 (`t = 4..12`, 3-seed 평균 및 95 % CI)",
        "",
        "- **행 구성**: `Real` (`counts.npz`), `Enc-Dec` (`vread.npz` 공유 디코더), `DINO-WM (B)` (gate 통과 3개 seed `1, 2, 3`), `M` (seed `0, 1, 2`), `PT-C (C)` (seed `0, 1, 2`), `R-TF (R1)` (seed `0, 1, 2`).",
        "- **지표 정의**: (a) Real 대비 상대 면적 오차 `|A(X, t) - A(Real, t)| / max(A(Real, t), 1)` (`t = 4..12` 평균; `0.10x` 에서는 `A(Real, t) > 0` 구간 기준값도 병기), (b) 부호 있는 면적 비 `A(X, t) / max(A(Real, t), 1)`, (c) 연속 rollout step 간 면적 변동 `|A(X, t) - A(X, t-1)| / max(A(X, 4), 1)` (`t = 5..12` 평균). 대괄호는 10,000회 episode bootstrap 95 % CI 이고 괄호는 3-seed `[min, max]` 범위다.",
        "",
        "| 크기 (`n=100`) | 행 | Real 대비 상대 면적 오차 [95 % CI] (seed 범위) | 부호 있는 면적 비 `A(X)/A(Real)` | step-to-step 면적 변동 `|ΔA|/A(4)` [95 % CI] (seed 범위) |",
        "|---|---|---:|---:|---:|",
    ]
    cloth = res["cloth_mid4_conservation"]
    for skey, slabel in CLOTH_PRIMARY_SIZES:
        sd = cloth["sizes"][skey]
        for rname in ("Real", "Enc-Dec", "DINO-WM (B)", "M", "PT-C (C)", "R-TF (R1)"):
            rm = sd["rows"][rname]["metrics"]
            re_m = rm["rel_area_err_vs_real"]
            sv_m = rm["step_area_var_over_A4"]
            sr_m = rm["signed_area_ratio_vs_real"]
            seed_re = f" ({f3(re_m['seed_min'])}–{f3(re_m['seed_max'])})" if sd["rows"][rname]["n_seeds"] > 1 else ""
            seed_sv = f" ({f3(sv_m['seed_min'])}–{f3(sv_m['seed_max'])})" if sd["rows"][rname]["n_seeds"] > 1 else ""
            pos_note = ""
            if skey == "ln1/a010" and rname != "Real":
                pos_note = f" (`A_Real>0`: `{f3(rm['rel_area_err_vs_real_pos_only']['value'])}`)"
            L.append(
                f"| {slabel} | {rname} | `{fmt_ci(re_m)}`{seed_re}{pos_note} | `{f3(sr_m['value'])}` | `{fmt_ci(sv_m)}`{seed_sv} |"
            )
        for pkey in ("PT-C (C) - DINO-WM (B)", "R-TF (R1) - PT-C (C)"):
            pm = sd["paired_differences"][pkey]
            L.append(
                f"| {slabel} | **짝 차이 (`{pkey}`)** | `{fmt_ci(pm['rel_area_err_vs_real'])}` | `{fmt_ci(pm['signed_area_ratio_vs_real'])}` | `{fmt_ci(pm['step_area_var_over_A4'])}` |"
            )

    L += [
        "",
        "## 3. [2순위] 저장된 rollout 기반 Physics-IQ 스타일 사후 서술 지표",
        "",
        "### 3.1 전체 평가 에피소드 기준 1D 면적 IoU 및 시간 일관성 (`C_temp = 1 / (1 + e_temp)`)",
        "",
        "| 데이터셋 · 조건 | 행 | 1D Area IoU (↑) [95 % CI] | 시간 변화율 오차 `e_temp` (↓) | Temporal Area-Consistency `C_temp` (↑) [95 % CI] |",
        "|---|---|---:|---:|---:|",
    ]
    for g in ("high", "low", "ind"):
        gd = pour["groups"][g]
        for rname in ("Enc-Dec", "DINO-WM", "PT-C"):
            rr = gd["rows"][rname]
            L.append(
                f"| Pour Water {POUR_GROUP_LABELS[g]} (`n={gd['episodes']}`) | {rname} | "
                f"`{fmt_ci(rr['area_iou_1d'])}` | `{f3(rr['temporal_delta_err']['value'])}` | `{fmt_ci(rr['temporal_consistency'])}` |"
            )
    for skey, slabel in CLOTH_PRIMARY_SIZES:
        sd = cloth["sizes"][skey]
        for rname in ("Enc-Dec", "DINO-WM (B)", "M", "PT-C (C)", "R-TF (R1)"):
            rm = sd["rows"][rname]["metrics"]
            L.append(
                f"| Cloth `mid4` {slabel} (`n=100`) | {rname} | "
                f"`{fmt_ci(rm['area_iou_1d'])}` | `{f3(rm['temporal_delta_err']['value'])}` | `{fmt_ci(rm['temporal_consistency'])}` |"
            )

    piq_pour = res.get("physics_iq_2d_pour_water")
    if piq_pour is not None:
        L += [
            "",
            "### 3.2 2D 시공간 마스크·픽셀 지표 — Pour Water 저장 디코딩 프레임 (`n=5` 대표 episode, `t = 4..59`, 사후 서술)",
            "",
            "| 영역 | 행 | Spatial IoU (↑) | Weighted Spatial IoU (↑) | RGB MSE (↓) | RGB L1 (↓) | Temporal Area-Consistency (↑) |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for region_key, region_lbl in (
            ("full_screen_mean", "전체 화면 (5 ep 평균)"),
            ("box_band_mean", "상자 띠 (5 ep 평균)"),
            ("high_only_box_band_mean", "상자 띠 (`high` 2 ep 평균)"),
        ):
            for rname in ("DINO-WM", "PT-C"):
                m = piq_pour["summary"][rname][region_key]
                L.append(
                    f"| {region_lbl} | {rname} | `{f3(m['spatial_iou'])}` | `{f3(m['weighted_spatial_iou'])}` | "
                    f"`{f4(m['rgb_mse'])}` | `{f4(m['rgb_l1'])}` | `{f3(m['temporal_area_consistency'])}` |"
                )

    piq_cloth = res.get("physics_iq_2d_cloth_mid4")
    if piq_cloth is not None:
        L += [
            "",
            f"### 3.3 2D 시공간 마스크·픽셀 지표 — Cloth `mid4` 저장 `video_tokens` 공유 디코더 복원 (각 크기 row `0, 50`, `t = 4..12`, 사후 서술; GPU 평가 픽셀 수 대비 최대 절대차 `{piq_cloth['max_abs_cloth_px_diff_cpu_vs_gpu_eval']} px`)",
            "",
            "| 크기 (`n=2` 저장 토큰 ep) | 행 | Spatial IoU (↑) | Weighted Spatial IoU (↑) | RGB MSE (↓) | RGB L1 (↓) | Temporal Area-Consistency (↑) |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for skey, slabel in CLOTH_PRIMARY_SIZES:
            sm = piq_cloth["sizes"][skey]["mean"]
            for rname in ("Enc-Dec", "DINO-WM (B)", "M", "PT-C (C)", "R-TF (R1)"):
                m = sm[rname]
                L.append(
                    f"| {slabel} | {rname} | `{f3(m['spatial_iou'])}` | `{f3(m['weighted_spatial_iou'])}` | "
                    f"`{f4(m['rgb_mse'])}` | `{f4(m['rgb_l1'])}` | `{f3(m['temporal_area_consistency'])}` |"
                )
    return "\n".join(L) + "\n"


def run_all(
    root: Path,
    pour_eval_dir: Path = None,
    early_json_path: Path = None,
    counts_path: Path = None,
    vread_path: Path = None,
    mid4_eval_dir: Path = None,
    pm_eval_dir: Path = None,
    pour_frames_npz: Path = None,
    skip_cloth_2d: bool = False,
    threads: int = 8,
):
    t0 = time.time()
    pour_eval_dir = pour_eval_dir or (root / "runs" / "ptc_other" / "pour" / "eval")
    early_json_path = early_json_path or (root / "results" / "ptc_other" / "early_fill" / "out" / "early_fill_values.json")
    counts_path = counts_path or (root / "runs" / "lehami_cloth" / "prep" / "counts.npz")
    vread_path = vread_path or (root / "runs" / "lc6_patch" / "stage0" / "vread.npz")
    mid4_eval_dir = mid4_eval_dir or (root / "runs" / "cloth_mid4" / "eval")
    pm_eval_dir = pm_eval_dir or (root / "runs" / "ptc_mech" / "eval")
    pour_frames_npz = pour_frames_npz or (root / "runs" / "paper_videos_20261209" / "pour_water" / "frames.npz")

    shas_before = {}
    pour_res = compute_pour_conservation(pour_eval_dir, early_json_path, shas_before)
    cloth_res = compute_cloth_conservation(counts_path, vread_path, mid4_eval_dir, pm_eval_dir, shas_before)
    piq_pour = compute_pour_physics_iq_2d(pour_frames_npz, shas_before)
    piq_cloth = None if skip_cloth_2d else compute_cloth_physics_iq_2d(root, mid4_eval_dir, pm_eval_dir, shas_before, threads=threads)

    # Verify every input file remained untouched
    unchanged = all(sha256(p) == h for p, h in shas_before.items())
    if not unchanged:
        raise RuntimeError("an input file changed during computation")

    return {
        "what": "저장된 rollout 기반 물리 보존 위반 및 Physics-IQ 스타일 시공간 사후 서술 지표 (2026-12-09)",
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seconds": round(time.time() - t0, 2),
        "inputs_unchanged": bool(unchanged),
        "inputs_sha256": {str(Path(p).relative_to(root)) if Path(p).is_relative_to(root) else p: h for p, h in sorted(shas_before.items())},
        "code_sha256": {"phys_violations_v1.py": sha256(__file__)},
        "pour_water_conservation": pour_res,
        "cloth_mid4_conservation": cloth_res,
        "physics_iq_2d_pour_water": piq_pour,
        "physics_iq_2d_cloth_mid4": piq_cloth,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(ROOT_DEFAULT))
    ap.add_argument("--out", default=str(HERE / "out"))
    ap.add_argument("--pour_eval_dir", default="")
    ap.add_argument("--early_json", default="")
    ap.add_argument("--counts_npz", default="")
    ap.add_argument("--vread_npz", default="")
    ap.add_argument("--mid4_eval_dir", default="")
    ap.add_argument("--pm_eval_dir", default="")
    ap.add_argument("--pour_frames_npz", default="")
    ap.add_argument("--skip_cloth_2d", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args(argv)

    out_dir = Path(a.out)
    json_out = out_dir / "phys_violations.json"
    md_out = out_dir / "phys_violations_tables.md"
    if json_out.exists() or md_out.exists():
        raise SystemExit(f"{out_dir} already has phys_violations outputs: never overwritten")

    res = run_all(
        root=Path(a.root),
        pour_eval_dir=Path(a.pour_eval_dir) if a.pour_eval_dir else None,
        early_json_path=Path(a.early_json) if a.early_json else None,
        counts_path=Path(a.counts_npz) if a.counts_npz else None,
        vread_path=Path(a.vread_npz) if a.vread_npz else None,
        mid4_eval_dir=Path(a.mid4_eval_dir) if a.mid4_eval_dir else None,
        pm_eval_dir=Path(a.pm_eval_dir) if a.pm_eval_dir else None,
        pour_frames_npz=Path(a.pour_frames_npz) if a.pour_frames_npz else None,
        skip_cloth_2d=a.skip_cloth_2d,
        threads=a.threads,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    for p, txt in (
        (json_out, json.dumps(res, indent=1, ensure_ascii=False) + "\n"),
        (md_out, render_markdown(res)),
    ):
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(txt)
        tmp.replace(p)
    print(f"wrote {json_out} and {md_out} ({res['seconds']} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
