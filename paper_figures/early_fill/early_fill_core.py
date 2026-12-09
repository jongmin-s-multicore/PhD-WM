"""Pour Water early-fill shared metrics and paired bootstrap (Coder1 2026-12-09).
Implements the identical mathematical definitions of:
  - results/lab/design/20261208_ptc_other_datasets/design.md section 24 (sha256 c0d199bc64840379; descriptive on stored ACWM Pour Water)
  - results/lab/design/20261209_water_acwm_match/design.md section 22 (sha256 9d0240ee846b33b7; pre-registered H-early on water_acwm_match)

Definitions (224x224 box-band water pixel counts B_X(ep, k) at model steps k = 0..59; rollout evaluated on k = 4..59):
  - B_end(ep)   = mean_{k=50..59} B_Real(ep, k)
  - theta(ep)   = max(100.0, 0.10 * B_end(ep))   (same theta(ep) used for Real, Enc-Dec, and every model row)
  - t_pour(X)   = min { k in [4, 59] : B_X(ep, k) >= theta(ep) }; None ("문턱 미도달") when never reached in 4..59
  - Quantity 1 (early fill, on episodes with t_pour(Real) is finite and t_pour(Real) >= 5; excluded count recorded):
      P_early(X, ep) = mean_{k = 4 .. t_pour(Real, ep) - 1} B_X(ep, k)
      r_early(X, ep) = P_early(X, ep) / B_end(ep)
      For a multi-checkpoint row (e.g. PT-C e26..e30, DINO-WM e14..e15), per-episode P_early and r_early are averaged across checkpoints first.
      Paired differences per episode (X - Y, e.g. PT-C - DINO-WM):
        Delta_early = mean_ep(P_early(X) - P_early(Y)), Delta_r = mean_ep(r_early(X) - r_early(Y))
        95 % CI via paired episode multinomial bootstrap (np.random.default_rng(0), 10,000 draws).
  - Quantity 2 (fill timing difference):
      On episodes where both t_pour(Real) and t_pour(X) are finite: Delta_t(X) = t_pour(X) - t_pour(Real) (group mean and median);
      unreached episode count recorded separately. For multi-checkpoint rows, Delta_t is computed per checkpoint then averaged across checkpoints
      (and also computed on the checkpoint-averaged trajectory for reference; per-checkpoint mean is primary, matching S_early's rule).
      S_early(X): among episodes with t_pour(Real) >= 5, the share where t_pour(X) is finite and t_pour(X) <= t_pour(Real) - 3
      (averaged over checkpoints for multi-checkpoint rows); also share_early_1 where t_pour(X) < t_pour(Real) (at least 1 step early).
  - V-early-read:
      mean_ep P_early(Enc-Dec) < 100.0 px AND median_ep |t_pour(Enc-Dec) - t_pour(Real)| <= 1.0 step
      (plus, when require_usable_share=True for water_acwm_match 22.1: share of episodes with t_pour(Real) >= 5 is >= 0.80).
  - H-early mark on Delta_r = r_early(X) - r_early(Y) (22.2):
      Delta_r <= -0.10 and hi < 0   -> "PT-C 가 덜 미리 그린다" (or "<X> 가 덜 미리 그린다")
      Delta_r >= +0.10 and lo > 0   -> "PT-C 가 더 미리 그린다"
      |Delta_r| < 0.05 and -0.10 <= lo and hi <= +0.10 -> "다르지 않다"
      otherwise -> "가르지 못함"
"""
import hashlib
from pathlib import Path

import numpy as np

K_START, K_END = 4, 60          # steps 4..59 inclusive
END_SLICE = slice(50, 60)       # steps 50..59 inclusive
THETA_FLOOR, THETA_FRAC = 100.0, 0.10
MIN_T_POUR_REAL = 5
EARLY_LEAD_STEPS = 3
DRAWS = 10_000


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fl(x):
    if x is None:
        return None
    x = float(x)
    return x if np.isfinite(x) else None


def episode_thresholds(real_band):
    """real_band (n, 60) -> (b_end (n,), theta (n,)) float64."""
    r = np.asarray(real_band, np.float64)
    assert r.ndim == 2 and r.shape[1] == K_END, r.shape
    b_end = r[:, END_SLICE].mean(axis=1)
    theta = np.maximum(THETA_FLOOR, THETA_FRAC * b_end)
    return b_end, theta


def t_pour_of(band, theta):
    """band (n, 60), theta (n,) -> list of length n with int step k in [4, 59] or None if never >= theta."""
    b = np.asarray(band, np.float64)
    th = np.asarray(theta, np.float64)
    assert b.shape[0] == th.shape[0] and b.shape[1] == K_END
    out = []
    for i in range(b.shape[0]):
        seg = b[i, K_START:K_END]
        if not np.isfinite(seg).all():
            raise ValueError(f"non-finite band pixel count at episode {i} inside steps 4..59")
        hits = np.where(seg >= th[i])[0]
        out.append(int(K_START + hits[0]) if len(hits) else None)
    return out


def early_per_episode(band, t_real, b_end):
    """For one trajectory array band (n, 60), t_real list[int|None], b_end (n,) ->
    usable_idx (1D int array where t_real >= 5), p_early (len(usable),), r_early (len(usable),)."""
    b = np.asarray(band, np.float64)
    usable = np.array([i for i, t in enumerate(t_real) if t is not None and t >= MIN_T_POUR_REAL], dtype=np.int64)
    p_early = np.empty(len(usable), dtype=np.float64)
    r_early = np.empty(len(usable), dtype=np.float64)
    for j, i in enumerate(usable):
        p = float(b[i, K_START:t_real[i]].mean())
        p_early[j] = p
        r_early[j] = p / float(b_end[i]) if b_end[i] > 0 else np.nan
    return usable, p_early, r_early


def timing_one_ckpt(band, theta, t_real):
    """Timing stats for a single checkpoint array band (n, 60) against t_real:
    - unreached_count (over all n episodes)
    - finite_both_count, delta_t_mean, delta_t_median (over episodes where both t_X and t_real are finite)
    - s_early_ge3, s_early_ge1 (among episodes with t_real >= 5: share where t_X is finite and <= t_real - 3, or < t_real)
    - abs_diff_median (median |t_X - t_real| over finite_both, used by V-early-read for Enc-Dec)."""
    tx = t_pour_of(band, theta)
    n = len(tx)
    unreached = sum(1 for t in tx if t is None)
    diffs = [tx[i] - t_real[i] for i in range(n) if tx[i] is not None and t_real[i] is not None]
    usable = [i for i, t in enumerate(t_real) if t is not None and t >= MIN_T_POUR_REAL]
    if usable:
        s3 = sum(1 for i in usable if tx[i] is not None and tx[i] <= t_real[i] - EARLY_LEAD_STEPS) / len(usable)
        s1 = sum(1 for i in usable if tx[i] is not None and tx[i] < t_real[i]) / len(usable)
    else:
        s3, s1 = None, None
    return {
        "t_pour": tx,
        "unreached": int(unreached),
        "finite_both": int(len(diffs)),
        "delta_t_mean": fl(np.mean(diffs)) if diffs else None,
        "delta_t_median": fl(np.median(diffs)) if diffs else None,
        "abs_delta_t_median": fl(np.median(np.abs(diffs))) if diffs else None,
        "S_early_ge3": fl(s3),
        "S_early_ge1": fl(s1),
    }


def paired_boot_ci(vec, draws=DRAWS, seed=0):
    """Paired episode multinomial bootstrap 95 % CI on 1D array `vec` (n_usable,) with default_rng(seed)."""
    v = np.asarray(vec, np.float64)
    n = len(v)
    if n == 0 or not np.isfinite(v).all():
        return {"value": None, "lo": None, "hi": None, "n": int(n)}
    pt = float(v.mean())
    rng = np.random.default_rng(seed)
    w = rng.multinomial(n, np.full(n, 1.0 / n), size=draws).astype(np.float64)
    bs = (w @ v) / n
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"value": fl(pt), "lo": fl(lo), "hi": fl(hi), "n": int(n)}


def row_summary(cks_band, theta, t_real, b_end):
    """cks_band: list of (n, 60) arrays for one row (length 1 for Real/Enc-Dec/single-ckpt DINO-WM, length 5 for PT-C, length 2 for 2-ckpt DINO-WM).
    - P_early and r_early: averaged across checkpoints per episode first (design 24.1 / 22.1), then group mean and bootstrap CI.
    - S_early and timing: computed per checkpoint and averaged across checkpoints (also per_ckpt list kept)."""
    assert len(cks_band) >= 1
    p_list, r_list, tim_list = [], [], []
    usable_ref = None
    for arr in cks_band:
        usable, pe, re_ = early_per_episode(arr, t_real, b_end)
        if usable_ref is None:
            usable_ref = usable
        else:
            assert np.array_equal(usable_ref, usable)
        p_list.append(pe)
        r_list.append(re_)
        tim_list.append(timing_one_ckpt(arr, theta, t_real))
    p_ep = np.mean(p_list, axis=0)  # (n_usable,) checkpoint-averaged per episode
    r_ep = np.mean(r_list, axis=0)
    mean_curve = np.mean([np.asarray(a, np.float64).mean(axis=0) for a in cks_band], axis=0)  # (60,) group mean curve

    def avg_key(k):
        vs = [t[k] for t in tim_list if t[k] is not None]
        return fl(np.mean(vs)) if len(vs) == len(tim_list) else None

    return {
        "n_checkpoints": len(cks_band),
        "p_ep": p_ep,
        "r_ep": r_ep,
        "P_early_mean": fl(p_ep.mean()) if len(p_ep) else None,
        "r_early_mean": fl(r_ep.mean()) if len(r_ep) else None,
        "P_early_ci95": paired_boot_ci(p_ep) if len(p_ep) else {"value": None, "lo": None, "hi": None, "n": 0},
        "r_early_ci95": paired_boot_ci(r_ep) if len(r_ep) else {"value": None, "lo": None, "hi": None, "n": 0},
        "timing": {
            "unreached_mean": avg_key("unreached"),
            "unreached_per_ckpt": [t["unreached"] for t in tim_list],
            "finite_both_per_ckpt": [t["finite_both"] for t in tim_list],
            "delta_t_mean": avg_key("delta_t_mean"),
            "delta_t_median": avg_key("delta_t_median"),
            "abs_delta_t_median": avg_key("abs_delta_t_median"),
            "S_early_ge3": avg_key("S_early_ge3"),
            "S_early_ge1": avg_key("S_early_ge1"),
        },
        "mean_curve_steps_0_59": [fl(x) for x in mean_curve],
    }


def mark_h_early(delta_r_ci, x_label="PT-C"):
    """design 22.2 mark on Delta_r = r_early(X) - r_early(Y)."""
    v, lo, hi = delta_r_ci["value"], delta_r_ci["lo"], delta_r_ci["hi"]
    if None in (v, lo, hi):
        return "가르지 못함"
    if v <= -0.10 and hi < 0.0:
        return f"{x_label} 가 덜 미리 그린다"
    if v >= 0.10 and lo > 0.0:
        return f"{x_label} 가 더 미리 그린다"
    if abs(v) < 0.05 and lo >= -0.10 and hi <= 0.10:
        return "다르지 않다"
    return "가르지 못함"


def analyze_group(real_band, encdec_band, model_rows, require_usable_share=False, pairs=(("PT-C", "DINO-WM"),)):
    """Analyze one group (e.g., ind, low, high, or an amount a100, a200).
    model_rows: dict {row_name: list_of_(n, 60)_arrays}.
    pairs: iterable of (X_name, Y_name) for paired differences X - Y."""
    n_total = int(real_band.shape[0])
    b_end, theta = episode_thresholds(real_band)
    t_real = t_pour_of(real_band, theta)
    n_unreached_real = sum(1 for t in t_real if t is None)
    n_usable = sum(1 for t in t_real if t is not None and t >= MIN_T_POUR_REAL)
    n_excluded = n_total - n_usable
    usable_share = n_usable / n_total if n_total > 0 else 0.0

    rows_all = {"Real": [real_band], "Enc-Dec": [encdec_band], **model_rows}
    summaries = {nm: row_summary(cks, theta, t_real, b_end) for nm, cks in rows_all.items()}

    # V-early-read check on Enc-Dec
    ed_p = summaries["Enc-Dec"]["P_early_mean"]
    ed_med = summaries["Enc-Dec"]["timing"]["abs_delta_t_median"]
    ed_finite = summaries["Enc-Dec"]["timing"]["unreached_per_ckpt"][0] == n_unreached_real
    v_ok = (ed_p is not None and ed_p < 100.0 and ed_med is not None and ed_med <= 1.0)
    if require_usable_share:
        v_ok = bool(v_ok and usable_share >= 0.80)
    v_early = {
        "passed": bool(v_ok),
        "EncDec_P_early_mean_px": ed_p,
        "EncDec_abs_delta_t_median_steps": ed_med,
        "EncDec_same_unreached_as_Real": bool(ed_finite),
        "usable_episodes": int(n_usable),
        "total_episodes": int(n_total),
        "usable_share": fl(usable_share),
        "require_usable_share_ge_0.80": bool(require_usable_share),
    }

    comparisons = {}
    for x_nm, y_nm in pairs:
        if x_nm not in summaries or y_nm not in summaries:
            continue
        sx, sy = summaries[x_nm], summaries[y_nm]
        dp = paired_boot_ci(sx["p_ep"] - sy["p_ep"])
        dr = paired_boot_ci(sx["r_ep"] - sy["r_ep"])
        comparisons[f"{x_nm} vs {y_nm}"] = {
            "X": x_nm, "Y": y_nm,
            "Delta_early_px": dp,
            "Delta_r": dr,
            "mark_if_gated": mark_h_early(dr, x_label=x_nm),
        }

    # Strip raw per-episode vectors from JSON-serializable row dict
    clean_rows = {}
    for nm, s in summaries.items():
        clean_rows[nm] = {k: v for k, v in s.items() if k not in ("p_ep", "r_ep")}

    t_real_finite = [t for t in t_real if t is not None]
    return {
        "episodes_total": int(n_total),
        "episodes_usable_t_real_ge_5": int(n_usable),
        "episodes_excluded": int(n_excluded),
        "Real_unreached": int(n_unreached_real),
        "Real_t_pour_mean": fl(np.mean(t_real_finite)) if t_real_finite else None,
        "Real_t_pour_median": fl(np.median(t_real_finite)) if t_real_finite else None,
        "B_end_mean_px": fl(b_end.mean()),
        "theta_mean_px": fl(theta.mean()),
        "V_early_read": v_early,
        "rows": clean_rows,
        "comparisons": comparisons,
    }
