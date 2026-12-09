"""The R-TF row of the mid4 figures v3: R1 (PT-C form trained with teacher forcing), three seeds 0, 1, 2 (Paper 2026-12-09; Coder2). Same computation as r1row.py
(passed, not changed), repeated for each seed: a seed = the mean of its five checkpoints R1_s<k>_e26..e30, the row = the mean of the seeds, as for the C and M rows.
The R1 files must have the sha256 of Hardware's list for their seed (runs/lab/hardware/pm/lists/R1_s<k>_eval.sha256); the PT-C seeds recomputed the same way must
equal the stored values of m4f_values.json (else the script stops). Passed mid4 report code imported unchanged (m4_report, m4_report_f)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figcommon as F  # noqa: E402
import fig_size_readout as FS  # noqa: E402
import fig_u_k as FK  # noqa: E402

SEEDS = (0, 1, 2)
KS = (26, 27, 28, 29, 30)
EVAL = F.ROOT / "runs" / "ptc_mech" / "eval"
LISTS = F.ROOT / "runs" / "lab" / "hardware" / "pm" / "lists"
LABEL = "Ours, teacher-forced"
STYLE = {"color": "#7b3f61", "marker": "D"}
SHIFT = 1.07  # x shift of the R-TF seed markers (log axis), right of the PT-C markers (1.035)
TOL = 1e-9


def labs(s):
    return [f"R1_s{s}_e{j}" for j in KS]


def list_path(s):
    return LISTS / f"R1_s{s}_eval.sha256"


def checked_files():
    """the 15 R1 files, each with the sha256 Hardware listed for its seed"""
    out = {}
    for s in SEEDS:
        want = {l.split()[1]: l.split()[0] for l in open(list_path(s)) if l.strip()}
        for j in KS:
            p = EVAL / f"R1_s{s}_e{j}.npz"
            h = F.sha256(p)
            if want.get(f"eval/{p.name}") != h:
                raise SystemExit(f"{p}: sha256 differs from {list_path(s)}")
            out[str(p)] = h
    return out


def load_data():
    """m4_report_f.load (the mid4 rows) with the R1 run-checkpoints of the three seeds added"""
    sys.path.insert(0, str(FK.MID4))
    import m4_report as R
    import m4_report_f as RF
    D = RF.load(str(FK.EVAL), np.load(FK.VREAD, allow_pickle=False), np.load(FK.COUNTS, allow_pickle=False))
    for s in SEEDS:
        for j, lab in zip(KS, labs(s)):
            z = np.load(EVAL / f"{lab}.npz", allow_pickle=False)
            m = json.loads(str(z["meta"]))
            assert (m["kind"], m["arm"], m["seed"]) == ("PT", "TF", s), f"{lab}: not the R1 run"
            assert all(m["names_equal"][t] for t in D.real), f"{lab}: episode names differ"
            D.rows[lab] = {t: {"roll": z[f"px/roll/{t}"], "one": z[f"px/one/{t}"], "z1": z[f"z1/{t}"], "copy": z[f"z1/copy/{t}"]} for t in D.real}
    return D, R, RF


def size_points(D, R, RF, stored):
    """figure 1 v3: {size: {"mean": y, "mean_g": g or None, "seeds": {k: {value, lo, hi, g}}}}; the check of the PT-C seeds against m4f_values' C_g_roll and gate"""
    pts, diff = {}, []
    c_seeds = [k for k in FS.SEEDS if stored["per_seed"][k]["C"]["unread"] is None and not stored["per_seed"][k]["C"]["diverged"]]
    for name, rec in stored["sizes"].items():
        if not rec["V-read-D"]:
            continue
        x, side = float(rec["size"]), rec["side"]
        per = {}
        for s in SEEDS:
            c = [RF.lab_c(str(s), j) for j in R.KS] if str(s) in c_seeds else []
            dr = R.oor_draws(D, name, labs(s) + c)
            per[str(s)] = FS.seed_point(R.band(np.mean([dr[l]["g_roll"] for l in labs(s)], 0)), side)
            if c:
                mine = R.band(np.mean([dr[l]["g_roll"] for l in c], 0))
                theirs = rec["seeds"][str(s)]["C_g_roll"]
                diff += [abs(mine[q] - theirs[q]) for q in ("value", "lo", "hi")]
        gm = float(np.mean([p["g"] for p in per.values()]))
        pts[x] = {"set": name, "side": side, "mean": FS.turn(gm, side), "mean_g": gm, "seeds": per}
    ld = {l: R.in_range(D, l) for s in SEEDS for l in labs(s)}
    ldc = {RF.lab_c(k, j): R.in_range(D, RF.lab_c(k, j)) for k in c_seeds for j in R.KS}
    for name, x in FS.IN_SIZES.items():
        per = {}
        for s in SEEDS:
            lv = [np.log(ld[l]["sets"][name]["P_roll"] / ld[l]["sets"][name]["P_EncDec"]) for l in labs(s)]
            per[str(s)] = {"value": float(np.exp(np.mean(lv))), "lo": None, "hi": None, "labels": labs(s)}
        pts[x] = {"set": name, "side": "in", "mean": float(np.exp(np.mean([np.log(p["value"]) for p in per.values()]))), "seeds": per}
        for l, v in ldc.items():
            g = stored["gate"][l]["sets"][name]
            diff += [abs(v["sets"][name][q] - g[q]) for q in ("P_roll", "P_EncDec")]
    check = {"what": "PT-C seeds " + ",".join(c_seeds) + " computed the same way vs m4f_values (C_g_roll value, lo, hi; gate P_roll, P_EncDec)",
             "max_abs_diff": float(max(diff)), "tol": TOL, "passed": bool(max(diff) <= TOL)}
    if not check["passed"]:
        raise SystemExit("PT-C recomputed differs from m4f_values.json")
    return pts, check


def step_u(D, R, stored):
    """figure 3 v3: {panel: {"seeds": {k: u(k), k = 1..9}, "mean": [...]}}"""
    out = {}
    for s, short, _ in FK.PANELS:
        d = stored["sizes"][s]["d"]["value"]
        per = {str(k): np.mean([R.step_g(D, s, l)["roll"] for l in labs(k)], 0) / d for k in SEEDS}
        out[short] = {"seeds": {k: [float(x) for x in v] for k, v in per.items()}, "mean": [float(x) for x in np.mean(list(per.values()), 0)]}
    return out
