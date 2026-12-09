"""Analyst descriptive small-side (0.10, 0.26, 0.40x) reading of R-TF (R1) three seeds (s0, s1, s2),
matching pm_r1seeds_v2.py (4f79120c) and design/20261208_ptc_mechanism/result.md 19.1 (60.2) down to
every draw, seed-averaging rule, and display convention. Also emits 2.00, 2.48, 4.2x to cross-check
exact equality with pm_r1seeds_v2 / 19.1."""
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "results" / "lc6_patch"))
import lc6p_common as P  # noqa: E402

C = slice(4, 13)
IN = ["nine/a060", "nine/a080", "nine/ind", "nine/a125", "nine/a160"]
OOR = {
    "ln1/a010": ("small", "0.10"),
    "nine/a026": ("small", "0.26"),
    "nine/a040": ("small", "0.40"),
    "nine/a200": ("large", "2.00"),
    "nine/a248": ("large", "2.48"),
    "pr420/a420": ("large", "4.2"),
}
EDGE = {"small": "nine/a060", "large": "nine/a160"}
KS = (26, 27, 28, 29, 30)
E4M = ROOT / "runs" / "cloth_mid4" / "eval"
PM_RUNS = ROOT / "runs" / "ptc_mech"
B_SEEDS = {1: ["mid4_s1_e15"], 2: ["mid4_s2_e14", "mid4_s2_e15"], 3: ["mid4_s3_e14", "mid4_s3_e15"]}
DRAWS = 10000
LESS, MORE, SAME, UND = "R1 이 덜 옮긴다", "R1 이 더 옮긴다", "다르지 않다", "가르지 못함"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def rs(a):
    return np.nansum(np.asarray(a, np.float64)[:, C], 1)


def pct(x):
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) if len(x) else (None, None)


def main():
    out_path = Path(sys.argv[1])
    ins = {}

    def reg(p):
        p = Path(p)
        q = p.resolve()
        ins[str(q.relative_to(ROOT)) if str(q).startswith(str(ROOT) + "/") else str(p)] = sha(p)

    counts = dict(np.load(P.COUNTS, allow_pickle=False))
    vread = dict(np.load(P.RUNS / "stage0" / "vread.npz", allow_pickle=False))
    reg(P.COUNTS)
    reg(P.RUNS / "stage0" / "vread.npz")

    sets = IN + list(OOR)

    def load_c(files):
        out = {}
        for lab, f in files.items():
            reg(f)
            z = np.load(f, allow_pickle=False)
            out[lab] = {s: {"roll": z[f"px/roll/{s}"], "one": z[f"px/one/{s}"]} for s in sets}
        return out

    def load_d(f, labs):
        reg(f)
        z = np.load(f, allow_pickle=False)
        return {
            lab: {s: {"roll": z[f"px/roll_shared/{lab}/{s}"], "one": z[f"px/one_shared/{lab}/{s}"]} for s in sets}
            for lab in labs
        }

    rows = {}
    dm4 = E4M / "dino_mid4.npz"
    rows["B"] = {"labs": B_SEEDS, "data": load_d(dm4, [l for v in B_SEEDS.values() for l in v])}
    for name, pre in (("C", "PTC"), ("M", "M")):
        files = {f"{name}_s{s}_e{k}": E4M / f"{pre}_s{s}_e{k}.npz" for s in (0, 1, 2) for k in KS}
        rows[name] = {"labs": {s: [f"{name}_s{s}_e{k}" for k in KS] for s in (0, 1, 2)}, "data": load_c(files)}

    r1_files = {f"R1_s{s}_e{k}": PM_RUNS / "eval" / f"R1_s{s}_e{k}.npz" for s in (0, 1, 2) for k in KS}
    rows["R1"] = {"labs": {s: [f"R1_s{s}_e{k}" for k in KS] for s in (0, 1, 2)}, "data": load_c(r1_files)}

    n = {s: len(rows["C"]["data"]["C_s0_e26"][s]["roll"]) for s in sets}
    rr = {s: rs(np.asarray(counts[f"px/{s}"], np.float64)[: n[s]]) for s in sets}
    rp = {s: rs(np.asarray(vread[f"px_pair/{s}"], np.float64)[: n[s]]) for s in sets}
    Penc = {s: float(rp[s].sum() / rr[s].sum()) for s in sets}

    def cut(x, s):
        return rs(x)[: n[s]]

    def u_of(px, s, Wo=None, We=None):
        side, _ = OOR[s]
        ed = EDGE[side]
        so = cut(px, s)
        if Wo is None:
            Ps, Qs, Rs, Re = so.sum() / rr[s].sum(), Penc[s], rr[s].mean(), rr[ed].mean()
        else:
            Ps = (Wo @ so) / (Wo @ rr[s])
            Qs = (Wo @ rp[s]) / (Wo @ rr[s])
            Rs, Re = (Wo @ rr[s]) / len(so), (We @ rr[ed]) / len(rr[ed])
        sg = 1.0 if side == "small" else -1.0
        return sg * np.log(Ps / Qs) / np.abs(np.log(Rs / Re))

    def seedvals(data, labsby, s, kind="roll", Wo=None, We=None):
        return {sd: np.mean([u_of(data[l][s][kind], s, Wo, We) for l in labs], 0) for sd, labs in labsby.items()}

    def mark_two_or_more(D, lo, hi, us_, rs_):
        if D <= -0.10 and hi < 0 and max(us_) < min(rs_):
            return LESS
        if D >= 0.10 and lo > 0 and min(us_) > max(rs_):
            return MORE
        if abs(D) < 0.05 and -0.10 <= lo and hi <= 0.10:
            return SAME
        return UND

    res = {}
    for s, (side, sz) in OOR.items():
        ed = EDGE[side]
        rng = np.random.default_rng(0)
        no, ne = n[s], len(rr[ed])
        Wo = rng.multinomial(no, np.full(no, 1 / no), size=DRAWS).astype(np.float64)
        We = rng.multinomial(ne, np.full(ne, 1 / ne), size=DRAWS).astype(np.float64)

        real_mean_per_step = float(rr[s].mean() / 9.0)
        edge_mean_per_step = float(rr[ed].mean() / 9.0)
        d_val = float(np.abs(np.log(rr[s].mean() / rr[ed].mean())))
        vread_ok = bool(0.90 <= Penc[s] <= 1.10)

        pt = {r: seedvals(rows[r]["data"], rows[r]["labs"], s, "roll") for r in ("R1", "C", "B", "M")}
        bt = {r: np.mean(list(seedvals(rows[r]["data"], rows[r]["labs"], s, "roll", Wo, We).values()), 0) for r in ("R1", "C", "B", "M")}
        pt_one = {r: seedvals(rows[r]["data"], rows[r]["labs"], s, "one") for r in ("R1", "C", "B", "M")}

        rec = {
            "set": s,
            "side": side,
            "size": sz,
            "n": no,
            "edge_set": ed,
            "n_edge": ne,
            "Real_px_per_step_4_12": real_mean_per_step,
            "Real_edge_px_per_step_4_12": edge_mean_per_step,
            "P_EncDec": Penc[s],
            "V_read_D_pass": vread_ok,
            "d": d_val,
            "rows": {},
            "pairs": {},
        }
        for r in ("R1", "C", "B", "M"):
            lo_u, hi_u = pct(bt[r])
            rec["rows"][r] = {
                "u": float(np.mean(list(pt[r].values()))),
                "u_lo": lo_u,
                "u_hi": hi_u,
                "seed_values": {str(k): float(v) for k, v in pt[r].items()},
                "u_one": float(np.mean(list(pt_one[r].values()))),
                "u_one_seed_values": {str(k): float(v) for k, v in pt_one[r].items()},
            }
        ur1 = rec["rows"]["R1"]["u"]
        us_ = list(pt["R1"].values())
        for ref in ("C", "B", "M"):
            uref = rec["rows"][ref]["u"]
            rs_ = list(pt[ref].values())
            D = float(ur1 - uref)
            lo, hi = pct(bt["R1"] - bt[ref])
            mk_raw = mark_two_or_more(D, lo, hi, us_, rs_)
            mk = mk_raw if vread_ok else f"읽지 않음 (V-read-D, 서술 표시: {mk_raw})"
            rec["pairs"][f"R1 vs {ref}"] = {
                "u_ref": uref,
                "D": D,
                "lo": lo,
                "hi": hi,
                "mark": mk,
                "mark_if_read": mk_raw,
            }
        res[sz] = rec

    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out = {
        "meta": {
            "script": "analysis/ptc_mechanism/pm_r1seeds_small_v1.py",
            "script_sha256": sha(__file__),
            "matched_to": "pm_r1seeds_v2.py (4f79120c) and design/20261208_ptc_mechanism/result.md 19.1 (60.2)",
            "draws": DRAWS,
            "reading_utc": now,
        },
        "sizes": res,
        "inputs_sha256": ins,
    }
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
