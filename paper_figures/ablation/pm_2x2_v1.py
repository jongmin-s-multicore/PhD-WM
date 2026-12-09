"""VERSION 1: Analyst sealed reading of the PT-C mechanism design section 64 (design.md cf21402f: 64.1-64.5), cloth mid4 2 x 2 with three seeds
(C, R1, E3, R1b), written 2026-12-09 before any value of E3 seed 2, R1b seed 1 or R1b seed 2. A companion of pm_r1seeds_v2.py (4f79120c, passed,
frozen): same quantities and draws; nothing of v2 or pm_read_v31 is changed.

Quantities (as pm_r1seeds_v2): P = S(roll)/S(real) over model steps 4..12, P_EncDec = S(px_pair)/S(real) (lc6p_common COUNTS, stage0/vread.npz),
u (4.1) = sign * ln(P / P_EncDec) / |ln(R_s / R_edge)|, gate G1-G3 per checkpoint (G2 thresholds of v31), the 13.1 bootstrap: per size a new
default_rng(0), multinomial weights for the size first, then its edge set, 10,000 draws, the same draws for every row, seed and checkpoint, seed means
per draw. Sizes: 4.2 (pr420/a420, the verdict), 2.48 (nine/a248) and 2.00 (nine/a200) are narrative.

Rows: C = stored runs/cloth_mid4/eval/PTC_s<k>_e26..30.npz (seeds 0-2, read as stored, G2 beside); R1, R1b, E3 = RUNS/eval/<ROW>_s<k>_e26..30.npz
(RUNS = runs/ptc_mech), seeds 0-2.
Seed state of R1, R1b, E3 (64.1): "pass" = five files, no divergence, >= 4 of 5 checkpoints pass G1-G3 and (R1, R1b only) the two eye counts
(Analyst --eye JSON rows R1 / R1s<k>, R1b / R1bs<k>, E3 / E3s<k>; Engineer <eye2-dir>/vframe_eye2_<ROW>_s<k>.json, "checkpoints" keys <ROW>_s<k>_e<K>)
are present, equal per checkpoint, and the checkpoint passes both gate and eye; E3: no eye in the gate (descriptive: eye_agree and eye_pass are
written when both counts exist). "gate" = read but fewer than 4; "발산" = RUNS/<row lower>_s<k>/<ROW>_DIVERGED (R1b also R1_DIVERGED) or status.json
"diverged" naming <ROW>_s<k>; "읽지 못함" = fewer than five files (still running), an eye missing or the two eye counts differ (R1, R1b).
Two-row marks (64.2, as 60.2; A vs B; each row's value = mean over its passing seeds of the seed value; both rows need >= 2 passing seeds):
  "A 가 더 옮긴다": D = u_A - u_B >= +0.10, lo > 0, min_s u_A(s) > max_s u_B(s); "A 가 덜 옮긴다": D <= -0.10, hi < 0, max_s u_A(s) < min_s u_B(s);
  "다르지 않다": |D| < 0.05 and -0.10 <= lo, hi <= +0.10; else "가르지 못함". A row with fewer than 2 passing seeds: "가르지 못함 (<행> 의 통과 seed
  가 2 개 미만)"; P_EncDec of the size outside [0.90, 1.10]: "읽지 않음 (V-read-D)". Edges: R1b vs R1 (p, teacher forcing), E3 vs C (p, rollout),
  R1b vs E3 (teacher forcing, q only vs rollout), R1 vs C.
Interaction: S = seeds passing in R1, R1b and E3 (C always); d_s = (u_R1b,s - u_R1,s) - (u_E3,s - u_C,s); Delta_int = mean_{s in S} d_s; interval = 2.5 / 97.5 %
of the same draws. Verdicts at 4.2: H-tf-p 참 = "R1b 가 더 옮긴다"; 거짓 = "다르지 않다" or "R1b 가 덜 옮긴다"; else 가르지 못함 (R1b < 2 passing seeds also).
H-tf-p-only 참 = H-tf-p 참 and E3 vs C mark != "E3 가 더 옮긴다" and Delta_int >= +0.05, lo > 0, d_s > 0 for every s in S (|S| >= 2); 거짓 = H-tf-p 거짓,
or E3 vs C "E3 가 더 옮긴다", or (Delta_int <= 0 and hi < +0.05); else 가르지 못함 (|S| < 2: 가르지 못함 (네 행 모두 넘은 seed 가 2 개 미만)).
In-range bias (64.3): b = mean over k = 4..12 of ln(sum_ep roll_k / sum_ep px_pair_k) per in-range set (0.60, 0.80, 1.00, 1.25, 1.60), checkpoint mean per
seed, exp(b) beside, rows C, R1, E3, R1b, every seed with five files (whatever its gate). Arithmetic shift (not a measurement): Du_bias(A, B) =
-(b_A - b_B) / d with d = |ln(R_4.2 / R_1.60)| at 1.00 and 1.60 (row b = mean over the row's passing seeds). Caveat of H-tf-p (A = R1b, B = R1): at either of
the two sets Du_bias has the sign of D = u_R1b - u_R1 and (|Du_bias| >= 0.30 |D| or D - Du_bias < 0.10) -> the clause "범위 안 크기 치우침 차에서 식의 꼴로 나오는
크기가 (<1.00 배 값>, <1.60 배 값>) 으로 차의 상당 부분 또는 문턱을 건너 치우침과 가르지 못함 (측정 아님)" is added (the second condition is written as in the design;
for D < 0.10 it holds without a crossing: the flag is written with the numbers). H-tf-p-only: Du_bias_int = -[(b_R1b - b_R1) - (b_E3 - b_C)] / d with b = mean over S, same
clause when it has the sign of Delta_int and (|.| >= 0.30 |Delta_int| or Delta_int - Du_bias_int < 0.05). G (g.json, RUNS/cpu/e7/g.json or RUNS/e7/g.json) is copied beside.
Sentence (64.2): "teacher forcing 으로 학습한 PT-C 에서 p 를 빼면 (R1b) 4.2 배 천을 R1 보다 <표시> (cloth mid4, <세 seed | N seed, <행> seed k 는 <이유>>)" and
for H-tf-p-only; 세 seed = R1, R1b, E3 all three seeds pass.
Predictions 46-50 (64.5): 46 the three new runs (E3 s2, R1b s1, R1b s2) all pass (False when one is gate / 발산, "읽지 못함" while one is unread);
47 H-tf-p 참; 48 H-tf-p-only 참; 49 R1b vs E3 at 4.2 is "다르지 않다"; 50 b_R1b < b_R1 at both 1.00 and 1.60.
Usage: CUDA_VISIBLE_DEVICES= envs/dino_wm/bin/python -I pm_2x2_v1.py RUNS OUT_JSON --eye EYE [--eye2-dir D] [--draws N (tests only)]. Prints "wrote <path>".
Record problems (exit 3 after writing OUT): missing keys, episode counts that differ between files.
"""
import argparse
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
OOR = {"pr420/a420": "large", "nine/a248": "large", "nine/a200": "large"}
SZ = {"nine/a200": "2.00", "nine/a248": "2.48", "pr420/a420": "4.2"}
EDGE = {"small": "nine/a060", "large": "nine/a160"}
G2T = {"nine/a060": 0.20, "nine/a080": 0.10, "nine/ind": 0.10, "nine/a125": 0.10, "nine/a160": 0.20}
KS = (26, 27, 28, 29, 30)
E4M = ROOT / "runs" / "cloth_mid4" / "eval"
NEW = ("R1", "R1b", "E3")
EYE_REQ = {"R1": True, "R1b": True, "E3": False}
NR = "읽지 못함"
PROB = []
PT = {0: "은", 1: "은", 2: "는"}
CAV = "범위 안 크기 치우침 차에서 식의 꼴로 나오는 크기가 ({}, {}) 으로 차의 상당 부분 또는 문턱을 건너 치우침과 가르지 못함 (측정 아님)"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def rs(a):
    return np.nansum(np.asarray(a, np.float64)[:, C], 1)


def e1err(z1, cp):
    z1, cp = np.asarray(z1, np.float64)[:, C], np.asarray(cp, np.float64)[:, C]
    r = np.nanmean(z1, 1) / np.nanmean(cp, 1)
    r = r[np.isfinite(r)]
    return float(r.mean()) if len(r) else None


def pct(x):
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) if len(x) else (None, None)


def fs(v):
    return "NA" if v is None else f"{v:+.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("out")
    ap.add_argument("--eye", required=True)
    ap.add_argument("--eye2-dir", default=None)
    ap.add_argument("--draws", type=int, default=10000)
    a = ap.parse_args()
    RUNS, OUT, DRAWS = Path(a.runs), Path(a.out), a.draws
    ins = {}

    def reg(p):
        p = Path(p)
        if p.exists():
            q = p.resolve()
            ins[str(q.relative_to(ROOT)) if str(q).startswith(str(ROOT) + "/") else str(p)] = sha(p)
            return True
        return False

    counts = dict(np.load(P.COUNTS, allow_pickle=False))
    vread = dict(np.load(P.RUNS / "stage0" / "vread.npz", allow_pickle=False))
    reg(P.COUNTS)
    reg(P.RUNS / "stage0" / "vread.npz")
    sets = IN + list(OOR)
    R = {"meta": {"script_sha256": sha(__file__), "design": "ptc_mechanism cf21402f (64.1-64.5); quantities of pm_r1seeds_v2 4f79120c", "version": 1, "draws": DRAWS}}

    def load_c(files):
        out = {}
        for lab, f in files.items():
            reg(f)
            z = np.load(f, allow_pickle=False)
            miss = [f"{q}/{s}" for s in sets for q in ("px/roll", "z1", "z1/copy") if f"{q}/{s}" not in z.files]
            if miss:
                PROB.append(f"{Path(f).name}: keys missing {miss[:3]}")
                continue
            out[lab] = {s: {"roll": z[f"px/roll/{s}"], "z1": z[f"z1/{s}"], "cp": z[f"z1/copy/{s}"]} for s in sets}
        return out

    data = {"C": {}}
    states = {r: {} for r in NEW}
    eye1 = json.load(open(a.eye)) if reg(a.eye) else {}
    eye2_dir = Path(a.eye2_dir) if a.eye2_dir else ROOT / "results" / "lab" / "shared" / "engineer"
    cfiles = {f"C_s{s}_e{k}": E4M / f"PTC_s{s}_e{k}.npz" for s in (0, 1, 2) for k in KS}
    data["C"] = load_c(cfiles)
    seed_files = {}
    for row in NEW:
        data[row] = {}
        for sd in (0, 1, 2):
            files = {f"{row}_s{sd}_e{k}": RUNS / "eval" / f"{row}_s{sd}_e{k}.npz" for k in KS}
            have = [f for f in files.values() if f.exists()]
            d = RUNS / f"{row.lower()}_s{sd}"
            div = any((d / nm).exists() for nm in ((f"{row}_DIVERGED", "R1_DIVERGED") if row == "R1b" else (f"{row}_DIVERGED",)))
            sj = d / "status.json"
            if reg(sj):
                div = div or f"{row}_s{sd}" in json.load(open(sj)).get("diverged", [])
            ek = row if sd == 0 else f"{row}s{sd}"
            e1 = eye1.get(ek, {})
            f2 = eye2_dir / f"vframe_eye2_{row}_s{sd}.json"
            e2 = json.load(open(f2)) if reg(f2) else {}
            rec = {"files": len(have), "diverged": div, "analyst_eye_utc": e1.get("utc"), "engineer_eye_locked_utc": e2.get("locked_utc")}
            if div:
                rec["state"] = "발산"
            elif len(have) < 5:
                rec["state"] = NR
                rec["note"] = f"평가 file {len(have)} / 5"
            else:
                rec["state"] = "read"
                data[row].update(load_c(files))
            states[row][sd] = (rec, e1.get("checkpoints", {}), e2.get("checkpoints", {}))

    allf = [l for r in data for l in data[r]]
    n = {s: len(data["C"]["C_s0_e26"][s]["roll"]) for s in sets} if "C_s0_e26" in data["C"] else {}
    if not n:
        PROB.append("C seed 0 e26 not loaded")
        R["record_problems"] = PROB
        OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False))
        print("wrote", OUT)
        sys.exit(3)
    for r in data:
        for lab, dd in data[r].items():
            for s in sets:
                if len(dd[s]["roll"]) != n[s]:
                    PROB.append(f"{lab} {s}: {len(dd[s]['roll'])} episodes, C has {n[s]}")
    rr = {s: rs(np.asarray(counts[f"px/{s}"], np.float64)[: n[s]]) for s in sets}
    rp = {s: rs(np.asarray(vread[f"px_pair/{s}"], np.float64)[: n[s]]) for s in sets}
    Penc = {s: float(rp[s].sum() / rr[s].sum()) for s in sets}
    R["P_EncDec"] = Penc

    def cut(x, s):
        return rs(x)[: n[s]]

    def gate_of(dd):
        g1 = all(0.90 <= Penc[s] <= 1.10 for s in IN)
        ee = {s: abs(np.log(cut(dd[s]["roll"], s).sum() / rr[s].sum() / Penc[s])) for s in IN}
        g2 = all(ee[s] <= G2T[s] for s in IN)
        e1v = {s: e1err(dd[s]["z1"], dd[s]["cp"]) for s in IN}
        g3 = all(e1v[s] is not None and e1v[s] <= 0.80 for s in IN)
        return {"G1": g1, "G2": bool(g2), "G3": g3, "e": {s: float(v) for s, v in ee.items()}, "E1err": e1v, "pass": bool(g1 and g2 and g3)}

    passing = {r: [] for r in NEW}
    passing["C"] = [0, 1, 2]
    seed_rec = {r: {} for r in NEW}
    for row in NEW:
        for sd, (rec, c1, c2) in states[row].items():
            if rec["state"] == "read":
                labs = [f"{row}_s{sd}_e{k}" for k in KS]
                if not all(l in data[row] for l in labs):
                    rec["state"] = NR
                    rec["note"] = "file 의 key 없음"
                else:
                    g = {l: gate_of(data[row][l]) for l in labs}
                    rec["gate"] = g
                    p1 = {l: c1.get(l, {}).get("pass") for l in labs}
                    p2 = {l: c2.get(l, {}).get("pass") for l in labs}
                    both = all(v is not None for v in list(p1.values()) + list(p2.values()))
                    agree = both and all(bool(p1[l]) == bool(p2[l]) for l in labs)
                    rec["eye_both_present"], rec["eye_agree"] = both, agree
                    if EYE_REQ[row] and not both:
                        rec["state"], rec["note"] = NR, "눈 확인 없음"
                    elif EYE_REQ[row] and not agree:
                        rec["state"], rec["note"] = NR, "두 눈 셈이 다름"
                    else:
                        k = sum(bool(g[l]["pass"] and (p1[l] if EYE_REQ[row] else True)) for l in labs)
                        rec["n_pass"] = k
                        rec["state"] = "pass" if k >= 4 else "gate"
                        if not EYE_REQ[row] and both:
                            rec["eye_descriptive_pass"] = sum(bool(g[l]["pass"] and p1[l]) for l in labs)
            if rec["state"] == "pass":
                passing[row].append(sd)
            seed_rec[row][sd] = rec
    R["seed_states"] = {r: {str(k): v for k, v in seed_rec[r].items()} for r in NEW}
    R["passing_seeds"] = {r: passing[r] for r in passing}

    def u_of(px, s, Wo=None, We=None):
        ed = EDGE[OOR[s]]
        so = cut(px, s)
        if Wo is None:
            Ps, Qs, Rs, Re = so.sum() / rr[s].sum(), Penc[s], rr[s].mean(), rr[ed].mean()
        else:
            Ps = (Wo @ so) / (Wo @ rr[s])
            Qs = (Wo @ rp[s]) / (Wo @ rr[s])
            Rs, Re = (Wo @ rr[s]) / len(so), (We @ rr[ed]) / len(rr[ed])
        return -1.0 * np.log(Ps / Qs) / np.abs(np.log(Rs / Re))

    def labs_of(r, sd):
        return [f"C_s{sd}_e{k}" if r == "C" else f"{r}_s{sd}_e{k}" for k in KS]

    def mark(D, lo, hi, us_a, us_b, wa, wb):
        if D <= -0.10 and hi < 0 and max(us_a) < min(us_b):
            return f"{wa} 가 덜 옮긴다"
        if D >= 0.10 and lo > 0 and min(us_a) > max(us_b):
            return f"{wa} 가 더 옮긴다"
        if abs(D) < 0.05 and -0.10 <= lo and hi <= 0.10:
            return "다르지 않다"
        return "가르지 못함"

    EDGES = [("R1b", "R1"), ("E3", "C"), ("R1b", "E3"), ("R1", "C")]
    comp, intr, dpoint = {}, {}, {}
    for s in OOR:
        rng = np.random.default_rng(0)
        no, ne = n[s], len(rr[EDGE[OOR[s]]])
        Wo = rng.multinomial(no, np.full(no, 1 / no), size=DRAWS).astype(np.float64)
        We = rng.multinomial(ne, np.full(ne, 1 / ne), size=DRAWS).astype(np.float64)
        pt, bt = {}, {}
        for r in ("C",) + NEW:
            pt[r], bt[r] = {}, {}
            for sd in passing[r]:
                labs = labs_of(r, sd)
                pt[r][sd] = float(np.mean([u_of(data[r][l][s]["roll"], s) for l in labs]))
                bt[r][sd] = np.mean([u_of(data[r][l][s]["roll"], s, Wo, We) for l in labs], 0)
        rec = {"size": SZ[s], "P_EncDec": Penc[s], "d": float(abs(np.log(rr[s].mean() / rr[EDGE[OOR[s]]].mean()))), "rows": {}, "pairs": {}}
        for r in pt:
            if pt[r]:
                brow = np.mean(list(bt[r].values()), 0)
                lo, hi = pct(brow)
                rec["rows"][r] = {"u": float(np.mean(list(pt[r].values()))), "lo": lo, "hi": hi, "seed_values": {str(k): v for k, v in pt[r].items()}, "passing_seeds": passing[r]}
        for A, B in EDGES:
            key = f"{A} vs {B}"
            short = [x for x in (A, B) if len(passing[x]) < 2]
            if not (0.90 <= Penc[s] <= 1.10):
                rec["pairs"][key] = {"mark": "읽지 않음 (V-read-D)"}
                continue
            if short:
                rec["pairs"][key] = {"mark": f"가르지 못함 ({', '.join(short)} 의 통과 seed 가 2 개 미만)"}
                continue
            ua, ub = float(np.mean(list(pt[A].values()))), float(np.mean(list(pt[B].values())))
            D = ua - ub
            lo, hi = pct(np.mean(list(bt[A].values()), 0) - np.mean(list(bt[B].values()), 0))
            rec["pairs"][key] = {"u_A": ua, "u_B": ub, "D": D, "lo": lo, "hi": hi, "mark": mark(D, lo, hi, list(pt[A].values()), list(pt[B].values()), A, B)}
        S = sorted(set(passing["R1"]) & set(passing["R1b"]) & set(passing["E3"]))
        if len(S) >= 2:
            ds = {sd: (pt["R1b"][sd] - pt["R1"][sd]) - (pt["E3"][sd] - pt["C"][sd]) for sd in S}
            dint = float(np.mean(list(ds.values())))
            bd = np.mean([(bt["R1b"][sd] - bt["R1"][sd]) - (bt["E3"][sd] - bt["C"][sd]) for sd in S], 0)
            lo, hi = pct(bd)
            rec["interaction"] = {"S": S, "d_s": {str(k): v for k, v in ds.items()}, "Delta_int": dint, "lo": lo, "hi": hi}
        else:
            rec["interaction"] = {"S": S, "mark": "가르지 못함 (네 행 모두 넘은 seed 가 2 개 미만)"}
        comp[SZ[s]] = rec
    R["rows_64.2"] = comp

    # bias b (64.3)
    def b_of(dd):
        out = {}
        for s in IN:
            ro = np.asarray(dd[s]["roll"], np.float64)[: n[s]][:, C]
            pa = np.asarray(vread[f"px_pair/{s}"], np.float64)[: n[s]][:, C]
            out[s] = float(np.mean(np.log(np.nansum(ro, 0) / np.nansum(pa, 0))))
        return out

    bia = {}
    for r in ("C",) + NEW:
        per = {}
        sds = (0, 1, 2) if r == "C" else [sd for sd in (0, 1, 2) if all(l in data[r] for l in labs_of(r, sd))]
        for sd in sds:
            labs = labs_of(r, sd)
            ck = {l: b_of(data[r][l]) for l in labs}
            g2 = {l: gate_of(data[r][l])["G2"] for l in labs}
            sv = {s: float(np.mean([ck[l][s] for l in labs])) for s in IN}
            per[str(sd)] = {"b": sv, "exp_b": {s: float(np.exp(v)) for s, v in sv.items()}, "G2": g2}
        if per:
            use = [str(x) for x in passing[r] if str(x) in per]
            mean = {s: float(np.mean([per[k]["b"][s] for k in use])) for s in IN} if use else None
            bia[r] = {"seeds": per, "mean_over_passing_seeds": mean}
    R["b_64.3"] = bia

    d42 = comp["4.2"]["d"]
    SE = ("nine/ind", "nine/a160")

    def bmean(r, seeds=None):
        per = bia.get(r, {}).get("seeds", {})
        use = [str(x) for x in (seeds if seeds is not None else passing[r]) if str(x) in per]
        return {s: float(np.mean([per[k]["b"][s] for k in use])) for s in SE} if use else None

    c42 = comp["4.2"]
    tp = c42["pairs"]["R1b vs R1"]
    caveat_p, caveat_int, shifts = None, None, {}
    if "D" in tp and bmean("R1b") and bmean("R1"):
        sh = {s: -(bmean("R1b")[s] - bmean("R1")[s]) / d42 for s in SE}
        D = tp["D"]
        flag = any(np.sign(sh[s]) == np.sign(D) and (abs(sh[s]) >= 0.30 * abs(D) or D - sh[s] < 0.10) for s in SE)
        shifts["H-tf-p"] = {"Du_bias_1.00": sh["nine/ind"], "Du_bias_1.60": sh["nine/a160"], "D": D, "flag": bool(flag)}
        if flag:
            caveat_p = CAV.format(fs(sh["nine/ind"]), fs(sh["nine/a160"]))
    it = c42["interaction"]
    if "Delta_int" in it:
        S = it["S"]
        bb = {r: bmean(r, S) for r in ("R1b", "R1", "E3", "C")}
        if all(bb.values()):
            sh = {s: -((bb["R1b"][s] - bb["R1"][s]) - (bb["E3"][s] - bb["C"][s])) / d42 for s in SE}
            di = it["Delta_int"]
            flag = any(np.sign(sh[s]) == np.sign(di) and (abs(sh[s]) >= 0.30 * abs(di) or di - sh[s] < 0.05) for s in SE)
            shifts["H-tf-p-only"] = {"Du_bias_int_1.00": sh["nine/ind"], "Du_bias_int_1.60": sh["nine/a160"], "Delta_int": di, "flag": bool(flag)}
            if flag:
                caveat_int = CAV.format(fs(sh["nine/ind"]), fs(sh["nine/a160"]))
    R["bias_shift (64.3, 측정 아님)"] = shifts
    for g in (RUNS / "cpu" / "e7" / "g.json", RUNS / "e7" / "g.json"):
        if reg(g):
            R["G (g.json, copied)"] = json.load(open(g))
            break

    # verdicts (64.2) and sentences
    m_tp = tp["mark"]
    if len(passing["R1b"]) < 2:
        v_p = "가르지 못함"
    elif m_tp == "R1b 가 더 옮긴다":
        v_p = "참"
    elif m_tp in ("다르지 않다", "R1b 가 덜 옮긴다"):
        v_p = "거짓"
    else:
        v_p = "가르지 못함"
    m_ec = c42["pairs"]["E3 vs C"]["mark"]
    if "Delta_int" not in it:
        v_o = "가르지 못함"
    else:
        ok_all = all(v > 0 for v in it["d_s"].values())
        if v_p == "참" and m_ec != "E3 가 더 옮긴다" and it["Delta_int"] >= 0.05 and it["lo"] > 0 and ok_all:
            v_o = "참"
        elif v_p == "거짓" or m_ec == "E3 가 더 옮긴다" or (it["Delta_int"] <= 0 and it["hi"] < 0.05):
            v_o = "거짓"
        else:
            v_o = "가르지 못함"
    others = [(r, sd) for r in NEW for sd in (0, 1, 2) if sd not in passing[r]]
    why = {"gate": "gate", "발산": "발산", NR: "읽지 못함"}
    if not others:
        tag = "세 seed"
    else:
        used = sorted(set(passing["R1"]) & set(passing["R1b"]) & set(passing["E3"]))
        word = {3: "세 seed", 2: "두 seed", 1: "seed 하나", 0: "통과한 seed 없음"}[len(used)]
        tag = word + ", " + ", ".join(f"{r} seed {sd} {PT[sd]} {why.get(seed_rec[r][sd]['state'], seed_rec[r][sd]['state'])}" for r, sd in others)
    wording = {"R1b 가 더 옮긴다": "R1 보다 더 옮긴다", "R1b 가 덜 옮긴다": "R1 보다 덜 옮긴다", "다르지 않다": "R1 과 다르지 않다", "가르지 못함": "R1 과 가르지 못한다"}
    pw = wording.get(m_tp, f"R1 과의 견줌은 {m_tp}")
    sen_p = f"teacher forcing 으로 학습한 PT-C 에서 p 를 빼면 (R1b) 4.2 배 천을 {pw} (cloth mid4, {tag}" + (f"; {caveat_p}" if caveat_p else "") + ")"
    sen_o = (f"teacher forcing 에서만 p 가 큰 천의 끌려옴을 줄이는지 (H-tf-p-only) 는 {v_o} (cloth mid4, 4.2 배, {tag}"
             + (f"; {caveat_int}" if caveat_int else "") + ")")
    R["verdicts"] = {"H-tf-p": v_p, "H-tf-p-only": v_o}
    R["sentences"] = {"H-tf-p": sen_p, "H-tf-p-only": sen_o}
    R["marks_4.2"] = {k: v["mark"] for k, v in c42["pairs"].items()}

    new3 = [("E3", 2), ("R1b", 1), ("R1b", 2)]
    st3 = [seed_rec[r][sd]["state"] for r, sd in new3]
    p46 = False if any(s in ("gate", "발산") for s in st3) else (True if all(s == "pass" for s in st3) else NR)
    b1, b2 = bmean("R1b"), bmean("R1")
    p50 = (all(b1[s] < b2[s] for s in SE) if (b1 and b2) else NR)
    R["predictions"] = {"46 new runs (E3 s2, R1b s1, R1b s2) pass the gate": p46,
                        "47 H-tf-p 참": v_p == "참" if len(passing["R1b"]) >= 2 else NR,
                        "48 H-tf-p-only 참": v_o == "참" if "Delta_int" in it else NR,
                        "49 R1b vs E3 (4.2) 다르지 않다": (c42["pairs"]["R1b vs E3"]["mark"] == "다르지 않다") if "u_A" in c42["pairs"]["R1b vs E3"] else NR,
                        "50 b_R1b < b_R1 at 1.00 and 1.60": p50}
    R["inputs_sha256"] = ins
    R["record_problems"] = PROB
    OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False))
    print("wrote", OUT)
    if PROB:
        sys.exit(3)


if __name__ == "__main__":
    main()
