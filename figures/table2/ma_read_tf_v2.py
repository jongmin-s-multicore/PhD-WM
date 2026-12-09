"""VERSION 2 of the teacher-forcing reader (= ma_read_tf_v1.py 21c5333d, Engineer passed, frozen, extended with design section 42,
80d57ba0; written 2026-12-09 before any PT-C-TF value). Analyst (2026-12-09).

Everything of version 1 (rows, V-decode, gate, V-read, kept_columns, G-long, R-bar, default_rng(0) 10,000 draws, 38.3/39 caveats b and m,
copy R-bar, H-TF-sand multi/single, H-width-TF, predictions 13-17) is kept unchanged. Partial checkpoint sets (0 < len < expected) are
recorded in record_problems, whereas 0 files ("missing", e.g. reading single while multi is still running) remain status "missing" with
exit code 0 so single-only pre-deadline readings work cleanly.

Added for section 42 (80d57ba0):
  1. H-TF-hold-sand (multi) and H-TF-hold-sand (single) at a200 W1 (same D, interval, mark as H-TF-sand):
       "참"   = mark in ("TF 가 더 지킨다", "다르지 않다")
       "거짓" = mark == "TF 가 덜 지킨다"
       "가르지 못함" = mark startswith "가르지 못함"
       else mark verbatim ("읽지 않음 (PT-C-TF ... 의 gate)", "읽지 못함 (...)", etc.).
  2. Mandatory W2/W3 stability & bias attachment (42.1):
     - R["stability_42.1"][cell] records side-by-side training-amount b_a(W1, W2, W3) and exp(b_a), m(W1, W2, W3) (at a200 and training
       amounts, plus pair PT-C from --pair-move when provided), and 1.0x G-long (W2, W3 pass/fail and checkpoint |b| values) for PT-C-TF
       and its pair PT-C, plus the boolean w2_stability_loss.
     - When H-TF-hold-sand (<cell>) == "참" and PT-C-TF fails W2 G-long while pair PT-C passes W2 G-long, the exact clause
       "짧은 창 W1 은 유지했으나 긴 창 W2 에서 범위 안 gate (G-long) 를 넘지 못해 교체 시 긴 rollout 안정성 손실이 확인됨"
       is attached to the H-TF-hold-sand (<cell>) sentence (and noted in stability_42.1), alongside the side-by-side b_a(W1..W3),
       m(W1..W3), and 1.0x G-long (W2, W3) summary on both H-TF-hold-sand and H-TF-sand sentences.
     - Optional --contact-json copies section 41 plate-contact summary as narrative alongside.
  3. Prediction 18 (42.2): "18 PT-C-TF multi fails W2 G-long" = bool(not glong["PTCTF_multi"]["passed_W2"]) when PTCTF_multi is evaluated
     with passed V-decode, else "읽지 못함".

Usage: CUDA_VISIBLE_DEVICES= envs/dino_wm/bin/python -I ma_read_tf_v2.py DS OUT_JSON [--pair-move DIR] [--contact-json FILE] [--draws N].
"""
import argparse
import datetime as dt
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROWS = {"PTC_single": 5, "PTC_multi": 5, "DINOWM_single": 2, "DINOWM_multi": 2, "PTCTF_single": 5, "PTCTF_multi": 5}
CKPTS = {r: ([f"e{k}" for k in range(26, 31)] if r.startswith("PTC") else ["e14", "e15"]) for r in ROWS}
TRAIN = {"single": ["a100"], "multi": ["a075", "a100", "a150"]}
AMTS = ["a050", "a075", "a100", "a125", "a150", "a200", "a300"]
WIN = {"W1": (4, 12), "W2": (13, 28), "W3": (29, 53)}
NR = "읽지 못함"
PATCH = 256.0
W2_LOSS_NOTE = "짧은 창 W1 은 유지했으나 긴 창 W2 에서 범위 안 gate (G-long) 를 넘지 못해 교체 시 긴 rollout 안정성 손실이 확인됨"
PROB = []
NAME = {"PTC_single": "PT-C single", "PTC_multi": "PT-C multi", "DINOWM_single": "DINO-WM single", "DINOWM_multi": "DINO-WM multi",
        "PTCTF_single": "PT-C-TF single", "PTCTF_multi": "PT-C-TF multi"}
COMP = {"H-TF-sand (multi)": ("PTCTF_multi", "PTC_multi", "TF"), "H-TF-sand (single)": ("PTCTF_single", "PTC_single", "TF"),
        "H-width-TF": ("PTCTF_multi", "PTCTF_single", "multi"),
        "PT-C-TF vs DINO-WM (multi, 서술)": ("PTCTF_multi", "DINOWM_multi", "PT-C-TF"),
        "PT-C-TF vs DINO-WM (single, 서술)": ("PTCTF_single", "DINOWM_single", "PT-C-TF")}
TFPAIR = {"H-TF-sand (multi)", "H-TF-sand (single)"}
HOLD_MAP = {"H-TF-hold-sand (multi)": ("H-TF-sand (multi)", "multi"), "H-TF-hold-sand (single)": ("H-TF-sand (single)", "single")}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def amt(a):
    return int(a[1:]) / 100.0


def cols(w):
    a, b = WIN[w]
    return np.arange(a, b + 1)


def mark(D, lo, hi, x):
    if not all(np.isfinite([D, lo, hi])):
        return "가르지 못함"
    if D >= 0.10 and lo > 0:
        return f"{x} 가 더 지킨다"
    if abs(D) < 0.05 and -0.10 <= lo and hi <= 0.10:
        return "다르지 않다"
    if D <= -0.10 and hi < 0:
        return f"{x} 가 덜 지킨다"
    return "가르지 못함"


def verdict(m, x):
    if m == f"{x} 가 더 지킨다":
        return "참"
    if m in ("다르지 않다", f"{x} 가 덜 지킨다"):
        return "거짓"
    return "가르지 못함" if m.startswith("가르지 못함") else m


def verdict_hold(m, x):
    if m in (f"{x} 가 더 지킨다", "다르지 않다"):
        return "참"
    if m == f"{x} 가 덜 지킨다":
        return "거짓"
    return "가르지 못함" if m.startswith("가르지 못함") else m


def e_of(roll, enc, c):
    pr, pe = roll[:, c].mean(0), enc[:, c].mean(0)
    nv = int(np.sum(pr == 0))
    if nv:
        return float("inf"), nv
    return float(np.mean(np.abs(np.log(pr / pe)))), 0


def gate_ckpt(d, kind, zenc, tool_amt):
    out, ok, tool = {}, True, False
    for a in TRAIN[kind]:
        if a in tool_amt:
            out[a] = {"state": "읽지 않음 (도구)", "why": tool_amt[a]}
            tool = True
            continue
        c = np.array([k for k in cols("W1") if k not in zenc.get(a, set())])
        enc, roll = (np.asarray(d[f"px/{q}/{a}"], np.float64) for q in ("encdec", "roll"))
        e, nv = e_of(roll, enc, c)
        cw = cols("W1")
        z1, cp = np.asarray(d[f"z1/{a}"], np.float64), np.asarray(d[f"z1copy/{a}"], np.float64)
        with np.errstate(all="ignore"):
            e1v = np.nanmean(z1[:, cw], 1) / np.nanmean(cp[:, cw], 1)
        e1 = float(e1v.mean()) if np.isfinite(e1v).all() else float("nan")
        pz = bool(e <= 0.10 and np.isfinite(e1) and e1 <= 0.80)
        out[a] = {"G2_e": e, "G2_vanished_steps": nv, "G2_steps": int(len(c)), "G3_E1": e1, "passed": pz}
        ok = ok and pz
    out["passed_nontool"] = ok
    out["tool"] = tool
    return out


def wmean(W, X, c):
    if W is None:
        return X[:, c].mean(0)
    return (W @ X[:, c]) / X.shape[0]


def fmt_f(v, nd=3):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "NA"
    return f"{v:+.{nd}f}"


def fmt_u(v, nd=3):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "NA"
    return f"{v:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ds")
    ap.add_argument("out")
    ap.add_argument("--pair-move", default=None)
    ap.add_argument("--contact-json", default=None)
    ap.add_argument("--draws", type=int, default=10000)
    A = ap.parse_args()
    DS, OUT = Path(A.ds), Path(A.out)
    R = {"meta": {"script_sha256": sha(__file__),
                  "design": "multi_amount 80d57ba0 (38-42; 4.1-4.4, 12.2, 23, 27-37)",
                  "version": "tf 2", "draws": A.draws,
                  "reading_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                  "dataset": "sand_sim", "seed": 0}}
    files = {}
    ev = DS / "eval"
    data, metas, kinds = {}, {}, {}
    for r in ROWS:
        ps = []
        for c in CKPTS[r]:
            full, tok = ev / f"{r}_{c}.npz", ev / f"{r}_{c}_tok.npz"
            if full.exists():
                ps.append((c, full, "full"))
            elif tok.exists():
                ps.append((c, tok, "tok"))
        stp = ev / f"run_status_{r}.json"
        if stp.exists():
            files[str(stp.relative_to(DS))] = sha(stp)
        if 0 < len(ps) < len(CKPTS[r]):
            PROB.append(f"{r}: partial checkpoint files ({len(ps)}/{len(CKPTS[r])})")
        rec = {"files": [p.name for _, p, _ in ps], "status": "ok" if len(ps) == len(CKPTS[r]) else "missing"}
        ck = {}
        if rec["status"] == "ok":
            for c, p, k in ps:
                lab = f"{r}_{c}"
                kinds[lab] = k
                files[str(p.relative_to(DS))] = sha(p)
                z = np.load(p, allow_pickle=False)
                d = {q: np.asarray(z[q]) for q in z.files if q != "meta"}
                try:
                    m = json.loads(str(z["meta"])) if "meta" in z.files else None
                except Exception:
                    m = None
                if not isinstance(m, dict):
                    PROB.append(f"{p.name}: meta missing or not json")
                elif r.startswith("PTCTF"):
                    if m.get("row") != r:
                        PROB.append(f"{p.name}: meta row {m.get('row')}")
                    cpth = (m.get("checkpoint") or {}).get("path", "") if isinstance(m.get("checkpoint"), dict) else str(m.get("checkpoint", ""))
                    if "PTCTF_sand_" not in cpth:
                        PROB.append(f"{p.name}: checkpoint path without PTCTF_sand_")
                metas[lab] = m
                ck[lab] = d
        rec["checkpoints"] = sorted(ck)
        data[r] = (rec, ck)
    if A.contact_json and Path(A.contact_json).exists():
        cp_path = Path(A.contact_json)
        files[f"contact/{cp_path.name}"] = sha(cp_path)
        R["contact_41 (서술)"] = json.load(open(cp_path))
    R["inputs_sha256"] = files
    R["rows"] = {r: rec for r, (rec, _) in data.items()}

    # shapes and equality (version 5 / tf v1)
    present = None
    for r, (rec, ck) in data.items():
        for lab, d in ck.items():
            have = {a for a in AMTS if f"z1/{a}" in d}
            for a in ("a100", "a200"):
                if a not in have:
                    PROB.append(f"{lab}: {a} missing")
            present = have if present is None else present & have
            extra = sorted({k.split("/")[-1] for k in d if re.match(r".*/a\d{3}$", k)} - set(AMTS))
            if extra:
                PROB.append(f"{lab}: unknown amount keys {extra}")
    present = sorted(present or [], key=amt)
    ref = {}
    for r, (rec, ck) in data.items():
        for lab, d in ck.items():
            for a in present:
                need = ("px/real", "z1", "z1copy", "edge", "clip", "tokmse") + (("px/encdec", "px/roll", "px/one") if kinds[lab] == "full" else ())
                need = need + (("move/pred", "move/real") if r.startswith("PTCTF") else ())
                for q in need:
                    k = f"{q}/{a}"
                    if k not in d:
                        PROB.append(f"{lab}: {k} missing")
                    elif d[k].ndim != 2 or d[k].shape[1] != 55:
                        PROB.append(f"{lab}: {k} shape {d[k].shape}")
                if f"episodes/{a}" not in d:
                    PROB.append(f"{lab}: episodes/{a} missing")
                    continue
                if a not in ref:
                    ref[a] = {q: d[f"{q}/{a}"] for q in ("episodes", "px/real", "px/encdec", "edge", "clip") if f"{q}/{a}" in d}
                else:
                    if not np.array_equal(ref[a]["episodes"], d[f"episodes/{a}"]):
                        PROB.append(f"{lab}: episodes/{a} differ from the first file")
                    for q in ("px/real", "px/encdec"):
                        if q in ref[a] and f"{q}/{a}" in d and not np.allclose(ref[a][q], d[f"{q}/{a}"], rtol=1e-6, atol=0, equal_nan=True):
                            PROB.append(f"{lab}: {q}/{a} differs from the first file")
                        if q not in ref[a] and f"{q}/{a}" in d:
                            ref[a][q] = d[f"{q}/{a}"]
                    for q in ("edge", "clip"):
                        if q in ref[a] and f"{q}/{a}" in d and not np.array_equal(ref[a][q], d[f"{q}/{a}"]):
                            PROB.append(f"{lab}: {q}/{a} differs from the first file")
                if f"px/roll/{a}" in d and d[f"px/roll/{a}"].ndim == 2 and not np.all(np.isfinite(d[f"px/roll/{a}"][:, 4:55])):
                    PROB.append(f"{lab}: px/roll/{a} not finite in columns 4-54")
    zenc = {a: set(int(k) for k in np.where(np.asarray(ref[a]["px/encdec"], np.float64).mean(0) == 0)[0]) for a in present if "px/encdec" in ref[a]}
    tool_amt = {a: "P_EncDec 0" for a in zenc if len(set(cols("W1").tolist()) - zenc[a]) < 4}
    g1 = {}
    for a in ("a075", "a100", "a150"):
        if a in present and a not in tool_amt and "px/encdec" in ref[a]:
            c = [k for k in cols("W1") if k not in zenc.get(a, set())]
            g1[a] = float(np.asarray(ref[a]["px/encdec"], np.float64)[:, c].sum() / np.asarray(ref[a]["px/real"], np.float64)[:, c].sum())
            if not (0.90 <= g1[a] <= 1.10):
                tool_amt[a] = "G1"
    R["G1"], R["amounts_tool"] = g1, tool_amt
    ptool = {a for a, w in tool_amt.items() if w == "P_EncDec 0"}
    g1tool = {a for a, w in tool_amt.items() if w == "G1"}
    okl = [lab for r, (rec, ck) in data.items() if rec["status"] == "ok" for lab in ck]
    pix = bool(okl) and all(kinds[l] == "full" for l in okl)
    R["pixel_files"], R["amounts_present"] = pix, present

    # decoder (ma_read_v7)
    decs = set()
    for lab, m in metas.items():
        if isinstance(m, dict) and isinstance(m.get("decoder"), dict):
            dec = m["decoder"]
            vd = dec.get("vdecode") or {}
            decs.add((dec.get("sha256"), dec.get("trained_utc"), vd.get("passed"), vd.get("utc")))
            if dec.get("fallback"):
                PROB.append(f"{lab}: decoder.fallback true")
    if len({d[0] for d in decs}) > 1:
        PROB.append("decoder sha256 differs between files")
    v2p, v1p = DS / "decoder" / "vdecode_v2.json", DS / "decoder" / "vdecode.json"
    if v2p.exists():
        files["decoder/vdecode_v2.json"] = sha(v2p)
        v = json.load(open(v2p))
        vpass, used = v.get("passed"), "vdecode_v2.json (35)"
    elif v1p.exists():
        files["decoder/vdecode.json"] = sha(v1p)
        v = json.load(open(v1p))
        vpass, used = v.get("passed"), "vdecode.json (37)"
    else:
        vpass, used = (next(iter(decs))[2] if len(decs) == 1 else None), "meta"
    dec_state = "없음" if (not pix or not decs) else ("done" if vpass is True else "V-decode 를 넘지 못함")
    R["decoder"] = {"state": dec_state, "V-decode used": used, "passed": vpass}

    # gate
    gate, row_ok = {}, {}
    for r, (rec, ck) in data.items():
        kind = r.split("_")[1]
        if rec["status"] != "ok":
            row_ok[r] = "missing"
            continue
        if not pix:
            row_ok[r] = "tok"
            continue
        g = {lab: gate_ckpt(d, kind, zenc, tool_amt) for lab, d in ck.items()}
        n = sum(v["passed_nontool"] for v in g.values())
        gate[r] = {"checkpoints": g, "n_pass_nontool": n}
        row_ok[r] = "gate" if n < (4 if r.startswith("PTC") else 2) else ("도구" if any(v["tool"] for v in g.values()) else "ok")
    R["gate"], R["row_state"] = gate, row_ok

    def preds(V, p17, glong_map):
        def pt(v):
            return v if v not in ("참", "거짓") else (v == "참")
        st = [row_ok.get(r) for r in ("PTCTF_single", "PTCTF_multi")]
        p13 = NR if any(s in ("missing", "tok") for s in st) else ("읽지 않음 (도구)" if "도구" in st else all(s == "ok" for s in st))
        if dec_state != "done" or row_ok.get("PTCTF_multi") in ("missing", "tok", None) or "PTCTF_multi" not in glong_map:
            p18 = NR
        else:
            p18 = bool(not glong_map["PTCTF_multi"]["passed_W2"])
        return {
            "13 PT-C-TF two rows pass the gate": p13,
            "14 H-TF-sand (multi) 참": pt(V["H-TF-sand (multi)"]),
            "15 H-TF-sand (single) 참": pt(V["H-TF-sand (single)"]),
            "16 H-width-TF 참": pt(V["H-width-TF"]),
            "17 caveat on TF 가 더 지킨다 (verdict cells)": p17,
            "18 PT-C-TF multi fails W2 G-long": p18,
        }

    all_verdict_keys = (
        "H-TF-sand (multi)", "H-TF-sand (single)", "H-width-TF",
        "H-TF-hold-sand (multi)", "H-TF-hold-sand (single)",
    )
    if not pix:
        V = {h: f"{NR} (측정 decoder 없음)" for h in all_verdict_keys}
        R["verdicts"], R["sentences"], R["predictions"], R["record_problems"] = V, dict(V), preds(V, NR, {}), PROB
        OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False))
        print("wrote", OUT)
        sys.exit(3 if PROB else 0)

    vread, keep, keep_raw = {}, {}, {}
    for a in present:
        real, enc = np.asarray(ref[a]["px/real"], np.float64), np.asarray(ref[a]["px/encdec"], np.float64)
        vread[a] = {w: float(enc[:, cols(w)].sum() / real[:, cols(w)].sum()) for w in WIN}
        vread[a]["passed"] = vread[a]["W1"] >= 0.70
    e100 = np.asarray(ref["a100"]["px/encdec"], np.float64).mean(0)
    for a in present:
        if a == "a100":
            continue
        diff = np.abs(np.asarray(ref[a]["px/encdec"], np.float64).mean(0) - e100)
        zz = zenc.get(a, set()) | zenc.get("a100", set())
        keep[a] = {w: [int(c) for c in cols(w) if diff[c] >= PATCH and int(c) not in zz] for w in WIN}
        keep_raw[a] = {w: [int(c) for c in cols(w) if diff[c] >= PATCH] for w in WIN}
    R["V_read"], R["kept_columns"] = vread, keep
    glong = {}
    for r, (rec, ck) in data.items():
        if row_ok.get(r) not in ("ok", "gate", "도구"):
            continue
        per = {}
        for lab, d in ck.items():
            roll, enc = np.asarray(d["px/roll/a100"], np.float64), np.asarray(d["px/encdec/a100"], np.float64)
            per[lab] = {w: float(abs(np.log(roll[:, cols(w)].sum() / enc[:, cols(w)].sum()))) for w in WIN}
        need = 4 if r.startswith("PTC") else 2
        glong[r] = {"checkpoints": per, **{f"passed_{w}": sum(v[w] <= 0.20 for v in per.values()) >= need for w in ("W2", "W3")}}
    R["G_long"] = glong
    X = {r: {lab: {q: {a: np.asarray(d[f"px/{q}/{a}"], np.float64) for a in present} for q in ("roll", "one", "encdec")} for lab, d in ck.items()}
         for r, (rec, ck) in data.items() if rec["status"] == "ok"}

    def rbar_x(Xr, a, w, q, Wa, W1):
        kc = np.array(keep[a][w])
        vals = []
        for d in Xr.values():
            Pa, P1 = wmean(Wa, d[q][a], kc), wmean(W1, d[q]["a100"], kc)
            Ea, E1 = wmean(Wa, d["encdec"][a], kc), wmean(W1, d["encdec"]["a100"], kc)
            vals.append(((Pa - P1) / (Ea - E1)).mean(-1))
        return np.mean(vals, 0)

    def rbar(r, a, w, q, Wa, W1):
        return rbar_x(X[r], a, w, q, Wa, W1)

    def cellok(a, w):
        if not vread[a]["passed"]:
            return "읽지 않음 (V-read)"
        if len(keep_raw[a][w]) < 4:
            return "읽지 않음 (실제의 차가 작음)"
        if a in ptool:
            return "읽지 않음 (도구, P_EncDec 0)"
        if len(keep[a][w]) < 4:
            return f"읽지 않음 (도구, P_EncDec 0, {w})"
        return None

    # retention per row (narrative), b, exp(b), m, copy
    ret, bb, exp_bb, mm = {}, {}, {}, {}
    for r in X:
        kind = r.split("_")[1]
        ret[r], bb[r], exp_bb[r] = {}, {}, {}
        for a in present:
            cz = {w: np.array([k for k in cols(w) if k not in zenc.get(a, set())]) for w in WIN}
            vals, evals = {}, {}
            for w in WIN:
                if len(cz[w]) == 0:
                    vals[w], evals[w] = None, None
                    continue
                with np.errstate(all="ignore"):
                    vs = [float(np.mean(np.log(d["roll"][a][:, cz[w]].mean(0) / d["encdec"][a][:, cz[w]].mean(0)))) for d in X[r].values()]
                mv = float(np.mean(vs))
                vals[w] = mv
                evals[w] = float(np.exp(mv)) if np.isfinite(mv) else None
            bb[r][a] = vals
            exp_bb[r][a] = evals
            if a != "a100":
                ret[r][a] = {w: (cellok(a, w) or ("읽지 않음 (도구, G1)" if (a in g1tool and a in TRAIN[kind]) else
                                                 {"roll": float(rbar(r, a, w, "roll", None, None)), "one": float(rbar(r, a, w, "one", None, None))}))
                             for w in WIN}
    R["retention"], R["b (38.3)"], R["exp_b (42.1)"] = ret, bb, exp_bb
    for r, (rec, ck) in data.items():
        if not r.startswith("PTCTF") or rec["status"] != "ok":
            continue
        mm[r] = {}
        for a in present:
            mm[r][a] = {}
            for w in WIN:
                v = []
                for d in ck.values():
                    if f"move/pred/{a}" in d and f"move/real/{a}" in d:
                        pr, re_ = np.asarray(d[f"move/pred/{a}"], np.float64)[:, cols(w)], np.asarray(d[f"move/real/{a}"], np.float64)[:, cols(w)]
                        v.append(float(np.nansum(pr) / np.nansum(re_)))
                mm[r][a][w] = float(np.mean(v)) if v else None
    pairm = None
    if A.pair_move:
        pairm = {}
        PD = Path(A.pair_move)
        for r in ("PTC_multi", "PTC_single"):
            ck2 = {}
            for c in CKPTS[r]:
                p = PD / f"{r}_{c}.npz"
                if p.exists():
                    files[f"pair_move/{p.name}"] = sha(p)
                    z = np.load(p, allow_pickle=False)
                    ck2[c] = {q: np.asarray(z[q]) for q in z.files if q != "meta"}
            if len(ck2) != 5:
                pairm[r] = NR
                continue
            mr = {}
            for a in present:
                mr[a] = {}
                for w in WIN:
                    v = []
                    for d in ck2.values():
                        if f"move/pred/{a}" not in d or f"move/real/{a}" not in d:
                            PROB.append(f"pair-move {r}: move keys missing at {a}")
                            continue
                        v.append(float(np.nansum(np.asarray(d[f"move/pred/{a}"], np.float64)[:, cols(w)]) /
                                       np.nansum(np.asarray(d[f"move/real/{a}"], np.float64)[:, cols(w)])))
                    mr[a][w] = float(np.mean(v)) if v else None
            rel = None
            if all(f"px/roll/{a}" in d for d in ck2.values() for a in ("a100", "a200")) and r in X:
                X2 = {c: {q: {a: np.asarray(d[f"px/{q}/{a}"], np.float64) for a in ("a100", "a200")} for q in ("roll", "encdec")} for c, d in ck2.items()}
                r2 = float(rbar_x(X2, "a200", "W1", "roll", None, None))
                r1 = float(rbar(r, "a200", "W1", "roll", None, None))
                rel = abs(r2 - r1) / abs(r1)
            mr["R-bar a200 W1 relative difference to the verdict files"] = rel
            mr["within 1e-3"] = (rel is not None and rel <= 1e-3)
            pairm[r] = mr
    R["m (38.3)"] = {"PT-C-TF": mm, "pair PT-C (39, 서술)": pairm}
    cp = {}
    for a in present:
        if a == "a100":
            continue
        enc = np.asarray(ref[a]["px/encdec"], np.float64)
        e1 = np.asarray(ref["a100"]["px/encdec"], np.float64)
        kc = np.array(keep[a]["W1"])
        pc_a, pc_1 = enc[:, 3].mean(), e1[:, 3].mean()
        r_copy = float(np.mean((pc_a - pc_1) / (enc[:, kc].mean(0) - e1[:, kc].mean(0)))) if len(kc) else None
        cz = np.array([k for k in cols("W1") if k not in zenc.get(a, set())])
        e_copy = float(np.mean(np.abs(np.log(pc_a / enc[:, cz].mean(0))))) if len(cz) else None
        cp[a] = {"R-bar W1": r_copy, "e W1": e_copy}
    R["copy (38.3, 서술)"] = cp

    # comparisons
    comp, pending = {}, []
    for name, (rx, ry, x) in COMP.items():
        comp[name] = {}
        for a in [b for b in present if b != "a100"]:
            comp[name][a] = {}
            for w in WIN:
                st = [row_ok.get(rx), row_ok.get(ry)]
                if any(s == "missing" for s in st):
                    comp[name][a][w] = {"mark": f"{NR} (" + ", ".join(f"{NAME[rr]} 없음" for rr in (rx, ry) if row_ok.get(rr) == "missing") + ")"}
                    continue
                bad = [NAME[rr] for rr in (rx, ry) if row_ok[rr] == "gate"]
                if bad:
                    comp[name][a][w] = {"mark": "읽지 않음 (" + ", ".join(f"{b} 의 gate" for b in bad) + ")"}
                    continue
                if w != "W1":
                    gl = [NAME[rr] for rr in (rx, ry) if not glong[rr][f"passed_{w}"]]
                    if gl:
                        comp[name][a][w] = {"mark": f"읽지 않음 (범위 안 gate, {w})", "rows": gl}
                        continue
                co = cellok(a, w)
                if co:
                    comp[name][a][w] = {"mark": co}
                    continue
                toolr = [NAME[rr] for rr in (rx, ry) if row_ok[rr] == "도구"]
                if toolr:
                    comp[name][a][w] = {"mark": "가르지 못함 (" + ", ".join(f"{b} 의 gate 읽지 않음 (도구)" for b in toolr) + ")"}
                    continue
                comp[name][a][w] = None
                pending.append((name, a, w))
    for a in [b for b in present if b != "a100"]:
        jobs = [p for p in pending if p[1] == a]
        if not jobs:
            continue
        rng = np.random.default_rng(0)
        na, n1 = ref[a]["px/real"].shape[0], ref["a100"]["px/real"].shape[0]
        Wa = rng.multinomial(na, np.full(na, 1.0 / na), size=A.draws).astype(np.float64)
        W1 = rng.multinomial(n1, np.full(n1, 1.0 / n1), size=A.draws).astype(np.float64)
        for name, _, w in jobs:
            rx, ry, x = COMP[name]
            D = float(rbar(rx, a, w, "roll", None, None) - rbar(ry, a, w, "roll", None, None))
            b = rbar(rx, a, w, "roll", Wa, W1) - rbar(ry, a, w, "roll", Wa, W1)
            lo, hi = float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
            cell = {"D": D, "lo": lo, "hi": hi, "mark": mark(D, lo, hi, x)}
            if name in TFPAIR and cell["mark"] == "TF 가 더 지킨다":
                cv = []
                tr = TRAIN[rx.split("_")[1]]
                btf = [bb[rx][t][w] for t in tr]
                bpr = [bb[ry][t][w] for t in tr]
                if all(v is not None for v in btf + bpr) and all(v > 0 for v in btf) and all(v1 > v2 for v1, v2 in zip(btf, bpr)):
                    cv.append("범위 안에서 크게 그리는 치우침과 가르지 않음")
                mw = [mm.get(rx, {}).get(t, {}).get("W1") for t in ["a200"] + tr]
                if any(v is not None and v < 0.5 for v in mw):
                    cv.append("덜 움직여 양이 남는 것과 가르지 않음")
                cell["caveats (38.3)"] = cv
            comp[name][a][w] = cell
    R["comparisons"] = comp

    # 42.1 side-by-side stability & bias attachment per cell (multi, single)
    stab = {}
    stab_attach = {}
    for cell_kind in ("multi", "single"):
        rx, ry = f"PTCTF_{cell_kind}", f"PTC_{cell_kind}"
        tr = TRAIN[cell_kind]
        if rx not in bb or ry not in bb:
            stab[cell_kind] = {"status": NR}
            stab_attach[cell_kind] = None
            continue
        b_tf = {t: {w: {"b": bb[rx][t][w], "exp_b": exp_bb[rx][t][w]} for w in WIN} for t in tr if t in bb[rx]}
        b_pr = {t: {w: {"b": bb[ry][t][w], "exp_b": exp_bb[ry][t][w]} for w in WIN} for t in tr if t in bb[ry]}
        m_tf = {t: mm.get(rx, {}).get(t) for t in tr + ["a200"] if t in mm.get(rx, {})}
        m_pr = ({t: pairm[ry].get(t) for t in tr + ["a200"] if t in pairm[ry]}
                if isinstance(pairm, dict) and isinstance(pairm.get(ry), dict) else None)
        gl_tf = {w: glong[rx][f"passed_{w}"] for w in ("W2", "W3")} if rx in glong else None
        gl_pr = {w: glong[ry][f"passed_{w}"] for w in ("W2", "W3")} if ry in glong else None
        b_parts = [
            f"{t}: TF ({fmt_f(bb[rx][t]['W1'])}, {fmt_f(bb[rx][t]['W2'])}, {fmt_f(bb[rx][t]['W3'])}; "
            f"{fmt_u(exp_bb[rx][t]['W1'])}, {fmt_u(exp_bb[rx][t]['W2'])}, {fmt_u(exp_bb[rx][t]['W3'])} 배) vs "
            f"PT-C ({fmt_f(bb[ry][t]['W1'])}, {fmt_f(bb[ry][t]['W2'])}, {fmt_f(bb[ry][t]['W3'])}; "
            f"{fmt_u(exp_bb[ry][t]['W1'])}, {fmt_u(exp_bb[ry][t]['W2'])}, {fmt_u(exp_bb[ry][t]['W3'])} 배)"
            for t in tr if t in bb[rx] and t in bb[ry]
        ]
        m_tf_200 = mm.get(rx, {}).get("a200", {})
        m_str = f"TF m_2.0(W1..W3)=({fmt_u(m_tf_200.get('W1'))}, {fmt_u(m_tf_200.get('W2'))}, {fmt_u(m_tf_200.get('W3'))})"
        if m_pr and "a200" in m_pr and isinstance(m_pr["a200"], dict):
            mp = m_pr["a200"]
            m_str += f", PT-C m_2.0(W1..W3)=({fmt_u(mp.get('W1'))}, {fmt_u(mp.get('W2'))}, {fmt_u(mp.get('W3'))})"
        gl_str = (
            f"1.0 배 G-long (W2, W3): TF ({'통과' if gl_tf['W2'] else '실패'}, {'통과' if gl_tf['W3'] else '실패'}) vs "
            f"PT-C ({'통과' if gl_pr['W2'] else '실패'}, {'통과' if gl_pr['W3'] else '실패'})"
            if (gl_tf and gl_pr) else "1.0 배 G-long: NA"
        )
        side_text = f"[42.1 병기 — 학습 양 b(W1..W3): {'; '.join(b_parts)} | {m_str} | {gl_str}]"
        stab[cell_kind] = {
            "status": "ok",
            "b_train_PTCTF": b_tf,
            "b_train_PTC": b_pr,
            "m_PTCTF": m_tf,
            "m_PTC_pair": m_pr,
            "G_long_1.0_PTCTF": gl_tf,
            "G_long_1.0_PTC": gl_pr,
            "side_by_side_text": side_text,
        }
        stab_attach[cell_kind] = side_text

    V, S = {}, {}
    lead = {"H-TF-sand (multi)": "teacher forcing 으로 학습한 PT-C (양 셋) 는 rollout loss 로 학습한 PT-C (양 셋) 와 견주어",
            "H-TF-sand (single)": "teacher forcing 으로 학습한 PT-C (한 양) 는 rollout loss 로 학습한 PT-C (한 양) 와 견주어",
            "H-width-TF": "teacher forcing 으로 학습한 PT-C 는 양 셋으로 학습한 것이 한 양으로 학습한 것과 견주어"}
    p17cells = []
    for h in lead:
        x = COMP[h][2]
        cell = comp[h]["a200"]["W1"] if "a200" in comp[h] else {"mark": NR}
        m1 = cell["mark"]
        V[h] = verdict(m1, x)
        if dec_state != "done":
            R.setdefault("marks_without_decoder", {})[h] = {"verdict": V[h], "mark": m1}
            V[h] = f"{NR} (측정 decoder 의 V-decode 를 넘지 못함)"
            m1 = V[h]
        cv = cell.get("caveats (38.3)", [])
        if h in TFPAIR and cell.get("mark") == "TF 가 더 지킨다" and dec_state == "done":
            p17cells.append(len(cv) > 0)
        tail = ", ".join([f"25 step 까지는 {comp[h]['a200']['W2']['mark']}", f"50 step 까지는 {comp[h]['a200']['W3']['mark']}"]) if "a200" in comp[h] else ""
        base_s = f"sand_sim 의 2 배 모래에서 {lead[h]} {m1} (seed 하나, 예비" + "".join(f"; {c}" for c in cv) + "). " + tail
        if h in TFPAIR and dec_state == "done":
            ckind = "multi" if "multi" in h else "single"
            if stab_attach.get(ckind):
                base_s += " " + stab_attach[ckind]
        S[h] = base_s

    # H-TF-hold-sand (42.1)
    hold_lead = {
        "H-TF-hold-sand (multi)": "PT-C 대 R-TF 교체 유지 관점에서 teacher forcing 으로 학습한 PT-C (양 셋) 는 rollout loss 로 학습한 PT-C (양 셋) 와 견주어",
        "H-TF-hold-sand (single)": "PT-C 대 R-TF 교체 유지 관점에서 teacher forcing 으로 학습한 PT-C (한 양) 는 rollout loss 로 학습한 PT-C (한 양) 와 견주어",
    }
    for hh, (h_base, ckind) in HOLD_MAP.items():
        rx, ry, x = COMP[h_base]
        cell = comp[h_base]["a200"]["W1"] if "a200" in comp[h_base] else {"mark": NR}
        m1 = cell["mark"]
        vh = verdict_hold(m1, x)
        if dec_state != "done":
            R.setdefault("marks_without_decoder", {})[hh] = {"verdict": vh, "mark": m1}
            vh = f"{NR} (측정 decoder 의 V-decode 를 넘지 못함)"
            m1 = vh
        V[hh] = vh
        cv = list(cell.get("caveats (38.3)", []))
        w2_loss = bool(
            dec_state == "done"
            and vh == "참"
            and rx in glong
            and ry in glong
            and (not glong[rx]["passed_W2"])
            and glong[ry]["passed_W2"]
        )
        if ckind in stab and stab[ckind].get("status") == "ok":
            stab[ckind]["H-TF-hold-sand"] = vh
            stab[ckind]["w2_stability_loss"] = w2_loss
            stab[ckind]["w2_stability_note"] = W2_LOSS_NOTE if w2_loss else None
        notes = list(cv)
        if w2_loss:
            notes.append(W2_LOSS_NOTE)
        tail = ", ".join([f"25 step 까지는 {comp[h_base]['a200']['W2']['mark']}", f"50 step 까지는 {comp[h_base]['a200']['W3']['mark']}"]) if "a200" in comp[h_base] else ""
        hs = f"sand_sim 의 2 배 모래에서 {hold_lead[hh]} {m1} -> H-TF-hold-sand {vh} (seed 하나, 예비" + "".join(f"; {c}" for c in notes) + "). " + tail
        if dec_state == "done" and stab_attach.get(ckind):
            hs += " " + stab_attach[ckind]
        S[hh] = hs

    R["stability_42.1"] = stab
    p17 = (all(p17cells) if p17cells else "해당 없음 (판정 칸에 TF 가 더 지킨다 가 없음)")
    R["verdicts"], R["sentences"] = V, S
    R["predictions"] = preds(V, p17, glong)
    R["record_problems"] = PROB
    OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False))
    print("wrote", OUT)
    if PROB:
        print("RECORD PROBLEM: " + "; ".join(PROB[:8]), file=sys.stderr)
        sys.exit(3)


if __name__ == "__main__":
    main()
