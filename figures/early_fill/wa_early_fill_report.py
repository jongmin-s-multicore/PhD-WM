"""water_acwm_match section 22 pre-registered H-early report (design results/lab/design/20261209_water_acwm_match/design.md section 22, sha256 9d0240ee846b33b7;
Lab 2026-12-09; Coder1). CPU, numpy only. Passed files in results/multi_amount/ (ma_report_wm2.py, ma_report_acwm_w2.py) and results/ptc_other/early_fill/early_fill_core.py
are imported unchanged.

Evaluates:
  - Generated water_acwm_match amounts (<runs>/eval/<ROW>_e<ck>.npz, rows PTC_range, DINOWM_range, PTC_one, DINOWM_one):
      Verdict cells (22.2, separate): 1.0x (a100) and 2.0x (a200), comparing PT-C range vs DINO-WM range;
      Descriptive: far amount (--far, default a250), other amounts (a050, a069, a147, ...), and one vs one (PT-C one vs DINO-WM one).
      Gate condition: both rows must pass the section 5 gate (from ma_report_wm2.build) AND the amount's V-early-read (Enc-Dec P_early < 100 px,
      median |Delta t_pour| <= 1 step, and share of episodes with t_pour(Real) >= 5 is >= 80 %).
  - ACWM original Pour Water test column (<runs>/acwm/eval/<ROW>_e<ck>.npz, optional when present):
      Verdict cell (22.2 #3): high water group ("high"), comparing PT-C range vs DINO-WM range;
      Descriptive: "ind" and "low" groups, and one vs one.
      Gate condition: both rows pass the section 6 ACWM gate (from ma_report_acwm_w2.build) AND the group's V-early-read (with >= 80 % usable rule).
Usage:
  CUDA_VISIBLE_DEVICES= envs/dino_wm/bin/python -B results/ptc_other/early_fill/wa_early_fill_report.py \
    --runs runs/multi_amount/wateracwm --far a250 --out runs/multi_amount/wateracwm/report_early_fill
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("DINO_WORK") or HERE.parents[2])
for _p in (str(HERE), str(ROOT / "results" / "multi_amount")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import early_fill_core as EFC  # noqa: E402
import ma_report_wm2 as WM2  # noqa: E402
import ma_report_acwm_w2 as AW2  # noqa: E402


def fresh(p):
    p = Path(p)
    if p.exists():
        raise SystemExit(f"{p} exists: never overwritten")
    return p


def h_early_verdict(gate_x, gate_y, v_early_ok, comp_rec):
    """design 22.2 verdict table for one judged cell."""
    if not (gate_x and gate_y):
        bad = [nm for nm, ok in (("PT-C range", gate_x), ("DINO-WM range", gate_y)) if not ok]
        return {"verdict": f"읽지 않음 ({', '.join(bad)} 의 gate)", "mark": None}
    if not v_early_ok:
        return {"verdict": "읽지 않음 (V-early-read)", "mark": None}
    mk = comp_rec["mark_if_gated"]
    if mk.endswith("덜 미리 그린다"):
        v = "참"
    elif mk == "다르지 않다" or mk.endswith("더 미리 그린다"):
        v = "거짓"
    else:
        v = "가르지 못함"
    return {"verdict": v, "mark": mk, "Delta_r": comp_rec["Delta_r"], "Delta_early_px": comp_rec["Delta_early_px"]}


def eval_generated(runs, far):
    vdec_p = Path(runs) / "decoder" / "vdecode.json"
    vdec_ok = vdec_p.exists() and bool(json.load(open(vdec_p)).get("passed"))
    full, _ = WM2.load(runs)
    if not full:
        raise SystemExit(f"no evaluation file under {runs}/eval")
    wm_rep = WM2.build(full, far)
    com = WM2.common(full)
    amounts = wm_rep["amounts"]
    gates = {r: bool(wm_rep["gate"].get(r, {}).get("passes")) for r in WM2.ROWS}

    per_amount = {}
    for a in amounts:
        real = np.asarray(com[a][1], np.float64)
        encdec = np.asarray(com[a][2], np.float64)
        mrows = {}
        for r, lbl in (("DINOWM_range", "DINO-WM range"), ("PTC_range", "PT-C range"),
                       ("DINOWM_one", "DINO-WM one"), ("PTC_one", "PT-C one")):
            if r in full and not wm_rep["gate"][r]["missing"]:
                mrows[lbl] = [np.asarray(z[f"px/roll/{a}"], np.float64) for _, z in sorted(full[r].items())]
        per_amount[a] = EFC.analyze_group(
            real, encdec, mrows, require_usable_share=True,
            pairs=(("PT-C range", "DINO-WM range"), ("PT-C one", "DINO-WM one")),
        )

    verdicts = {}
    for cell_name, ak in (("water_acwm 1.0x", "a100"), ("water_acwm 2.0x", "a200")):
        if not vdec_ok:
            verdicts[cell_name] = {"verdict": "읽지 못함 (측정 decoder V-decode)", "mark": None}
        elif ak not in per_amount or "PT-C range vs DINO-WM range" not in per_amount[ak]["comparisons"]:
            verdicts[cell_name] = {"verdict": f"읽지 않음 ({ak} 또는 행 없음)", "mark": None}
        else:
            verdicts[cell_name] = h_early_verdict(
                gates.get("PTC_range", False), gates.get("DINOWM_range", False),
                per_amount[ak]["V_early_read"]["passed"],
                per_amount[ak]["comparisons"]["PT-C range vs DINO-WM range"],
            )
    return {"vdecode_passed": vdec_ok, "gates": gates, "amounts": per_amount, "verdicts": verdicts}


def eval_acwm_col(runs, seed=0):
    rows = AW2.load_rows(runs, seed)
    if not rows:
        return None
    aw_rep = AW2.build(rows)
    gates_ind = {r: bool(aw_rep["band"]["high"]["gate"].get(r, {}).get("passes")) for r in rows}
    z0 = next(iter(next(iter(rows.values())).values()))
    per_group = {}
    for g in ("ind", "low", "high"):
        real = np.asarray(z0[f"px/band/real/{g}"], np.float64)
        encdec = np.asarray(z0[f"px/band/encdec/{g}"], np.float64)
        mrows = {}
        for r, lbl in (("DINOWM_range", "DINO-WM range"), ("PTC_range", "PT-C range"),
                       ("DINOWM_one", "DINO-WM one"), ("PTC_one", "PT-C one")):
            if r in rows and not aw_rep["band"]["high"]["gate"][r]["missing"]:
                mrows[lbl] = [np.asarray(z[f"px/band/roll/{g}"], np.float64) for _, z in sorted(rows[r].items())]
        per_group[g] = EFC.analyze_group(
            real, encdec, mrows, require_usable_share=True,
            pairs=(("PT-C range", "DINO-WM range"), ("PT-C one", "DINO-WM one")),
        )
    if "PT-C range vs DINO-WM range" in per_group["high"]["comparisons"]:
        verd = h_early_verdict(
            gates_ind.get("PTC_range", False), gates_ind.get("DINOWM_range", False),
            per_group["high"]["V_early_read"]["passed"],
            per_group["high"]["comparisons"]["PT-C range vs DINO-WM range"],
        )
    else:
        verd = {"verdict": "읽지 않음 (행 없음)", "mark": None}
    return {"gates": gates_ind, "groups": per_group, "verdict_high": verd}


def fm(x, fmt="{:.3f}"):
    return "–" if x is None else fmt.format(x)


def render_md(res):
    L = [
        "# water_acwm_match 이른 채움 검증 H-early (설계 22절; 서술/생산자 계산)",
        "",
        "공식 판정은 Analyst 의 봉인 script 가 낸다.",
        "",
        "## H-early 판정 (세 칸 따로)",
        "",
    ]
    for k, v in res["verdicts"].items():
        L.append(f"- {k}: **{v['verdict']}**" + (f" ({v['mark']})" if v.get("mark") else ""))
    L += [
        "",
        "## 생성 양별 요약 (PT-C range vs DINO-WM range)",
        "",
        "| 양 | 사용/전체 | V-early-read | DINO-WM range `r_early` | PT-C range `r_early` | `Δ_r` [95 % CI] | DINO-WM `S_early` (`<= -3`) | PT-C `S_early` |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for a, gd in res["generated"]["amounts"].items():
        ve = gd["V_early_read"]["passed"]
        dm = gd["rows"].get("DINO-WM range", {})
        pt = gd["rows"].get("PT-C range", {})
        cp = gd["comparisons"].get("PT-C range vs DINO-WM range", {}).get("Delta_r", {})
        L.append(
            f"| {a} | {gd['episodes_usable_t_real_ge_5']}/{gd['episodes_total']} | {ve} | "
            f"{fm(dm.get('r_early_mean'))} | {fm(pt.get('r_early_mean'))} | "
            f"{fm(cp.get('value'))} [{fm(cp.get('lo'))}, {fm(cp.get('hi'))}] | "
            f"{fm(dm.get('timing', {}).get('S_early_ge3'))} | {fm(pt.get('timing', {}).get('S_early_ge3'))} |"
        )
    if res.get("acwm_column"):
        L += [
            "",
            "## ACWM 원본 test 칸 요약 (PT-C range vs DINO-WM range)",
            "",
            "| Group | 사용/전체 | V-early-read | DINO-WM range `r_early` | PT-C range `r_early` | `Δ_r` [95 % CI] |",
            "|---|---|---|---|---|---|",
        ]
        for g, gd in res["acwm_column"]["groups"].items():
            ve = gd["V_early_read"]["passed"]
            dm = gd["rows"].get("DINO-WM range", {})
            pt = gd["rows"].get("PT-C range", {})
            cp = gd["comparisons"].get("PT-C range vs DINO-WM range", {}).get("Delta_r", {})
            L.append(
                f"| {g} | {gd['episodes_usable_t_real_ge_5']}/{gd['episodes_total']} | {ve} | "
                f"{fm(dm.get('r_early_mean'))} | {fm(pt.get('r_early_mean'))} | "
                f"{fm(cp.get('value'))} [{fm(cp.get('lo'))}, {fm(cp.get('hi'))}] |"
            )
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs" / "multi_amount" / "wateracwm"))
    ap.add_argument("--far", default="a250", choices=("a225", "a250", "a300", "none"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    val_p = fresh(out / "wa_early_fill_values.json")
    md_p = fresh(out / "wa_early_fill_tables.md")

    sdir = Path(a.runs) / (f"seed{a.seed}" if a.seed else "")
    gen = eval_generated(sdir, a.far)
    acwm = eval_acwm_col(a.runs, a.seed)
    verdicts = dict(gen["verdicts"])
    verdicts["ACWM high"] = acwm["verdict_high"] if acwm else {"verdict": "읽지 않음 (ACWM 칸 평가 없음)", "mark": None}

    res = {
        "design": "results/lab/design/20261209_water_acwm_match/design.md section 22 (9d0240ee846b33b7)",
        "seed": a.seed,
        "far": a.far,
        "verdicts": verdicts,
        "generated": gen,
        "acwm_column": acwm,
        "code_sha256": {
            "wa_early_fill_report.py": EFC.sha256(__file__),
            "early_fill_core.py": EFC.sha256(EFC.__file__),
        },
    }
    out.mkdir(parents=True, exist_ok=True)
    val_p.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    md_p.write_text(render_md(res))
    print(f"wrote {val_p}, {md_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
