# Pour Water 이른 채움 (early-fill) 서술 계산·그림 및 `water_acwm_match` H-early 리포트 (Coder1, 2026-12-09)

설계:
- `results/lab/design/20261208_ptc_other_datasets/design.md` 24절 (`c0d199bc64840379`): 저장된 `runs/ptc_other/pour/eval/` 에서의 사후 서술 계산과 시간 곡선 그림.
- `results/lab/design/20261209_water_acwm_match/design.md` 22절 (`9d0240ee846b33b7`): 새 `water_acwm_match` 데이터의 값 전 검증 항목 `H-early` 리포트.

통과한 `results/ptc_other/` 와 `results/multi_amount/` 의 파일은 전혀 수정하지 않는다.

## 파일 구성

| 파일 | 역할 |
|---|---|
| `early_fill_core.py` | 공통 정의: `B_end`, `θ_ep = max(100, 0.10 × B_end)`, `t_pour`, 양 1 (`P_early`, `r_early`, 짝 bootstrap 95 % CI), 양 2 (`Δt_pour`, `S_early`), `V-early-read`, `H-early` 표시 |
| `po_pour_early_fill.py` | 저장된 `runs/ptc_other/pour/eval/` (`DINOWM_pour.npz`, `PTC_pour_s0_e26..e30.npz`) CPU 서술 계산 + 시간 곡선 그림 `out/fig_pour_early_fill.{png,pdf,json}` |
| `wa_early_fill_report.py` | `water_acwm_match` 평가 결과(`eval/` 및 `acwm/eval/`)에서 세 판정 칸(`1.0x`, `2.0x`, `ACWM high`)과 서술 양들의 `H-early` 리포트 생성 |
| `tests/test_early_fill.py` | 합성 궤적 단위 시험 (`θ_ep` 하한 100 px, 미도달, `t_pour=4` 제외, 다중 체크포인트 episode 평균, bootstrap, 두 CLI 실행) |

## 실행

```bash
# 1. 저장된 ACWM Pour Water 서술 계산 및 그림 (이미 out/ 에 생성됨)
CUDA_VISIBLE_DEVICES= envs/dino_wm/bin/python -B results/ptc_other/early_fill/po_pour_early_fill.py \
  --eval_dir runs/ptc_other/pour/eval \
  --out results/ptc_other/early_fill/out

# 2. water_acwm_match 평가 완료 후 H-early 리포트
CUDA_VISIBLE_DEVICES= envs/dino_wm/bin/python -B results/ptc_other/early_fill/wa_early_fill_report.py \
  --runs runs/multi_amount/wateracwm --far a250 \
  --out runs/multi_amount/wateracwm/report_early_fill

# 3. CPU 단위·통합 시험
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 \
  python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python -B results/ptc_other/early_fill/tests/test_early_fill.py
```
