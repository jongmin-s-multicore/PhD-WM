# 논문 그림 v2: R-TF 행 추가 (Coder2, 2026-12-08)

Paper 의 부탁으로 mid4 그림 1 과 3 에 R-TF (R1: PT-C 꼴을 teacher forcing 으로 학습, seed 0) 행을 더한 판이다. V 를 통과한 v1 (SHA256SUMS_paper_mid4) 은 고치지 않았다. v2 는 v1 의 함수를 불러 같은 그림을 그린 뒤 R-TF 만 더한다.

| file | 하는 일 |
|---|---|
| `r1row.py` | R-TF 값 계산과 확인 |
| `fig_size_readout_v2.py` | 그림 1 + R-TF |
| `fig_u_k_v2.py` | 그림 3 + R-TF |
| `tests/test_figs_v2.py` | 시험 (값을 찍지 않음) |

- R-TF 의 꼴: 자주색 점선과 빈 마름모. seed 하나라 평균 선이 아니라는 것을 범례 "seed 0" 과 빈 표시로 나타낸다. 범위 밖 크기에는 bootstrap 95 % 구간이 있고, 범위 안에는 없다.
- 값 출처: `runs/ptc_mech/eval/R1_s0_e26..e30.npz` (Engineer 기록 106절). 파일의 sha256 이 Hardware 의 목록 `runs/lab/hardware/pm/lists/R1_s0_eval.sha256` 과 같아야 그린다.
- R-TF 는 report 에 없으므로, 통과한 mid4 report 코드 (`m4_report.oor_draws`, `in_range`, `step_g`) 를 고치지 않고 불러 C 행과 같은 규칙 (checkpoint 다섯의 평균) 으로 낸다. 같은 길로 낸 PT-C seed 0 이 저장된 m4f_values 와 1e-9 안에서 같아야 한다 (다르면 멈춤).
- 긴 rollout report 에는 R-TF 행이 없으므로 v2 그림 3 은 k = 1..9 만 그린다.

```
envs/dino_wm/bin/python results/paper_figures/mid4/fig_size_readout_v2.py --out results/paper_figures/mid4/out/fig_size_readout_v2
envs/dino_wm/bin/python results/paper_figures/mid4/fig_u_k_v2.py --out results/paper_figures/mid4/out/fig_u_k_v2
```

caption 에 넣을 것: 그림 3 의 k = 7 세로 점선은 PT-C 가 학습 때 자기 출력으로 이어 간 길이 (7 step) 다. R-TF 는 seed 하나다.

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/paper_figures/mid4/tests/test_figs_v2.py
```

1. sha256 과 통과한 묶음이 그대로인지.
2. R1 파일의 sha 확인 (목록의 hash 를 바꾸면 멈춤).
3. 그림 1: 다른 행이 v1 과 같은지, R-TF 의 범위 안 값이 따로 계산한 값과 같은지, 4.2, 2.00, 2.48 배의 u = g/d 가 Designer 의 `designer_calc/r1_calc.json` 과 같은지.
4. 그림 3: 다른 행이 v1 과 같은지, R-TF 의 u(k) 가 따로 계산한 값과 같은지.
