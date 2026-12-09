# 논문 그림: cloth mid4 (Coder2, 2026-12-08)

Paper 가 Lab 을 거쳐 부탁한 그림 둘이다. 그림 1 은 2장 주장 3 의 본 그림이고, 그림 3 은 u(k) 곡선이다. PushT 그림 (2) 은 Coder1 이 쓴다.

| file | 하는 일 |
|---|---|
| `fig_size_readout.py` | 그림 1: 천 크기마다 rollout 이 읽은 천 크기 |
| `fig_u_k.py` | 그림 3: 4.2 배와 2.48 배의 u(k) |
| `figcommon.py` | 공통 꼴 (Computer Modern, 색, 저장) |
| `tests/test_figs.py` | 시험 (값을 찍지 않음) |

- 그림마다 `<out>.png`, `<out>.pdf`, `<out>.json` 을 낸다. json 에는 그린 값과 입력 file 의 sha256 이 있다. 출력은 덮어쓰지 않는다.
- 꼴: 논문의 차분한 색 (Real 검정, DINO-WM 회색, M 주황, PT-C 청록), Computer Modern, 안쪽 눈금, 작은 label, 제목 없음. label 은 영어이고 행 이름은 문서와 같다: "PT-C", "DINO-WM", "M (DINO-WM + PT-C recipe)", "Real".

## 그림 1

- 값은 V 를 넘은 follow-up report `runs/cloth_mid4/report_f/m4f_values.json` 에서만 읽는다. 새로 계산하지 않는다.
- 세로축은 P_roll ÷ P_EncDec 이다 (mid4 판정의 양, `m4_report.py`). P_roll 은 rollout 의 천 pixel 합 ÷ Real 의 합, P_EncDec 는 실제 frame 을 encoder–decoder 로 그린 천 pixel 합 ÷ Real 의 합이다 (step 4–12). P_EncDec 로 나누면 decoder 자체의 치우침이 빠진다. Real = 1 이다.
- 범위 밖 여섯 크기 (0.10, 0.26, 0.40, 2.00, 2.48, 4.2): 저장된 g_roll 에서 y = exp(+g) (작은 쪽) 나 exp(−g) (큰 쪽) 로 되돌린다. 저장된 bootstrap 구간도 같이 되돌린다.
- 범위 안 다섯 set (0.60–1.60, 회색 띠): gate 의 checkpoint 별 P_roll, P_EncDec 에서 seed 마다 exp(ln 비의 평균) 을 낸다. 구간은 없다 (gate 는 점 값만 저장한다).
- seed: PT-C 와 M 은 0–2 가운데 report 가 읽은 seed, DINO-WM 은 report 의 base_seeds 다. 행의 선은 seed 값 (g) 의 평균이다 (report 의 규칙). DINO-WM 의 평균이 저장된 "DINO-WM mid4" 값과 다르면 script 가 멈춘다.
- `--extra <json>` 로 행을 더할 수 있다 (예: R1 이 들어오면 범위 안 R-TF). json 의 꼴은 script 맨 위에 있다. 그 source file 의 sha256 이 맞아야 그린다.

```
envs/dino_wm/bin/python results/paper_figures/mid4/fig_size_readout.py --out results/paper_figures/mid4/out/fig_size_readout
```

## 그림 3

- 가로축 k = 1..9 (model step 4..12), 세로축 u(k) = g(k) ÷ d. d 는 그 크기의 저장된 d (판정의 u 와 같은 d) 다. k = 7 (PT-C 학습의 self-fed 길이) 에 세로 점선을 긋는다. Real 은 u = 0 이다.
- m4f_values.json 에는 step 별 값이 없다. 그래서 V 를 넘은 평가 file (`runs/cloth_mid4/eval/*.npz`) 에서 통과한 code (`m4_report_f.load`, `m4_report.step_g`) 를 고치지 않고 불러 g(k) 를 낸다.
- 확인: C seed 0 (e26–e30) 과 DINO-WM 의 모든 label 의 g(k) 가 처음 report (`runs/cloth_mid4/report/m4_values.json`) 의 저장된 g_by_step 과 1e-9 안에서 같아야 한다. 다르면 script 가 멈춘다. 이 결과는 json 의 `g_by_step_check` 에 남는다.
- 긴 rollout: `--source long --kmax 50` 은 `runs/long_rollout/report_v2/values.json` (lr_eval_v2.py) 의 u_k 를 k = 1..50 으로 그린다. 그 report 가 V 를 넘은 뒤에만 쓴다. 그 u_k 는 step 마다의 d(k) 로 나눈 값이다 (긴 rollout 설계 4, 15절).

```
envs/dino_wm/bin/python results/paper_figures/mid4/fig_u_k.py --out results/paper_figures/mid4/out/fig_u_k
envs/dino_wm/bin/python results/paper_figures/mid4/fig_u_k.py --source long --kmax 50 --out results/paper_figures/mid4/out/fig_u_k_long
```

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/paper_figures/mid4/tests/test_figs.py
```

1. sha256 과 통과한 mid4 report 묶음이 그대로인지.
2. 그림 1: json 의 모든 seed 값과 구간, 평균이 m4f_values.json 에서 따로 계산한 값과 같은지. `--extra` 의 sha 확인. 같은 `--out` 으로 다시 돌리면 멈추는지.
3. 그림 3: g_by_step 확인이 두 크기에서 통과하는지. C seed 0 의 u(k) × d 가 저장된 g_by_step 의 평균과 같은지. 입력 sha 목록에 모든 평가 file 이 있는지.
4. 그림 3 의 긴 rollout 길: 가짜 values.json 으로 kmax 50, 행 평균이 seed 평균인지.
