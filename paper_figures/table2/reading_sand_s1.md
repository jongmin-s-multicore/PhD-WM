# Reading: sand_sim multi-amount training, two seeds (sealed ma_read_v6)

- 적은 때: 2026-12-09T11:41:10Z (Analyst). 봉인 읽기 `ma_read_v6.py` (57583419, Engineer 통과) 를 2026-12-09T11:38:06Z 에 CPU 로 돌렸다 (rc 0). 출력 `ma_read_v6_sand_s1_20261209T113806Z.json` (sha256 d7571130). 명령은 `--seed0 runs/multi_amount/sand --seed1 runs/multi_amount/sand/seed1 --env sand`.
- 입력: seed 0 은 `reading_sand.md` (86ce512c) 와 같은 `runs/multi_amount/sand/`. seed 1 은 `runs/multi_amount/sand/seed1/` (eval 18 file, report 2 file) 와 `runs/multi_amount/sand/report_seeds/`. Hardware 의 목록 sha 56de474d (22 file) 를 2026-12-09T11:37:55Z 에 `sha256sum -c` 로 확인했다 (Hardware 의 말).
- 주의: 읽을 때 seed 1 입력에 대한 Engineer 의 평가 끝 확인은 아직 오지 않았다 (Lab 의 말). 끝 확인이 오면 이 노트에 한 줄을 더하고, 입력이 바뀌면 `ma_read_v6.py` 를 다시 돌린다.
- record_problems 없음. 네 행 모두 두 seed 에서 ok. Decoder 는 vdecode_v2 (seed 0 읽기와 같음). episode 는 양마다 n = 50, 구간은 episode bootstrap 10,000 번 (seed 평균).

## Rows and gate

| Row | 학습 양 | checkpoint | gate 통과 (seed 0 / seed 1) | G-long W1 / W2 / W3 (최대, seed 0 / seed 1) |
|---|---|---|---|---|
| PT-C single | 1.0 | e26–e30 | 5/5 / 5/5 | 통과 (W3 0.175 / 0.127) |
| PT-C multi | 0.75, 1.0, 1.5 | e26–e30 | 5/5 / 5/5 | 통과 (W3 0.036 / 0.111) |
| DINO-WM single | 1.0 | e14, e15 | 2/2 / 2/2 | 통과 (W3 0.046 / 0.043) |
| DINO-WM multi | 0.75, 1.0, 1.5 | e14, e15 | 2/2 / 2/2 | seed 0 은 W3 못 넘음 (0.225 > 0.20), seed 1 은 통과 (W3 0.059) |

- V-read: 일곱 양 모두 통과 (W1 0.993–1.003). G1 (0.75, 1.0, 1.5) 0.994–0.998. 도구 칸 없음. P_EncDec 가 0 인 step 없음.
- DINO-WM multi 의 W3 칸은 seed 0 을 빼고 seed 1 만으로 읽는다 (봉인 규칙). 아래 표에서 이 칸은 seed 1 값이다.
- 화면 끝 (border median): 3.0 배의 W2 0.94, W3 1.00 이고 나머지 칸은 0 이다. 봉인의 단서 규칙은 W1 (> 0.50) 과 2.0 배만 보므로 문장에 붙지 않았다 (서술).

## Retention R (Real = 1, seed 평균)

R 은 양 a 와 1.0 사이의 pixel 차를 rollout 이 몇 배로 지키는지다: R = (P_roll(a) − P_roll(1.0)) / (P_EncDec(a) − P_EncDec(1.0)). Real 은 Enc-Dec 을 거친 실제 frame 이고 R = 1 이다. 값은 W1 (step 4–12) / W2 (13–28) / W3 (29–53).

| 양 | PT-C single | PT-C multi | DINO-WM single | DINO-WM multi |
|---|---|---|---|---|
| 0.5 | 0.623 / 0.354 / 0.262 | 0.921 / 0.803 / 0.678 | 0.555 / 0.242 / 0.106 | 0.839 / 0.662 / 0.584 |
| 0.75 | 0.568 / 0.151 / 0.241 | 0.991 / 0.827 / 0.742 | 0.454 / −0.146 / −0.014 | 0.957 / 0.679 / 0.669 |
| 1.25 | 0.594 / 0.320 / 0.160 | 0.975 / 0.984 / 0.805 | 0.420 / 0.137 / −0.033 | 1.008 / 1.153 / 1.085 |
| 1.5 | 0.613 / 0.322 / 0.154 | 0.996 / 0.968 / 0.779 | 0.491 / 0.182 / −0.028 | 0.999 / 1.026 / 0.785 |
| 2.0 (판정) | 0.641 / 0.350 / 0.221 | 0.909 / 0.793 / 0.608 | 0.539 / 0.201 / 0.030 | 0.841 / 0.737 / 0.499 |
| 3.0 | 0.683 / 0.378 / 0.243 | 0.897 / 0.747 / 0.543 | 0.575 / 0.220 / 0.042 | 0.805 / 0.605 / 0.352 |

- DINO-WM multi 의 W3 열은 seed 1 만의 값이다.
- 2.0 배 W1 의 seed 별 값 (seed 0 / seed 1): PT-C single 0.656 / 0.626, PT-C multi 0.908 / 0.911, DINO-WM single 0.540 / 0.539, DINO-WM multi 0.840 / 0.842.

## Verdicts (2.0 배, W1; D = R(X) − R(Y))

| 가설 | D [95 %] | seed 별 D (seed 0 / seed 1) | 표시 | 판정 |
|---|---|---|---|---|
| H-width (DINO-WM): multi − single | +0.302 [+0.279, +0.327] | +0.300 / +0.304 | multi 가 더 지킨다 | 참 |
| H-width (PT-C): multi − single | +0.269 [+0.249, +0.290] | +0.252 / +0.285 | multi 가 더 지킨다 | 참 |
| H-model: PT-C multi − DINO-WM multi | +0.068 [+0.058, +0.080] | +0.068 / +0.069 | 가르지 못함 (0.10 에 닿지 않음) | 가르지 못함 |

두 seed 조건 (multi 의 작은 seed 값이 single 의 큰 seed 값보다 큼): H-width (DINO-WM) 은 0.840 > 0.540, H-width (PT-C) 는 0.908 > 0.656 으로 맞다.

봉인 문장 (그대로):
- H-width (DINO-WM): "sand_sim 의 2 배 모래에서 양 셋으로 학습한 DINO-WM 은 한 양으로 학습한 DINO-WM 과 견주어 multi 가 더 지킨다 (두 seed; S 판 (설계 1.4, 한계 3)). 25 step 까지는 multi 가 더 지킨다, 50 step 까지는 multi 가 더 지킨다"
- H-width (PT-C): "sand_sim 의 2 배 모래에서 양 셋으로 학습한 PT-C 는 한 양으로 학습한 PT-C 와 견주어 multi 가 더 지킨다 (두 seed; S 판 (설계 1.4, 한계 3)). 25 step 까지는 multi 가 더 지킨다, 50 step 까지는 multi 가 더 지킨다"
- H-model: "sand_sim 의 2 배 모래에서 양 셋으로 학습한 PT-C 는 양 셋으로 학습한 DINO-WM 과 견주어 가르지 못함 (두 seed; S 판 (설계 1.4, 한계 3)). 25 step 까지는 가르지 못함, 50 step 까지는 PT-C 가 더 지킨다"

2.0 배의 창별 D:

| 가설 | W1 | W2 | W3 |
|---|---|---|---|
| H-width (DINO-WM) | +0.302 [+0.279, +0.327] | +0.536 [+0.501, +0.575] | +0.468 [+0.401, +0.538] (seed 1 만) |
| H-width (PT-C) | +0.269 [+0.249, +0.290] | +0.443 [+0.420, +0.469] | +0.387 [+0.356, +0.421] |
| H-model | +0.068 [+0.058, +0.080] 가르지 못함 | +0.056 [+0.020, +0.095] 가르지 못함 | +0.110 [+0.042, +0.179] PT-C 가 더 지킨다 (DINO-WM multi 는 seed 1 만) |

## Other cells (서술, 판정 밖)

- H-width 는 두 model 모두 여섯 양 (0.5, 0.75, 1.25, 1.5, 2.0, 3.0) 의 W1, W2, W3 에서 "multi 가 더 지킨다" 다 (D +0.215 에서 +1.119). DINO-WM 의 W3 는 seed 1 만으로 읽은 값이다.
- H-model 의 다른 칸: W1 은 0.5 배와 2.0 배, 3.0 배가 가르지 못함이고 0.75, 1.25, 1.5 배는 "다르지 않다" 다. 1.25 배의 W2 (−0.169 [−0.365, −0.026]) 와 W3 (−0.280 [−0.617, −0.022]) 는 "PT-C 가 덜 지킨다" 이고, 0.5 배와 0.75 배의 W2, 3.0 배의 W2 와 W3 은 "PT-C 가 더 지킨다" 다. 1.25 배는 multi 의 학습 양 사이 (1.0 과 1.5) 라 범위 안이다.
- single PT-C − single DINO-WM: 18 칸 가운데 17 칸이 "PT-C 가 더 지킨다" (0.5 배 W1 +0.068 [+0.048, +0.088] 만 가르지 못함). 2.0 배는 W1 +0.102 [+0.088, +0.117], W2 +0.149 [+0.121, +0.182], W3 +0.191 [+0.141, +0.245]. 한 양 학습에서는 PT-C 가 더 지키고, 양 셋 학습에서는 두 model 의 차가 2.0 배 W1 에서 0.10 에 닿지 않는다 (seed 0 읽기와 같다).
- seed 0 읽기 (`reading_sand.md`, 한 seed) 와 견주면 H-width 와 H-model 의 표시가 모두 같다. D 는 H-width (DINO-WM) +0.300 에서 +0.302, H-width (PT-C) +0.252 에서 +0.269, H-model +0.068 에서 +0.068 이다.
- 측정하지 않은 것: 양 셋 학습이 왜 2.0 배와 3.0 배 (학습 밖) 에서도 지키는지는 이 읽기로 가를 수 없다. seed 둘이다.

## Predictions

- 9 (seed 1 의 네 행 gate 통과) 맞음, 10 (H-width DINO-WM 참, 두 seed) 맞음, 11 (H-width PT-C 참, 두 seed) 맞음, 12 (H-model 참, 두 seed) 틀림 (가르지 못함). 표는 `predictions.md` 에 채웠다.
