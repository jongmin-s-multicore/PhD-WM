# Reading: sand_sim PT-C-TF single (sealed ma_read_tf_v2)

- 적은 때: 2026-12-09T12:29:37Z (Analyst). 봉인 읽기 `ma_read_tf_v2.py` (8aecfc37, Engineer code V 통과, 기록 `20261209_multi_amount.md` 56절) 를 2026-12-09T12:28:47Z 에 CPU 로 돌렸다 (rc 0). 출력 `ma_read_tf_v2_sand_single_20261209T122847Z.json`.
- 입력: `runs/multi_amount/sand/eval/PTCTF_single_e26..e30.npz` (5 file) 과 이미 읽은 PT-C single, DINO-WM single. Hardware 의 목록 `ptctf_single_eval.sha256` (be38de38, 7 file) 은 a training host 끝 표시 12:27:47Z 뒤 12:28:28Z 에 `sha256sum -c` 로 통과했다 (Hardware 의 말). 나는 읽은 뒤에도 같은 목록을 확인해 통과했다 (입력이 읽는 동안 바뀌지 않았다).
- 주의: 읽을 때 Engineer 의 평가 끝 확인은 아직 오지 않았다. 12:30Z 마감 때문에 먼저 읽었고 (seed 1 의 sand 두 seed 읽기와 같은 순서), Engineer 의 끝 확인이 오면 입력이 같음을 이 노트에 한 줄로 더한다. 입력이 바뀌면 다시 돌린다. Coder1 의 report (`report_tf_single_only`) 는 열지 않았다.
- PT-C-TF multi 는 아직 평가가 없어 (status "missing") 읽지 않았다. multi 의 칸 (H-TF-sand multi, H-width-TF, H-TF-hold-sand multi) 은 "읽지 못함 (PT-C-TF multi 없음)" 이다. 짝 PT-C 의 움직임 비율 m (`--pair-move`) 은 주어진 file 이 없어 적지 못했다 (서술).
- record_problems 없음. seed 하나라 판정은 예비다 (설계 1.4, 한계 3). episode 는 양마다 n = 50, 구간은 episode bootstrap 10,000 번.

## Row and gate

| Row | 학습 양 | checkpoint | gate 통과 | G-long W2 / W3 (최대 \|b\|) |
|---|---|---|---|---|
| PT-C-TF single | 1.0 | e26–e30 | 5 / 5 (G2 e 0.052–0.053, G3 E1 0.387–0.387) | 통과 (0.177) / 못 넘음 (0.269–0.297 > 0.20) |
| PT-C single (짝) | 1.0 | e26–e30 | 5 / 5 | 통과 (0.016) / 통과 (0.175) |

- V-read: 일곱 양 모두 통과 (W1 0.993–1.003). 도구 칸 없음. P_EncDec 0 인 step 없음.
- PT-C-TF 는 W3 (step 29–53) 의 범위 안 gate 를 넘지 못해 W3 의 판정은 읽지 않는다 (봉인 규칙). W2 (step 13–28) 는 넘었다.

## Retention R (Real = 1, single 행)

R 은 양 a 와 1.0 사이의 pixel 차를 rollout 이 몇 배로 지키는지다. 값은 W1 (step 4–12) / W2 (13–28) / W3 (29–53), checkpoint 평균, n = 50 episode.

| 양 | PT-C-TF single | PT-C single | DINO-WM single |
|---|---|---|---|
| 0.5 | 0.765 / 0.489 / 0.329 | 0.643 / 0.391 / 0.249 | 0.548 / 0.231 / 0.116 |
| 0.75 | 0.756 / 0.415 / 0.276 | 0.578 / 0.162 / 0.227 | 0.446 / −0.189 / −0.057 |
| 1.25 | 0.690 / 0.438 / 0.261 | 0.603 / 0.305 / 0.106 | 0.422 / 0.137 / −0.018 |
| 1.5 | 0.752 / 0.523 / 0.407 | 0.625 / 0.302 / 0.113 | 0.486 / 0.185 / −0.013 |
| 2.0 (판정) | 0.788 / 0.583 / 0.426 | 0.656 / 0.358 / 0.194 | 0.540 / 0.209 / 0.039 |
| 3.0 | 0.845 / 0.654 / 0.485 | 0.693 / 0.381 / 0.206 | 0.576 / 0.231 / 0.045 |

- PT-C-TF 의 W3 열은 G-long 으로 비교에 쓰지 않는다 (값만).

## Verdicts (2.0 배, W1; D = R(PT-C-TF) − R(PT-C))

| 가설 | D [95 %] | 표시 | 판정 |
|---|---|---|---|
| H-TF-sand (single): PT-C-TF single − PT-C single | +0.132 [+0.106, +0.160] | TF 가 더 지킨다 | 참 |
| H-TF-hold-sand (single) | 같은 값 | TF 가 더 지킨다 | 참 (교체 유지) |

봉인 문장 (그대로):
- H-TF-sand (single): "sand_sim 의 2 배 모래에서 teacher forcing 으로 학습한 PT-C (한 양) 는 rollout loss 로 학습한 PT-C (한 양) 와 견주어 TF 가 더 지킨다 (seed 하나, 예비). 25 step 까지는 TF 가 더 지킨다, 50 step 까지는 읽지 않음 (범위 안 gate, W3) [42.1 병기 — 학습 양 b(W1..W3): a100: TF (-0.049, -0.173, -0.284; 0.952, 0.841, 0.753 배) vs PT-C (+0.006, -0.015, -0.169; 1.006, 0.985, 0.845 배) | TF m_2.0(W1..W3)=(0.513, 0.417, 0.513) | 1.0 배 G-long (W2, W3): TF (통과, 실패) vs PT-C (통과, 통과)]"
- H-TF-hold-sand (single): "sand_sim 의 2 배 모래에서 PT-C 대 R-TF 교체 유지 관점에서 teacher forcing 으로 학습한 PT-C (한 양) 는 rollout loss 로 학습한 PT-C (한 양) 와 견주어 TF 가 더 지킨다 -> H-TF-hold-sand 참 (seed 하나, 예비). 25 step 까지는 TF 가 더 지킨다, 50 step 까지는 읽지 않음 (범위 안 gate, W3) [42.1 병기 — 학습 양 b(W1..W3): a100: TF (-0.049, -0.173, -0.284; 0.952, 0.841, 0.753 배) vs PT-C (+0.006, -0.015, -0.169; 1.006, 0.985, 0.845 배) | TF m_2.0(W1..W3)=(0.513, 0.417, 0.513) | 1.0 배 G-long (W2, W3): TF (통과, 실패) vs PT-C (통과, 통과)]"

창별 D (PT-C-TF single − PT-C single):

| 양 | W1 | W2 | W3 |
|---|---|---|---|
| 0.5 | +0.121 [+0.074, +0.179] TF 가 더 지킨다 | +0.098 [+0.024, +0.186] 가르지 못함 | 읽지 않음 (범위 안 gate, W3) |
| 0.75 | +0.178 [+0.079, +0.335] TF 가 더 지킨다 | +0.253 [+0.078, +0.550] TF 가 더 지킨다 | 읽지 않음 (범위 안 gate, W3) |
| 1.25 | +0.087 [+0.013, +0.196] 가르지 못함 | +0.133 [-0.004, +0.348] 가르지 못함 | 읽지 않음 (범위 안 gate, W3) |
| 1.5 | +0.127 [+0.079, +0.183] TF 가 더 지킨다 | +0.220 [+0.126, +0.347] TF 가 더 지킨다 | 읽지 않음 (범위 안 gate, W3) |
| 2.0 (판정) | +0.132 [+0.106, +0.160] TF 가 더 지킨다 | +0.225 [+0.173, +0.285] TF 가 더 지킨다 | 읽지 않음 (범위 안 gate, W3) |
| 3.0 | +0.152 [+0.134, +0.170] TF 가 더 지킨다 | +0.273 [+0.239, +0.311] TF 가 더 지킨다 | 읽지 않음 (범위 안 gate, W3) |

## Caveats and stability (설계 38.3, 42.1)

- 범위 안 치우침 b (a100, 학습 양): PT-C-TF W1 −0.049 (0.952 배), W2 −0.173 (0.841 배), W3 −0.284 (0.753 배). 짝 PT-C W1 +0.006, W2 −0.015, W3 −0.169. PT-C-TF 의 b 는 모두 음수라 "범위 안에서 크게 그리는 치우침" 단서 (양수일 때) 는 붙지 않는다.
- 움직임 비율 m: PT-C-TF single 의 a100 W1 0.544, a200 W1 0.513 (W2 0.417, W3 0.513). 문턱 0.5 아래가 아니므로 "덜 움직여 양이 남는 것" 단서는 붙지 않는다 (예측 17 거짓). 문턱과의 차가 0.013 이라 가깝다 (서술). 짝 PT-C 의 m 은 file 이 없어 적지 못했다.
- 1.0 배 G-long: W2 는 둘 다 통과, W3 는 PT-C-TF 만 못 넘음. W2 에서 PT-C-TF 만 못 넘고 PT-C 는 넘는 경우가 아니므로 42.1 의 "긴 창 안정성 손실" 문장은 붙지 않았다 (`w2_stability_loss` false).
- copy R (frame 3 고정, 서술): 2.0 배 W1 0.927 (e 0.077).
- PT-C-TF single − DINO-WM single (서술): 2.0 배 W1 +0.248, W2 +0.374, 3.0 배 W1 +0.268, W2 +0.422 이고 모두 "PT-C-TF 가 더 지킨다".

## Predictions

- 15 (H-TF-sand single 참) 맞음, 17 (판정 칸에 "TF 가 더 지킨다" 단서) 거짓. 13, 14, 16, 18 은 PT-C-TF multi 가 없어 읽지 못함. 표는 `predictions.md` 에 채운다.
