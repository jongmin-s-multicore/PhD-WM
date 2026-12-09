# Paper Figure 5: cloth mid4 4.2x 정성 rollout

한 episode 의 rollout 프레임을 step 4, 8, 12 에서 GT, DINO-WM, M, PT-C, R-TF 다섯 줄로 나란히 보여 주는 정적 그림이다. 다섯 줄은 같은 episode, 같은 seed (seed 1), 같은 decoder 로 그렸다. 모델은 돌리지 않는다. 저장된 평가 파일의 rollout token 을 CPU 로 decode 한다.

## 그림

| 파일 | 배치 |
|---|---|
| `out/fig5_cloth42_qual.{png,pdf,json}` | 5행 (GT, DINO-WM, M, PT-C, R-TF) x 3열 (step 4, 8, 12) |
| `out/fig5_cloth42_qual_wide.{png,pdf,json}` | 3행 (step) x 5열 (방법) |

패널은 붙여 놓고 라벨은 작게 둔다. 글꼴은 Computer Modern, 색은 `figcommon.py` 의 팔레트 (GT 검정, DINO-WM 회색, M 주황, PT-C 청록, R-TF 자주) 와 같다. 각 줄 (또는 열) 의 색 막대와 표식이 방법을 구분한다.

## 그린 것

- 집합 `pr420/a420` (4.2x), 행 0, `episode_00004.mp4`. episode 번호가 짝수라 decoder 는 `D0` 이다 (LC6-patch 의 shared cross-fit decoder).
- step 4, 8, 12 는 rollout 의 k = 1, 5, 9 이다 (context 4 프레임 0..3 뒤).
- GT: `eval_sets.h5` 의 같은 행. 프레임별 cloth 픽셀 수가 `counts.npz` 와 같은지 확인한다.
- DINO-WM: `runs/cloth_mid4/eval/dino_mid4.npz` 의 `mid4_s1_e15`.
- M: `runs/cloth_mid4/eval/M_s1_e30.npz`. PT-C: `runs/cloth_mid4/eval/PTC_s1_e30.npz`.
- R-TF: `runs/ptc_mech/eval/R1_s1_e30.npz`. sha256 목록 `R1_s1_eval.sha256` 과 맞는지 확인한다.
- `--seed 0` 으로 seed 0 의 같은 episode 를 그릴 수 있다. `--row 50`, `--dino_seed` 도 있다.

## 스크립트가 확인하는 것

1. 입력 평가 파일의 sha256 앞 8자리가 고정한 값과 같다 (다르면 멈춘다).
2. 모델마다 저장된 `roll_mean` 과 다시 계산한 값의 상대 차이가 1e-3 이하다.
3. seed 1, 행 0 일 때 GT, M, PT-C 의 안쪽 픽셀 (y 40..216, x 10..214) 이 `runs/ptc_mech/videos/rows/png` 의 검증된 PNG 와 한 비트도 다르지 않다. 라벨 상자와 가장 좋은 패널의 테두리는 이 범위 밖이다.
4. `out/*.json` 에 위 확인 결과, 입력 sha256, 프레임별 sha256, 스크립트 sha256 을 남긴다.
5. DINO-WM 의 프레임 0..3 은 저장된 평가 token 이 아니라 DINO-WM 이 실제 프레임을 직접 encode 한 것이다. 그래서 json 의 `frames_0_3_equal_eval_tokens` 는 DINO-WM 만 false 이고 M, PT-C, R-TF 는 true 다. 그림에는 step 4 이상만 쓴다.

## 실행

```
CUDA_VISIBLE_DEVICES= envs/dino_wm/bin/python -B results/paper_figures/20261209_verified/fig5_cloth42_qual/fig5_cloth42_qual.py --out <새 경로>
CUDA_VISIBLE_DEVICES= envs/dino_wm/bin/python -B results/paper_figures/20261209_verified/fig5_cloth42_qual/fig5_cloth42_qual.py --orientation wide3x5 --out <새 경로>
```

스크립트는 시작할 때 `~/.mujoco/mujoco210/bin` 을 `LD_LIBRARY_PATH` 에 넣고 한 번 다시 실행한다. 이미 만들어 둔 `mujoco_py` 라이브러리를 `ld.so` 가 찾게 하려는 것이다 (프로세스 안에서 환경 변수를 바꾸면 소용이 없다). `--out` 이 이미 있으면 멈춘다.

## 테스트

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python -B results/paper_figures/20261209_verified/fig5_cloth42_qual/tests/test_fig5_cloth42_qual.py
```

두 배치의 출력, json 항목, 안쪽 픽셀 확인, PDF 글꼴, 덮어쓰기 거부, 틀린 sha 거부, `--seed 0`, 잘못된 `--row` 를 확인한다. 값은 출력하지 않는다. 22/22 통과.

`SHA256SUMS_fig5` 는 스크립트, README, 테스트, 출력 여섯 파일의 sha256 이다. 상위 `SHA256SUMS_paper_20261209` 는 건드리지 않았다.
