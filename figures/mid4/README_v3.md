# mid4 논문 그림 v3: R-TF 세 seed 평균, 범례 이름 바꿈 (Paper 13:00Z 확정용)

통과한 v1, v2 파일은 그대로 두고 새 이름으로 만들었다.

| 그림 | 스크립트 | 출력 |
|---|---|---|
| 그림 3 (천 크기 읽기) | `fig_size_readout_v3.py` | `out/fig_size_readout_v3.{png,pdf,json}` |
| 그림 4 (`u(k)`, 4.2 와 2.48) | `fig_u_k_v3.py` | `out/fig_u_k_v3.{png,pdf,json}` |

R-TF 값과 확인은 `r1row_v3.py` 에 있다.

## v2 와 다른 점

1. R-TF 는 seed 0 한 개 대신 R1 의 seed 0, 1, 2 로 그린다. seed 하나는 체크포인트 `e26..e30` 다섯 개의 평균이고, 행 값은 seed 평균이다. PT-C, M 행과 같은 방식이라 seed 값은 작은 빈 표식과 구간 (그림 3), 가는 선 (그림 4) 으로, 평균은 굵은 선과 채운 표식으로 그린다. R-TF 는 v2 의 점선과 빈 마름모 대신 다른 행과 같은 실선과 채운 마름모를 쓴다.
2. 범례 이름: PT-C 는 `Ours`, M 은 `DINO-WM, rollout-trained`, R-TF 는 `Ours, teacher-forced`. DINO-WM 과 Real 은 그대로다.
3. DINO-WM, M, PT-C 의 값은 바꾸지 않았다. 시험이 v2 의 json 과 같은지 비교한다.

## 입력 확인

- R1 평가 파일 15 개 (`runs/ptc_mech/eval/R1_s{0,1,2}_e{26..30}.npz`) 는 Hardware 의 목록 `runs/lab/hardware/pm/lists/R1_s{0,1,2}_eval.sha256` 의 sha256 과 같아야 한다. 다르면 멈춘다.
- 같은 방식으로 다시 계산한 PT-C 가 `m4f_values.json` 의 저장값과 1e-9 안에서 같아야 한다. 다르면 멈춘다.
- 작은 쪽 0.10, 0.26, 0.40 배의 R-TF 값은 Engineer 가 통과시킨 `reading_r1seeds_small.md` (392e9073) 의 json 과, 큰 쪽 2.00, 2.48, 4.2 배는 `result.md` 19.1 의 json (`pm_r1seeds_20261209T015017Z.json`) 과 1e-12 안에서 같은지 시험한다. 범위 안 크기와 그림 4 는 npz 에서 따로 계산해 비교한다.

## 실행과 시험

```
CUDA_VISIBLE_DEVICES= envs/dino_wm/bin/python -B results/paper_figures/mid4/fig_size_readout_v3.py --out <새 경로>
CUDA_VISIBLE_DEVICES= envs/dino_wm/bin/python -B results/paper_figures/mid4/fig_u_k_v3.py --out <새 경로>
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/paper_figures/mid4/tests/test_figs_v3.py
```

`SHA256SUMS_paper_mid4_v3` 는 `r1row_v3.py`, 두 스크립트, 시험, 이 README, `out/` 의 여섯 파일이다. 통과한 `SHA256SUMS_paper_mid4`, `SHA256SUMS_paper_mid4_v2` 는 건드리지 않았다.
