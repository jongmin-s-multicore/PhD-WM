# Paper Figure 6 v2: Pour Water 이른 채움 곡선, 논문 이름과 색

통과한 `results/ptc_other/early_fill/out/fig_pour_early_fill` (그림과 json, `SHA256SUMS_early_fill`) 는 그대로 두고, 이름과 색만 바꾼 그림을 새 이름으로 만들었다. 곡선 값은 v1 과 같다.

| 파일 | 내용 |
|---|---|
| `fig6_pour_early_fill_v2.py` | 그림 스크립트 |
| `out/fig6_pour_early_fill_v2.{png,pdf,json}` | 그림과 그린 값 |
| `tests/test_fig6_pour_early_fill_v2.py` | 시험 |

## v1 과 다른 점

- 범례 `PT-C` 는 `Ours` 로 바꿨다.
- 색을 그림 3, 4, 7 에 맞췄다. DINO-WM 은 그 회색 (`#7a7a7a`) 실선, Ours 는 그 청록 (`#1f6f78`) 이다. 주황은 쓰지 않는다 (주황은 `DINO-WM, rollout-trained` 색이다).
- Enc-Dec 는 DINO-WM 회색과 구별되게 더 옅고 (`#a6a6a6`) 가는 (0.8) 짧은 점선으로 바꿨다. Real 은 검정 실선 그대로다.
- 회색 띠, `t_pour` 세로 점선, 가로 θ 점선, 패널 배치와 글자 크기는 v1 과 같다.

## 입력

스크립트는 평가 파일을 읽지 않는다. 통과한 v1 의 `out/fig_pour_early_fill.json` (곡선, `t_pour` 중앙값, θ) 과 `out/early_fill_values.json` (그룹 크기 n) 을 읽는다. 두 파일의 sha256 이 `results/ptc_other/early_fill/SHA256SUMS_early_fill` 의 값과 같아야 하고, v1 그림 json 이 적은 values json 의 sha256 도 같아야 한다. 다르면 멈춘다.

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python -B results/paper_figures/20261209_verified/fig6_pour_early_fill/tests/test_fig6_pour_early_fill_v2.py
```

확인하는 것: 곡선, `t_pour`, θ, n 이 v1 json 과 정확히 같음. 범례 이름. 색이 그림 3, 4 의 `figcommon` 값과 같음. 주황이 없음. Enc-Dec 가 DINO-WM 보다 옅고 가늚. PDF 글꼴이 Computer Modern 뿐임. 덮어쓰기 거부와 고정 sha 거부. 값은 출력하지 않는다.

`SHA256SUMS_fig6` 은 스크립트, 시험, 이 README, 출력 세 파일의 sha256 이다. 상위 `SHA256SUMS_paper_20261209` 와 `SHA256SUMS_early_fill` 은 건드리지 않았다.
