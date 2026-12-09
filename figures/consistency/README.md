# 물리 보존 위반과 Physics-IQ 스타일 롤아웃 지표 (2026-12-09, v1)

이미 검증·봉인된 평가 출력과 저장된 rollout 만 읽어 CPU 에서 계산한 **사후 서술 지표**다. 모델을 다시 돌리지 않고 GPU 를 쓰지 않는다. 판정(가설 맞음·틀림)에 쓰지 않는다.

## 내용

1. Pour Water 물 총량 보존 위반과 붓기 전 인과 순서 위반을 한 표에 둔다 (`t = 4..59`).
   - 총 물 픽셀 `W_tot(t)`: 전체 화면 `px/full/{real,encdec,roll}/<g>` (10월 검증 HSV 마스크).
   - 초기 드리프트 `|W(t) - W(4)| / max(W(4), 1)` 의 평균과 최대, Real 대비 상대 오차 `|W(X,t) - W(Real,t)| / max(W(Real,t), 1)`, 부호 있는 비 `W(X)/max(W(Real),1)`.
   - `PT-C - DINO-WM` 짝 차이: episode multinomial bootstrap 10,000 회, `default_rng(0)`.
   - PT-C 는 checkpoint e26..e30 5 개를 episode 마다 평균한 값이다.
   - 인과 순서 위반(`r_early`, `S_early`, `Δ_r`)은 `results/ptc_other/early_fill/out/early_fill_values.json` (sha256 `8fa50a89...`) 에서 가져온다. 이 파일은 읽기만 한다.
2. Cloth `mid4` 면적 보존 위반 (`t = 4..12`, Real, Enc-Dec, DINO-WM (B), M, PT-C (C), R-TF (R1), 크기 1.00x, 0.10x, 4.2x. JSON 에는 0.26x, 2.48x 도 있다).
   - Real 대비 상대 면적 오차 (분모 `max(A(Real,t), 1)`, `A(Real,t) > 0` 인 step 만 쓴 값도 JSON 에 있다), 부호 있는 면적 비, step 간 면적 변동 `|A(t) - A(t-1)| / max(A(4), 1)` (`t = 5..12`).
   - B 는 gate 를 통과한 seed 1, 2, 3 (`m4f_values.json` 의 `seeds_used`), M, C, R1 은 seed 0, 1, 2 (e26..e30 평균). 신뢰구간은 100 episode bootstrap, seed 범위는 seed 별 평균의 최소·최대다.
3. Physics-IQ 스타일 지표 (`1D Area IoU`, `Temporal Area-Consistency`, 2D `Spatial IoU`, `Weighted Spatial IoU`, `MSE`, `L1`).
   - 1D 는 위 두 데이터셋의 전체 episode (Pour 100, Cloth 크기마다 100).
   - 2D 는 저장된 영상 프레임만 쓴다. Pour Water 는 `runs/paper_videos_20261209/pour_water/frames.npz` 의 5 episode, Cloth 는 평가 npz 에 저장된 `video_tokens` (크기마다 row 0, 50) 를 공유 decoder `D_(번호 mod 2)` 로 CPU 에서 복원한 것이다. 5 개와 2 개 episode 의 평균이라 신뢰구간을 내지 않았다.
   - `Weighted Spatial IoU` 의 가중치는 Real 의 frame 3 대비 변화량(RGB 평균 절대차)이다. `Temporal Area-Consistency = 1 / (1 + e_temp)`, `e_temp` 는 step 간 면적 변화의 Real 과의 평균 절대차를 Real 평균 면적으로 나눈 값이다.

## 알려 둘 점

- `0.10x` 에는 Real 의 cloth 면적이 0 인 frame 이 있다. 그래서 분모에 1 픽셀 하한을 두었고, Real 행의 부호 있는 면적 비가 1 이 아니다 (0.988).
- Cloth 2D 지표는 CPU 에서 복원한 그림이라 GPU 평가의 저장 픽셀 수와 최대 2 픽셀 다르다 (`max_abs_cloth_px_diff_cpu_vs_gpu_eval`). 1D 지표와 보존 위반 표는 저장된 픽셀 수를 그대로 쓰므로 영향이 없다.
- 입력 파일의 sha256 을 계산 전후에 비교한다 (`inputs_unchanged`). 입력은 `inputs_sha256` 에 모두 적혀 있다.

## 실행

```bash
export LH_ROOT=<작업 루트> LP_ROOT=<작업 루트>
PO_STUB_REAL_PY=<dino_wm 환경의 python> CUDA_VISIBLE_DEVICES= \
  bash results/ptc_other/py_with_stubs.sh results/paper_metrics_20261209/phys_violations_v1.py --threads 6
```

`cloth_size_eval2` 가 `gym` 과 `mujoco_py` 를 불러오므로 `py_with_stubs.sh` 로 실행한다. 계산은 약 85 초 걸린다. `out/` 에 이미 결과가 있으면 덮어쓰지 않고 멈춘다.

시험: `python -B tests/test_phys_violations.py` (39 개. 손으로 계산한 작은 사례와, 봉인된 npz 에서 다시 계산한 칸 비교).

산출물: `out/phys_violations.json`, `out/phys_violations_tables.md`.
