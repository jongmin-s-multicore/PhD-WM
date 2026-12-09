# 논문 그림: 2026-12-09 검증 완료 실험 넷 (Coder1, 2026-12-09)

봉인 읽기·Engineer 값 V·`result.md` 대조까지 끝난 네 가지 실험의 논문용 그림이다.
모든 숫자는 Analyst 의 봉인 JSON 네 개에서만 읽으며 평가 배열을 새로 계산하지 않는다.

## 파일 구성

| 파일 | 입력 봉인 JSON (`sha8`) | 출력 (`out/<stem>.{png,pdf,json}`) |
|---|---|---|
| `figcommon.py` | — | 공통 스타일 (`cmr10` + mathtext `cm`, 안쪽 눈금, muted palette, 덮어쓰기 방지) |
| `fig_sand_multi_amount.py` | `results/lab/analysis/multi_amount/ma_read_20261209T024129Z.json` (`5e1552d8`) | `out/fig_sand_multi_amount.{png,pdf,json}` |
| `fig_pour_water.py` | `results/lab/analysis/ptc_other_datasets/po_read_20261209T015658Z.json` (`80d40a6d`) | `out/fig_pour_water.{png,pdf,json}` |
| `fig_ldr_phyworld.py` | `results/lab/analysis/ldr_dinov2/ldr_read_20261209T015613Z.json` (`6b43d94f`) | `out/fig_ldr_phyworld.{png,pdf,json}` |
| `fig_global_vs_local_w.py` | `results/lab/analysis/c4_manifold/cm_wl_read_20261209T073439Z.json` (`b99b1eb2`) | `out/fig_global_vs_local_w.{png,pdf,json}` |
| `tests/test_figs_20261209.py` | — | 봉인 JSON 값과의 일치 (`1e-15`), `SHA256SUMS`, 변조·덮어쓰기 차단 확인 |

## 각 그림의 구성

1. **`fig_sand_multi_amount` (`sand_sim` seed 0):**
   - (a) W1 (`steps 1-9`) 양별 (`0.5–3.0x`) rollout retention $\bar{R}$, DINO-WM·PT-C 의 single 대 multi, `Real = 1` 실선, multi 학습 구간 `[0.75, 1.5]` 음영.
   - (b) 판정 양 `2.0x` 의 창별 (`W1`, `W2`, `W3`) $\bar{R}$ 와 `Real = 1`; DINO-WM multi 의 `W3` 는 `G-long` 미달(`x` 표식과 점선) 표시.
   - (c) `2.0x` 의 짝 차이 $D = \bar{R}_X - \bar{R}_Y$ 와 95 % bootstrap CI (`W3` 의 `G-long` 미판독 두 쌍 명시).
2. **`fig_pour_water` (ACWM-Phys Pour Water, `steps 50-59`):**
   - (a) 물 많음(판정, `n=24`) 과 물 적음(둘째, `n=26`) 에서 DINO-WM 과 PT-C 의 rollout 및 one-step $\bar{R}$, `Real = 1` 기준선.
   - (b) 짝 차이 $D = \bar{R}_{\mathrm{PT\text{-}C}} - \bar{R}_{\mathrm{DINO\text{-}WM}}$ 와 95 % bootstrap CI (`±0.10`, `±0.05` 문턱 표시).
3. **`fig_ldr_phyworld` (LDR on PhyWorld 빠른 공):**
   - (a) 공개 체크포인트 `L0` 의 빠른 공 (`|v| > 4`, `n=88`) rollout 평균 속도(`k=1-10`) 와 `k=10` 속도(`n=51`), `Real` 참 속도(`5.291`) 실선과 학습 구간 `[1, 4]` 음영.
   - (b) 고정 DINOv2 위 행들(`DINO-WM 1/1`, `PT-C s0 5/5`, `D1 5/5`, `D2-TF 5/5`, `D2 0/5 fail`) 의 빠른 공 one-step 속도 차이 $d$ (대 DINO-WM, 95 % CI, class 및 `D2` gate 0/5 실패 빈 표식). `PT-C s0` 의 one-step $d$ 는 같은 `n=176` 위의 봉인 차이 항등식 $d(\mathrm{D1}-\mathrm{DINO\text{-}WM}) - d(\mathrm{D1}-\mathrm{PT\text{-}C\ s0})$ 으로 정확히 구한다.
   - (c) 빠른 공 rollout (`k=10`) 속도 차이 $d$ 와 95 % CI (`D1 vs. DINO-WM`, `D1 vs. PT-C s0`, `D2-TF`, `D2 0/5 fail`).
4. **`fig_global_vs_local_w` (전역 $W$ 대 국소 $W$, cloth one-step 변화):**
   - (a) 여섯 천 크기(`0.10–4.2x`, pool 구간 `[0.26, 2.48]` 음영) 에서 칸 `(K=256, r=64)` 의 전역 $W$ (5-seed SD), 크기-국소 대조, 상태-국소 $W$ 의 FVU 와 `Real (exact = 0)` 실선 (위), 그리고 짝 차이 $D = \mathrm{FVU}_{\mathrm{global}} - \mathrm{FVU}_{\mathrm{local}}$ 와 95 % CI (아래).
   - (b) `1.00x` set (`n=900`, `r=256`) 에서 pool 변화 수 $N$ (`512 → 9,000`) 에 따른 전역 $W$ FVU 곡선 (전체 프레임 및 천 패치) 과 `Real (exact = 0)`.

## 시험

```bash
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 \
  python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python -B results/paper_figures/20261209_verified/tests/test_figs_20261209.py
```
