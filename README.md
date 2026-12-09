<div align="center">

# PhD-WM: Patch-level phase-space Dynamics World Model

**Hanbin Oh, Jaekyung Kim, Guebeen Lee**

School of Computer Science and Engineering, Chung-Ang University

Team 06 · Task ID T12 (CSE 59358-01 3D Machine Intelligence, Fall 2026)

[![Report](https://img.shields.io/badge/Report-PDF-b31b1b)](https://github.com/jongmin-s-multicore/paper/blob/main/main.pdf)
[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://jongmin-s-multicore.github.io/PhD-WM/)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-ptc--cloth-yellow)](https://huggingface.co/hanbin5/ptc-cloth)

<img src="assets/readme/qualitative_rollout.png" width="95%">

<sub>Qualitative rollout comparison in a high-water-volume simulation (Pour Water). Frames at the same video times show the simulation, DINO-WM, and our method; <i>t</i> denotes the zero-indexed video frame number. In this example, DINO-WM predicts water accumulating in the receiving container earlier, while our rollout retains water in the pouring container for longer, closer to the simulated sequence. We noticed this pattern while viewing rollouts (post hoc, one seed); the final amount of water does not differ clearly between the two models.</sub>

</div>

## Abstract

World models can produce visually plausible rollouts, yet their predictions increasingly violate physical laws over long horizons, especially outside the training distribution.
Physics-based learning mitigates this by supplying explicit physical quantities, but a world model observes only pixels and knows neither these quantities nor which dynamics govern the scene.
Prior latent models that recover such quantities from pixels assume simple dynamics and lightweight encoders, which restricts them to simple systems.
We instead treat the features of a frozen, pre-trained DINOv2 encoder as an abstract physical state, and tie them to dynamics by augmenting each patch token with a latent derived from its temporal derivative.
A residual Transformer predictor jointly updates both latents across patches, predicting changes relative to the current state.
We evaluate out-of-distribution generalization on deformable and particle-based scenarios.

## Method

<p align="center"><img src="assets/readme/method_overview.png" width="90%"></p>

## Main results

**Cloth Size (Table 1).** Drift *u* toward the training range on unseen cloth sizes (trained on 0.60–1.60×). *u* = 0 keeps the true size and *u* = 1 reaches the nearest training size (lower is better). Mean over three seeds and model steps 4–12.

| Model (*u* ↓) | 0.10× | 0.26× | 0.40× | 2.00× | 2.48× | 4.2× |
|---|---|---|---|---|---|---|
| DINO-WM (teacher-forced) | 0.322 | 0.237 | 0.237 | 0.361 | 0.281 | 0.296 |
| DINO-WM (autoregressive) | 0.408 | 0.310 | 0.327 | 0.156 | 0.192 | 0.310 |
| Ours (autoregressive) | 0.287 | 0.198 | 0.190 | 0.132 | 0.149 | 0.186 |
| Ours (teacher-forced) | 0.137 | 0.186 | 0.294 | 0.096 | 0.125 | 0.100 |

<p align="center"><img src="assets/readme/fig_size_readout_v5.png" width="48%"> <img src="assets/readme/fig5_cloth42_qual_v3.png" width="48%"></p>

**Water and sand (Table 2).** On Pour Water with high water, before the real stream arrives DINO-WM already fills the target box with 0.546 of the real final amount, while ours stays close to the real scene (0.011 vs. 0.007). On Push Sand at 2.0×, ours keeps 0.641 vs. 0.539 of the sand difference with one training amount and 0.909 vs. 0.841 with three (two seeds); copying the last observed frame gives 0.927, because all models move the sand about half as much as the real scene.

<p align="center"><img src="assets/readme/fig6_pour_early_fill_v2.png" width="80%"></p>

**PushT planning (Table 4).** MPC-CEM success rate, one seed.

| Model | 25 steps (50 pairs) | 50 steps (30 pairs) | Farther (20 pairs) |
|---|---|---|---|
| DINO-WM | 0.72 | 0.17 | 0.00 |
| Ours | 0.84 | 0.40 | 0.20 |

<p align="center"><img src="assets/readme/fig_pusht_planning_v3.png" width="80%"></p>

**Limitations.** Our results are empirical. To our knowledge, there is no theoretical account of why the dynamics latent and the residual, patch-wise update help the predictor follow the dynamics out of distribution: tests of locality, velocity dependence and latent forces did not explain it, so we cannot say in advance for which physical quantities or scenes the gain will hold. Our comparisons cover 9-step rollouts; over longer rollouts our cloth breaks into pieces.

## Names in the report and in the code

In the code and in the result documents our model is called **PT-C**. The report uses these names:

| Report | Code and documents |
|---|---|
| DINO-WM (teacher-forced) | DINO-WM mid4 base, row B (`work/thread0-clothsize`, `predictor_multi.py`) |
| DINO-WM (autoregressive) | row M (`cloth_mid4/m4_mmodel_v2.py`, `m4_mtrain_v2.py`) |
| Ours (autoregressive) | PT-C, row C (`cloth_mid4/m4_train_v2.py`, model in `lc6_patch/lc6p_models.py`) |
| Ours (teacher-forced) | R-TF / R1 (`ptc_split/rs_models.py`, `rs_train.py`; `ptc_mech/`) |

## What is in this repository

Repository: https://github.com/jongmin-s-multicore/PhD-WM (branch `main`). The submitted zip is `git archive` of `main` at the submission deadline; the commit id is stored as the zip comment (`unzip -z <zip>`).

This is a copy of branch `hanbin5/ptc-cloth` of [jongmin-s-multicore/thread0](https://github.com/jongmin-s-multicore/thread0/tree/hanbin5/ptc-cloth) at commit `56a682b`, plus the scripts that draw the report figures (`paper_figures/`).

| Path | Content |
|---|---|
| `train.py`, `plan.py`, `models/`, `conf/`, `datasets/`, `env/`, `planning/` | DINO-WM code (fork of [gaoyuezhou/dino_wm](https://github.com/gaoyuezhou/dino_wm) at `0a9492f`); see `README_upstream.md` |
| `repro/` | our DINO-WM reproduction: environment setup, settings (`repro/SETTINGS.md`), evaluation scripts |
| `ptc_cloth/work/results/` | our model, training, evaluation and analysis code for every experiment in the report |
| `ptc_cloth/docs/` | design (written before the values) and result of each experiment (Korean) |
| `ptc_cloth/reports/`, `ptc_cloth/analysis/` | report tables and the sealed readings the report numbers come from |
| `ptc_cloth/figures/` | earlier versions of the cloth and PushT figures with the values behind them |
| `paper_figures/` | the scripts and values of the figures in the report (see below) |
| `README_ptc_cloth.md`, `ptc_cloth/README.md`, `ptc_cloth/README_20261209.md` | detailed READMEs of the experiments, setup and runs |

Datasets and checkpoints are not in this repository. They are on Hugging Face (links above). `ptc_cloth/README.md` ("Stored files on Hugging Face") says where to put each file.

This is our own experiment, not a reproduction of a published paper. DINO-WM is the baseline; we retrained it on our data with its original setting (teacher-forced) and with our training setting (autoregressive).

## Environment

- Python 3.9.19, PyTorch 2.3.0 + CUDA 12.1, torchvision 0.18.0 (full list: `environment.yaml`).
  `conda env create -f environment.yaml`, then `repro/setup/` installs the rest; check with `repro/setup/check_env.sh`.
- Cloth, sand and water data were generated with PyFleX (`env/deformable_env`, `ptc_cloth/work/results/sand_sim`, `water_sim`).
- Frozen encoder: DINOv2 ViT-S/14 (downloaded by `torch.hub`).
- GPUs: RTX 3090 Ti and RTX 3090 (24 GB). Our model: batch 8, 13-frame clips, 61,170 steps, fp32, peak GPU memory 3.70 GiB (torch), 0.154–0.165 s per step on an RTX 3090 Ti. DINO-WM (autoregressive): 3.62 GiB, 0.144–0.155 s per step.

## Data and checkpoints

Nothing large is stored in this repository. Download with `huggingface-cli download <repo> --repo-type <model|dataset> --local-dir <dir>`:

| What | Where | Used for |
|---|---|---|
| Cloth Size training data (four sizes, 3,800 episodes) | dataset [`hanbin5/cloth-sim`](https://huggingface.co/datasets/hanbin5/cloth-sim) | training all cloth models |
| Cloth Size evaluation sets (0.10–4.2×, 100 episodes each) | dataset [`hanbin5/cloth-sim-eval`](https://huggingface.co/datasets/hanbin5/cloth-sim-eval) | Table 1, figures |
| Our checkpoints (PT-C, R-TF/R1, ablation rows, Pour Water, Push Sand, PushT), token statistics, evaluation outputs, videos | model [`hanbin5/ptc-cloth`](https://huggingface.co/hanbin5/ptc-cloth) (`cloth_mid4/`, `mech/`, `ptc_split/`, `other_datasets/`, `multi_amount/`, `pusht_planning/`, `long_rollout/`, `eval/`, `stats/`, `videos/`) | all tables |
| DINO-WM (teacher-forced) cloth checkpoints | model [`hanbin5/dino-wm-cloth-size`](https://huggingface.co/hanbin5/dino-wm-cloth-size) | DINO-WM rows |
| Pour Water data | ACWM-Phys (see `ptc_cloth/SOURCES_20261209.md`) | Table 2 |
| PushT data | DINO-WM release (see `README_upstream.md`) | Table 4 |
| Push Sand data | generated with `ptc_cloth/work/results/sand_sim/` and `water_sim/` (PyFleX) | Table 2 |

`ptc_cloth/README.md` ("Stored files on Hugging Face") says where to put each file. Rows that were still training on 2026-12-09 (R1b seed 2, Push Sand teacher-forced and water seed 1, PushT and Pour Water teacher-forced) are added to `hanbin5/ptc-cloth` after they are checked.

## Paths

The scripts use these environment variables (`repro/env.sh` sets them; `ptc_cloth/README.md`, "Paths"):

- `DINO_WORK`: working folder. Copy `ptc_cloth/work/` into it, and put this repository with `ptc_cloth/work/thread0-clothsize/` over it at `$DINO_WORK/thread0-clothsize`.
- `DATASET_DIR`: data folder (Hugging Face datasets above).
- `DINO_TRAIN`: DINO-WM training outputs.

LeHami (`f90a3b1`) and the LDR public code are read from separate checkouts; they are used only by rows that are not in the report tables.

## How each table and figure of the report is made

Run the scripts from `$DINO_WORK`. Each folder has a README with the arguments; `run_*.sh` scripts list the order.

| Report | Training | Evaluation and numbers | Figure |
|---|---|---|---|
| Table 1 (cloth size, u), Fig. 3 (size readout) | `cloth_mid4/run_m4_stage1.sh` (inputs, PT-C seed 0), `run_m4_c_seed.sh 1`, `2` (PT-C seeds), `run_m4_m_seed_v2.sh checks` then `0`, `1`, `2` (DINO-WM autoregressive); DINO-WM teacher-forced: `work/thread0-clothsize/repro/colab/predictor_multi.py`; Ours teacher-forced: `ptc_split/rs_train.py`, `ptc_mech/` (R1) | `cloth_mid4/run_m4_stage2.sh`, `run_m4_f_eval.sh eval all`, `run_m4_f_eval.sh report` (`m4_report_f.py`); values in `ptc_cloth/reports/cloth_mid4_followup/` | `python paper_figures/main/fig_size_readout_v5.py --out <stem>` |
| Fig. 4 (4.2× qualitative) | as above | shared decoder: `lc6_patch/run_stage0.sh` | `paper_figures/main/fig5_cloth42_qual_v3.py` |
| Table 2 (Pour Water, Push Sand) | `ptc_other/` (Pour Water), `multi_amount/`, `sand_sim/`, `water_sim/` (Push Sand, one and three amounts) | `multi_amount/ma_eval_v*.py`, `ptc_other/`; early fill: `paper_figures/early_fill/po_pour_early_fill.py`, `early_fill_core.py` | Fig. (early fill): `paper_figures/verified/fig6_pour_early_fill/fig6_pour_early_fill_v2.py` |
| Table 3 (ablations) | `ptc_mech/run_pm_e3.sh`, `run_pm_r1.sh`, `run_pm_e6.sh` (see the Table 3 commands below) | `ptc_mech/run_pm_eval_v5.sh`; numbers: `paper_figures/ablation/pm_2x2_v1.py`, `ptc_cloth/analysis/ptc_mechanism/pm_read_v31.py` | – |
| Table 4 (PushT planning), PushT figure | `pusht_planning_ptc/` | `pusht_planning_ptc/` (MPC-CEM, 300 samples, top 30, 30 steps) | `paper_figures/pusht/fig_pusht_planning_v3.py` |
| u(k) over 9 steps | as Table 1 | as Table 1 | `paper_figures/main/fig_u_k_v4.py --out <stem>` |
| u(k) over 50 steps, decoded long rollouts | as Table 1 | `long_rollout/run_gen_long.sh`, `run_lr_eval.sh`, `run_lr_eval_r1_v2.sh` | `paper_figures/main/fig_u_k_long_v2.py`; `long_frames.py` makes `out/long_frames.npz` (35 MB, not stored), then `fig_long_qual.py` |
| Physical consistency table | as Table 1 and 2 | `paper_figures/consistency/phys_violations_v1.py` (see below) | – |

The figure scripts read the values in their `out/*.json` files and the sealed readings under `ptc_cloth/analysis/`; they do not recompute evaluations. `paper_figures/main/*.py` import the drawing code of `paper_figures/mid4/`.

## Exact commands for Tables 2 and 3 and the consistency table

### Table 2 (Amount retention, `tab:water_sand`) and the physical consistency table (`tab:consistency`)

Run every command from `$DINO_WORK`. Paths are in this repository: `ptc_cloth/work/results/...` is copied to `$DINO_WORK/results/...`, `ptc_cloth/analysis/...` is `$DINO_WORK/results/lab/analysis/...`, and `paper_figures/...` holds the extra scripts and values. Environment variables for the training and eval chains (`PO_*`, `FT_REPO_CLOTH`, `LP_ROOT`, `TORCH_HOME`) are explained in each README named in the cell.

| Item | Training command | Evaluation / number command | Where the value is read |
|---|---|---|---|
| Pour Water, DINO-WM (teacher-forced), R̄ 0.094 | `python train.py` in `thread0-clothsize` with the resolved config `paper_figures/table2/train_pw_h1f5_hydra.yaml` (October run `train_pw_h1f5`, env `acwm_pour_water`, loader `datasets/acwm_pour_water_dset.py`, epoch 6 checkpoint used) | `CUDA_VISIBLE_DEVICES=0 bash results/ptc_other/run_po_pour_eval.sh 0` (README `results/ptc_other/README_po_pour_eval.md`), then `python results/lab/analysis/ptc_other_datasets/po_read_v5.py runs/ptc_other OUT` | `ptc_cloth/analysis/ptc_other_datasets/po_read_20261209T015658Z.json`, note `reading_pour.md` (high-water row) |
| Pour Water, Ours (autoregressive), R̄ 0.055 | `CUDA_VISIBLE_DEVICES=0 bash results/ptc_other/run_po_pour.sh 0` (README `results/ptc_other/README_po_pour.md`) | same eval and reader as the row above | same json, `reading_pour.md` |
| Pour Water early fill (DINO-WM 0.546, Ours 0.011, Real 0.007) | as the two rows above | `CUDA_VISIBLE_DEVICES= envs/dino_wm/bin/python -B paper_figures/early_fill/po_pour_early_fill.py --eval_dir runs/ptc_other/pour/eval --out paper_figures/early_fill/out` | `paper_figures/early_fill/out/early_fill_values.json`, `early_fill_tables.md` |
| Push Sand one amount (DINO-WM 0.539, Ours 0.641; two seeds) | `bash results/sand_sim/run_sand_train_v2.sh single prep`, then `CUDA_VISIBLE_DEVICES=0 bash results/sand_sim/run_sand_train_v2.sh single ptc <seed>` and `... single dino <seed>` for seeds 0, 1 | `for s in prep encdec rows tokens report; do CUDA_VISIBLE_DEVICES=0 bash results/multi_amount/run_ma_eval_v7.sh $s <seed>; done`, then `python results/multi_amount/ma_report_seeds.py --env sand --seed0 runs/multi_amount/sand --seed1 runs/multi_amount/sand/seed1 --out runs/multi_amount/sand/report_seeds`, then `python results/lab/analysis/multi_amount/ma_read_v6.py --seed0 runs/multi_amount/sand --seed1 runs/multi_amount/sand/seed1 --env sand` | `paper_figures/table2/ma_read_v6_sand_s1_20261209T113806Z.json`, note `paper_figures/table2/reading_sand_s1.md` (2.0×, W1, seed mean) |
| Push Sand three amounts (DINO-WM 0.841, Ours 0.909; two seeds) | `bash results/sand_sim/run_sand_train_v2.sh multi prep`, then `... multi ptc <seed>` and `... multi dino <seed>` for seeds 0, 1 | same as the row above | same json and note |
| Push Sand one amount, Ours (teacher-forced) 0.788 (seed 0) | `CUDA_VISIBLE_DEVICES=0 bash results/sand_sim/run_sand_train_tf_v2.sh single 0` (README `results/sand_sim/README_sand_train_tf_v2.md`) | eval rows as above, then `python results/multi_amount/ma_report_tf.py` (README `results/multi_amount/README_ma_report_tf.md`), then `python paper_figures/table2/ma_read_tf_v2.py runs/multi_amount/sand OUT` (sealed reader; options `--pair-move`, `--contact-json`, `--draws 10000`) | `paper_figures/table2/ma_read_tf_v2_sand_single_20261209T122847Z.json`, note `reading_tf_sand_single.md` |
| Copy of the last observed frame, 0.927 | none | computed by the sealed reader of the row above (frame 3 held fixed) | `paper_figures/table2/reading_tf_sand_single.md` ("copy R", 2.0× W1) |
| Physical consistency table (water, cloth 4.2×, 0.10×, 1.00×; all columns) | as Tables 1 and 2 | `PO_STUB_REAL_PY=envs/dino_wm/bin/python CUDA_VISIBLE_DEVICES= bash results/ptc_other/py_with_stubs.sh paper_figures/consistency/phys_violations_v1.py --threads 6` (README `paper_figures/consistency/README.md`; it reads the stored eval npz files) | `paper_figures/consistency/out/phys_violations_tables.md`, `out/phys_violations.json` |

### Table 3 (ablations at 4.2x, Cloth Size, u)

Run from `$DINO_WORK` with the repo's `ptc_cloth/work/results/` copied to `$DINO_WORK/results/`. Every u is the mean over seeds of the five checkpoints 53,014–61,170 at 4.2x, model steps 4–12. Evaluation runs only on an RTX 3090 Ti (the scripts check the card).

| Row (report) | Code row | Training | Evaluation | Number (reader) | Value read from (in repo) |
|---|---|---|---|---|---|
| visual latent q only, autoregressive (0.221) | E3, seeds 0–2 | `bash results/ptc_mech/run_pm_e3.sh <S>` | `bash results/ptc_mech/run_pm_eval_v5.sh eval E3 <S>` | `CUDA_VISIBLE_DEVICES= python -I paper_figures/ablation/pm_2x2_v1.py runs/ptc_mech <out.json> --eye results/lab/analysis/ptc_mechanism/eye_analyst.json` | `paper_figures/ablation/pm_2x2_v1_partial_20261209T134337Z.json` (`rows_64.2`), note `reading_2x2_partial.md` |
| visual latent q only, teacher-forced (0.190, 2 seeds) | R1b, seeds 0–1 | `bash results/ptc_mech/run_pm_r1.sh R1b <S>` | `bash results/ptc_mech/run_pm_eval_v5.sh eval R1b <S>` | same `pm_2x2_v1.py` run | same json |
| q and p, autoregressive = Ours (0.186) | C (PT-C), seeds 0–2 | seed 0: `bash results/cloth_mid4/run_m4_stage1.sh`; seeds 1, 2: `bash results/cloth_mid4/run_m4_c_seed.sh <S>` | `bash results/cloth_mid4/run_m4_f_eval.sh eval all` | same `pm_2x2_v1.py` run | same json |
| q and p, teacher-forced (0.100) | R1, seeds 0–2 | `bash results/ptc_mech/run_pm_r1.sh R1 <S>` | `bash results/ptc_mech/run_pm_eval_v5.sh eval R1 <S>` | same `pm_2x2_v1.py` run (R1 seeds also in `ptc_cloth/analysis/ptc_mechanism/pm_r1seeds_v2.py`) | same json |
| DINO-WM (teacher-forced) (0.296) | B (DINO-WM mid4), seeds 1–3 | `ptc_cloth/work/thread0-clothsize/repro/colab/predictor_multi.py` (batch 24, 61,875 steps, TF32 and bf16; see `README_ptc_cloth.md` and `ptc_cloth/README.md`) | stored file `runs/cloth_mid4/eval/dino_mid4.npz` (cloth mid4 design) | `CUDA_VISIBLE_DEVICES= python -I ptc_cloth/analysis/ptc_mechanism/pm_read_v31.py runs/ptc_mech <out.json> --eye results/lab/analysis/ptc_mechanism/eye_analyst.json` | `paper_figures/ablation/e6_values_4.2.json` (`B`) |
| + autoregressive training (0.310) | M, seeds 0–2 | `bash results/cloth_mid4/run_m4_m_seed_v2.sh checks`, then `... <S>` | `bash results/cloth_mid4/run_m4_f_eval.sh eval M0 M1 M2` | same `pm_read_v31.py` run | `e6_values_4.2.json` (`M`) |
| + residual output (0.233, 2 seeds) | E6, seeds 0–1 | `bash results/ptc_mech/run_pm_e6.sh <S>` | `bash results/ptc_mech/run_pm_eval_v5.sh eval E6 <S>` | same `pm_read_v31.py` run | `e6_values_4.2.json` (`E6`, `E6s1`), note `reading_e3e6_s1.md` |
| + patch-wise projection, without p (0.221) | E3 | as row 1 | as row 1 | as row 1 | as row 1 |
| + dynamics latent p = Ours (0.186) | C | as row 3 | as row 3 | as row 3 | as row 3 |

These commands were traced from the run scripts and their READMEs; they were not run again in a fresh environment for this release.

## Changes from the original setting

- DINO-WM (teacher-forced) follows DINO-WM's training setting (one-step teacher forcing, history 1, batch 24, dropout 0.1) on our data, with TF32 and bf16 autocast as in the original code.
- DINO-WM (autoregressive) and our model: tokens standardized with training statistics, 7-step self-fed loss, AdamW lr 5e-5 with cosine decay, batch 8, fp32, no dropout, 61,170 steps.
- Cloth Size is the ACWM-Phys Cloth Move scene rebuilt in PyFleX so that any cloth size can be generated; Push Sand is our own PyFleX scene.

## Notes

- In the copied text files the machine's working folder is written as `$DINO_WORK`. Because of this replacement some `SHA256SUMS` lists do not match the files; `ptc_cloth/changed_files_20261209.tsv` lists the changed files of `ptc_cloth/`.
- Licenses of the data and code sources: `ptc_cloth/SOURCES_20261209.md`, `ptc_cloth/LICENSES/`, `LICENSE`.

## Citation

```bibtex
@misc{oh2026phdwm,
  title={PhD-WM: Patch-level phase-space Dynamics World Model},
  author={Oh, Hanbin and Kim, Jaekyung and Lee, Guebeen},
  year={2026},
  url={https://jongmin-s-multicore.github.io/PhD-WM/}
}
```

## License

See `LICENSE` (DINO-WM code), `ptc_cloth/LICENSES/` and `ptc_cloth/SOURCES_20261209.md` (data and code sources). The LDR rows are under the Adobe Research License (noncommercial research use only).
