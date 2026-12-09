# PhD-WM: Patch-level phase-space Dynamics World Model

Team 06, Task ID T12 (CSE 59358-01 3D Machine Intelligence, Fall 2026).
Hanbin Oh, Jaekyung Kim, Guebeen Lee. School of Computer Science and Engineering, Chung-Ang University.

- Report (PDF): https://github.com/jongmin-s-multicore/paper/blob/main/main.pdf
- Project page: https://jongmin-s-multicore.github.io/PhD-WM/ (source on the `pages` branch)
- Checkpoints and evaluation outputs: https://huggingface.co/hanbin5/ptc-cloth
- Training data: https://huggingface.co/datasets/hanbin5/cloth-sim, evaluation sets: https://huggingface.co/datasets/hanbin5/cloth-sim-eval, DINO-WM cloth checkpoints: https://huggingface.co/hanbin5/dino-wm-cloth-size

In the code and in the result documents our model is called **PT-C**. The report uses these names:

| Report | Code and documents |
|---|---|
| DINO-WM (teacher-forced) | DINO-WM mid4 base, row B (`work/thread0-clothsize`, `predictor_multi.py`) |
| DINO-WM (autoregressive) | row M (`cloth_mid4/m4_mmodel_v2.py`, `m4_mtrain_v2.py`) |
| Ours (autoregressive) | PT-C, row C (`cloth_mid4/m4_train_v2.py`, model in `lc6_patch/lc6p_models.py`) |
| Ours (teacher-forced) | R-TF / R1 (`ptc_split/rs_models.py`, `rs_train.py`; `ptc_mech/`) |

## What is in this repository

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
| Table 3 (ablations) | `ptc_mech/` (`pm_e3.py`: without p; residual and projection rows), `ptc_split/` (teacher forcing) | `ptc_cloth/docs/20261208_ptc_mechanism/`, `20261208_ptc_pview/`, `analysis/ptc_mechanism/` | – |
| Table 4 (PushT planning), PushT figure | `pusht_planning_ptc/` | `pusht_planning_ptc/` (MPC-CEM, 300 samples, top 30, 30 steps) | `paper_figures/pusht/fig_pusht_planning_v3.py` |
| u(k) over 9 steps | as Table 1 | as Table 1 | `paper_figures/main/fig_u_k_v4.py --out <stem>` |
| u(k) over 50 steps, decoded long rollouts | as Table 1 | `long_rollout/run_gen_long.sh`, `run_lr_eval.sh`, `run_lr_eval_r1_v2.sh` | `paper_figures/main/fig_u_k_long_v2.py`; `long_frames.py` makes `out/long_frames.npz` (35 MB, not stored), then `fig_long_qual.py` |
| Physical consistency table | as Table 1 and 2 | `ptc_cloth/analysis/ptc_other_datasets/`, `analysis/multi_amount/` | – |

The figure scripts read the values in their `out/*.json` files and the sealed readings under `ptc_cloth/analysis/`; they do not recompute evaluations. `paper_figures/main/*.py` import the drawing code of `paper_figures/mid4/`.

## Changes from the original setting

- DINO-WM (teacher-forced) follows DINO-WM's training setting (one-step teacher forcing, history 1, batch 24, dropout 0.1) on our data, with TF32 and bf16 autocast as in the original code.
- DINO-WM (autoregressive) and our model: tokens standardized with training statistics, 7-step self-fed loss, AdamW lr 5e-5 with cosine decay, batch 8, fp32, no dropout, 61,170 steps.
- Cloth Size is the ACWM-Phys Cloth Move scene rebuilt in PyFleX so that any cloth size can be generated; Push Sand is our own PyFleX scene.

## Notes

- In the copied text files the machine's working folder is written as `$DINO_WORK`. Because of this replacement some `SHA256SUMS` lists do not match the files; `ptc_cloth/changed_files_20261209.tsv` lists the changed files of `ptc_cloth/`.
- Licenses of the data and code sources: `ptc_cloth/SOURCES_20261209.md`, `ptc_cloth/LICENSES/`, `LICENSE`.
