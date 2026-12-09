# phdwm: code of our model and experiments

One folder per experiment. The method itself is in `lc6_patch/` and `lehami_phyworld/lh_common.py`; the other folders generate data, train the compared models, evaluate them and read the numbers. Each folder has its own README with the commands. The scripts expect this folder at `$DINO_WORK/results/` (see the main README, "Paths").

## Used in the report

| Folder | Content | Report |
|---|---|---|
| `lc6_patch/` | **Our model.** `lc6p_models.py`: predictor with per-patch state (q, p) and residual update (`FreePredictor`); `lc6p_train.py`: training loop and token standardization; shared image decoder (`run_stage0.sh`) | method, all tables |
| `lehami_phyworld/` | `lh_common.py`: autoregressive rollout loss (`lehami_loss`) and the Savitzky–Golay derivative that gives p (`sg_momentum`) | method |
| `cloth_mid4/` | Cloth Size: data preparation, training of Ours (autoregressive) and DINO-WM (autoregressive) on four sizes, evaluation and u | Table 1, size figures |
| `ptc_mech/` | ablations (without p, residual output, q only) and Ours (teacher-forced), their evaluation | Tables 1 and 3 |
| `ptc_split/` | teacher-forced vs. rollout training of the same predictor | Table 3 |
| `ptc_other/` | Pour Water: training, evaluation, early fill | Table 2, early-fill figure |
| `sand_sim/`, `water_sim/` | Push Sand and water scenes generated in PyFleX, training | Table 2 |
| `multi_amount/` | evaluation over one and three training amounts, seed reports | Table 2 |
| `pusht_planning_ptc/` | PushT training and MPC-CEM planning | Table 4, PushT figure |
| `long_rollout/` | 50-step evaluation data and rollouts | appendix |
| `video_tools/` | rollout videos | project page |

## Other experiments of the project (not in the report tables)

| Folder | Content |
|---|---|
| `cloth_mid2/` | training on two cloth sizes |
| `lehami_cloth/`, `lehami_diss/`, `lehami_lcfs/` | LeHami on the same tokens (did not fit the in-distribution sizes; mentioned in the report) |
| `ldr_dinov2/` | LDR-style integrator on the same tokens (mentioned in the report) |
| `c4_manifold/` | token manifold analysis |
| `lab/` | size-law and fixed-token tests |
| `rollout_quality/`, `size_dynamics/` | rollout quality and size dynamics measurements |
| `phyworld/`, `uwm_jepa_phyworld/` | PhyWorld parabola experiments |
| `colab_seeds/` | Colab seed runs |
