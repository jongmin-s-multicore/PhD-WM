# ablations: where the gain comes from (report Table 3)

| Folder | Content |
|---|---|
| `ptc_mech/` | ablation models and their evaluation: without p (`pm_e3.py`), residual output only (`pm_e6.py`), q only with teacher forcing (R1b) and Ours (teacher-forced) (R1, `pm_r1.py`; also Table 1). Other files are mechanism tests that are not in the report (locality, velocity dependence, latent forces) |
| `ptc_split/` | the same predictor trained with teacher forcing vs. rollout training (`rs_models.py`, `rs_train.py`) |
