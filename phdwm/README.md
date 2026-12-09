# phdwm: the PhD-WM model

| File | Content |
|---|---|
| `predictor.py` | the predictor under its report names (`build_phdwm`, `PhaseSpacePredictor`); re-exports the code below |
| `loss.py` | the autoregressive rollout loss in (q, p) (`rollout_loss`, `momentum_targets`) |
| `core/lc6p_models.py` | implementation of the predictor (`FreePredictor`, arm C). The `lc6p_` prefix comes from the experiment in which the model was first trained (LC6-patch); the scripts find this folder as `$DINO_WORK/results/phdwm` |
| `core/lc6p_train.py` | training loop: token standardization, AdamW with cosine decay, batch 8, fp32 |
| `core/lc6p_stats.py`, `lc6p_decoder.py` | token statistics; the shared image decoder used to count pixels |
| `lehami_phyworld/lh_common.py` | implementation of the rollout loss and the Savitzky-Golay derivative |

Quick check (CPU): `python -c "from phdwm.predictor import build_phdwm; print(build_phdwm(0))"` from the repository root (needs the packages of `environment.yaml`).
Training for the report is started by `experiments/cloth_mid4/m4_train.py` (Cloth Size) and the training scripts of the other experiments.
