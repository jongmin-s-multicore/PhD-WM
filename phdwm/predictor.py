"""PhD-WM predictor: the model of the report, under its report names.

This file only re-exports the code that produced every result of the report. The implementation is
`core/lc6p_models.py` (the lc6p_ prefix and the working-folder name results/phdwm come from the
experiment in which this model was first trained: arm C, "PT-C", of the LC6-patch comparison). Nothing is re-implemented here.

    state of patch i   q_i = standardized frozen DINOv2 ViT-S/14 patch token (384),
                       p_i = its temporal derivative (Savitzky-Golay, see loss.py)
    one step           [q_i, p_i, e(u)] -> Linear(778, 394) -> shared ViT core over the 196 patches
                       -> Linear(394, 768) -> (dq_i, dp_i);  q_i' = q_i + dq_i,  p_i' = p_i + dp_i
    core               DINO-WM's ViTPredictor (depth 6, 16 heads, dim 394), from dino_wm/models/vit.py
    action encoder     DINO-WM's ProprioceptiveEmbedding (30 -> 10)

Example (CPU):
    from phdwm.predictor import build_phdwm
    model = build_phdwm(seed=0)          # TokenModel with the PhD-WM predictor
    model.predictor                      # PhaseSpacePredictor (FreePredictor)
"""
import os
import sys
from pathlib import Path

_PHDWM = Path(__file__).resolve().parent
_REPO = _PHDWM.parent
os.environ.setdefault("LC6P_REPO", str(_REPO / "dino_wm"))  # DINO-WM models/vit.py and models/proprio.py
if str(_PHDWM) not in sys.path:
    sys.path.insert(0, str(_PHDWM))

from core.lc6p_models import FreePredictor as PhaseSpacePredictor  # noqa: E402
from core.lc6p_models import TokenModel, make_core, make_action_embed  # noqa: E402,F401

NUM_PATCHES = 196  # 14 x 14 DINOv2 patches of a 224 x 224 frame


def build_phdwm(seed=0, num_patches=NUM_PATCHES):
    """The model trained for the report (arm "C" of lc6p_models.TokenModel)."""
    return TokenModel(num_patches, "C", seed)
