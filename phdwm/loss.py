"""PhD-WM training loss: autoregressive rollout in (q, p), under its report names.

Re-exports `lehami_phyworld/lh_common.py`, the code used for every training run of the report:
    rollout_loss       = lh_common.lehami_loss: anchor at model frame 3 (q from the tokens, p from the causal
                         Savitzky-Golay derivative), then the predictor is fed its own outputs for T - 6 steps
                         (7 steps with 13-frame clips); MSE to the real q and to the centred SG derivative p.
                         Our model passes a zero SIGReg term (lc6_patch/lc6p_train.zero_sigreg).
    momentum_targets   = lh_common.sg_momentum: the p targets and the anchor p (float32).
The Savitzky-Golay stencils come from LeHami (github.com/rominay/LeHami at f90a3b1, `lehami.derivative`);
clone it to $LH_ROOT/lehami (see the main README, "Paths").
"""
import os
import sys
from pathlib import Path

_PHDWM = Path(__file__).resolve().parent
os.environ.setdefault("LH_ROOT", os.environ.get("DINO_WORK", str(_PHDWM.parent)))
if str(_PHDWM) not in sys.path:
    sys.path.insert(0, str(_PHDWM))

from lehami_phyworld.lh_common import lehami_loss as rollout_loss  # noqa: E402,F401
from lehami_phyworld.lh_common import sg_momentum as momentum_targets  # noqa: E402,F401
