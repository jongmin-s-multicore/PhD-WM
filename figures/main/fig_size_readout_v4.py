"""Figure 3 v4: same data and drawing as results/paper_figures/mid4/fig_size_readout_v3.py; only the legend names change.
Names follow one pattern, model (training procedure):
  DINO-WM -> "DINO-WM (teacher-forced)", M -> "DINO-WM (rollout-trained)", PT-C -> "Ours (rollout-trained)", R-TF -> "Ours (teacher-forced)".
The v3 script and its outputs are not changed.
usage: CUDA_VISIBLE_DEVICES= envs/dino_wm/bin/python -B results/paper-phase-space-wm/output/figures/fig_size_readout_v4.py \
         --out results/paper-phase-space-wm/output/figures/out/fig_size_readout_v4
"""
import sys
from pathlib import Path

MID4 = Path(__file__).resolve().parents[3] / "paper_figures" / "mid4"
sys.path.insert(0, str(MID4))
import figcommon as F  # noqa: E402
import r1row_v3 as R1  # noqa: E402
import fig_size_readout_v3 as V3  # noqa: E402

V3.NAMES = {"M": "DINO-WM (rollout-trained)", "C": "Ours (rollout-trained)"}
R1.LABEL = "Ours (teacher-forced)"
F.ROWS["B"]["name"] = "DINO-WM (teacher-forced)"

if __name__ == "__main__":
    sys.exit(V3.main())
