"""Figure (4.2x cloth rollouts) v3: same frames and drawing as
results/paper_figures/20261209_verified/fig5_cloth42_qual/fig5_cloth42_qual_v2.py; only the column heads change to
model (training procedure): DINO-WM (teacher-forced), DINO-WM (autoregressive), Ours (autoregressive), Ours (teacher-forced).
The v2 script and its outputs are not changed.
usage: CUDA_VISIBLE_DEVICES= LD_LIBRARY_PATH=$HOME/.mujoco/mujoco210/bin:/usr/lib/nvidia _FIG5_LD_READY=1 \
  envs/dino_wm/bin/python -B results/paper-phase-space-wm/output/figures/fig5_cloth42_qual_v3.py --out <stem>
"""
import sys
from pathlib import Path

FIG5 = Path(__file__).resolve().parents[3] / "paper_figures" / "20261209_verified" / "fig5_cloth42_qual"
sys.path.insert(0, str(FIG5))
import fig5_cloth42_qual_v2 as V2  # noqa: E402

V2.DISPLAY = {"GT": "GT", "DINO-WM": "DINO-WM\n(teacher-forced)", "M": "DINO-WM\n(autoregressive)",
              "PT-C": "Ours\n(autoregressive)", "R-TF": "Ours\n(teacher-forced)"}
V2.DISPLAY_FLAT = {k: v.replace("\n", " ") for k, v in V2.DISPLAY.items()}

if __name__ == "__main__":
    sys.exit(V2.main())
