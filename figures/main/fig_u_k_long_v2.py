"""Long u(k) figure v2: same data and drawing as results/paper_figures/mid4/fig_u_k_long.py; only the legend names change to
DINO-WM (teacher-forced), DINO-WM (autoregressive), Ours (autoregressive). The original script and its outputs are not changed.
usage: CUDA_VISIBLE_DEVICES= envs/dino_wm/bin/python -B results/paper-phase-space-wm/output/figures/fig_u_k_long_v2.py --out <stem>
"""
import sys
from pathlib import Path

MID4 = Path(__file__).resolve().parents[3] / "paper_figures" / "mid4"
sys.path.insert(0, str(MID4))
import figcommon as F  # noqa: E402
import fig_u_k_long as L  # noqa: E402

F.ROWS["B"]["name"] = "DINO-WM (teacher-forced)"
F.ROWS["M"]["name"] = "DINO-WM (autoregressive)"
F.ROWS["C"]["name"] = "Ours (autoregressive)"

if __name__ == "__main__":
    sys.exit(L.main())
