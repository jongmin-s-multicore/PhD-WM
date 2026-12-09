"""u(k) figure v4: same data and drawing as results/paper_figures/mid4/fig_u_k_v3.py; only the legend names change to
DINO-WM (teacher-forced), DINO-WM (autoregressive), Ours (autoregressive), Ours (teacher-forced). v3 is not changed.
usage: CUDA_VISIBLE_DEVICES= envs/dino_wm/bin/python -B results/paper-phase-space-wm/output/figures/fig_u_k_v4.py --out <stem>
"""
import sys
from pathlib import Path

MID4 = Path(__file__).resolve().parents[3] / "paper_figures" / "mid4"
sys.path.insert(0, str(MID4))
import figcommon as F  # noqa: E402
import r1row_v3 as R1  # noqa: E402
import fig_u_k_v3 as V3  # noqa: E402

V3.NAMES = {"M": "DINO-WM (autoregressive)", "C": "Ours (autoregressive)"}
R1.LABEL = "Ours (teacher-forced)"
F.ROWS["B"]["name"] = "DINO-WM (teacher-forced)"

if __name__ == "__main__":
    sys.exit(V3.main())
