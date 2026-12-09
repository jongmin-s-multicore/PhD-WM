"""Appendix figure: decoded long rollouts at k = 9, 25, 50 for 1.00x and 4.2x (episode 0).
Frames from out/long_frames.npz (long_frames.py); seeds B s2, C s1, M s1 as in the long-rollout videos."""
import os
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, os.path.join(os.environ.get("DINO_WORK", "."), "results/paper_figures/mid4"))
import figcommon  # noqa: F401,E402  (rcParams)
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
z = np.load(HERE / "out" / "long_frames.npz")
C4, W = 4, 224
ROWS = [("Real", 0), ("DINO-WM\n(teacher-forced)", 1), ("DINO-WM\n(autoregressive)", 3), ("Ours\n(autoregressive)", 2)]
COLS = [("1.00\\times", "ind"), ("4.2\\times", "a420")]
KS = (9, 25, 50)

fig, ax = plt.subplots(len(ROWS), 6, figsize=(6.9, 4.25), gridspec_kw=dict(wspace=0.02, hspace=0.03))
for ci, (lab, size) in enumerate(COLS):
    fr = z[f"{size}_episode_00000_Bs2_Cs1_Ms1"]
    for ki, k in enumerate(KS):
        c = 3 * ci + ki
        for ri, (name, p) in enumerate(ROWS):
            a = ax[ri, c]
            a.imshow(fr[C4 - 1 + k][:, p * W:(p + 1) * W])
            a.set_xticks([]); a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(False)
            if c == 0:
                a.set_ylabel(name, fontsize=7)
            if ri == 0:
                a.set_title(f"${lab}$, $k = {k}$", fontsize=7, pad=2)
fig.savefig(HERE / "out" / "fig_long_qual.pdf", bbox_inches="tight", pad_inches=0.01)
fig.savefig(HERE / "out" / "fig_long_qual.png", bbox_inches="tight", pad_inches=0.01, dpi=200)
print("ok")
