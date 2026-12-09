"""Frames of the long rollout videos without labels, for the appendix figure.

Runs experiments/long_rollout/lr_eval.py video unchanged (same seeds B s2, C s1, M s1, same decoders and
episodes), with the label boxes turned off, and saves the raw frames to out/long_frames.npz.
CPU only. Check: outside the label boxes the frames equal the published PNGs (runs/long_rollout/videos/png).
"""
import os, sys, tempfile
from pathlib import Path
import numpy as np

ROOT = Path("$DINO_WORK")
sys.path.insert(0, str(ROOT / "experiments" / "long_rollout"))
sys.path.insert(0, str(ROOT / "experiments" / "video_tools"))
import lr_eval as LE  # noqa: E402

FR = {}
def _keep(frames, path, repeat=1):
    if "half_speed" not in path:
        FR[Path(path).stem] = np.stack(frames)
_setup = LE.env_setup
def env_setup():  # the swap must come first; patch the video helpers after it
    r = _setup()
    import vt_cloth as VT
    VT.MV.label_box = lambda img, lines: np.asarray(img)
    VT.MV.write_mp4 = _keep
    VT.vt_png.save_png = lambda img, path: True
    VT.vt_png.sha256 = lambda path: ""
    return r
LE.env_setup = env_setup

out = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR_OUT", "/tmp")))
LE.cmd_video(type("A", (), {"out": str(out), "threads": 6})())
dst = Path(__file__).resolve().parent / "out" / "long_frames.npz"
np.savez_compressed(dst, **FR)
print("wrote", dst, {k: v.shape for k, v in FR.items()})
