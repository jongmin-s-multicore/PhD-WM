"""Paper Figure 5, version 2: the same 4.2x out-of-range cloth rollout frames as fig5_cloth42_qual.py (v1, passed, not changed), with new column names
(Lab and Paper 2026-12-09 ~11:55Z; Coder0). Only the names change; no value and no pixel changes.

  v1 name   -> v2 column head
  GT        -> GT
  DINO-WM   -> DINO-WM
  M         -> DINO-WM, rollout-trained
  PT-C      -> Ours
  R-TF      -> Ours, teacher-forced

The frames are loaded and checked by v1's load_and_decode_episode (imported, unchanged): same stored tokens, same decoder, same sha256 pins, same
checks. The figure is drawn with the same axes, layout, colours and 300 dpi as v1's wide3x5; the heads of the last three columns have two lines.
The saved image keeps v1's left, right and bottom edges and moves only the top edge up by a whole number of pixels, so every pixel below the first row's top
edge is bit-equal to v1's image (tests/test_fig5_cloth42_qual_v2.py checks this against the stored v1 PNG).
Only the wide3x5 layout (3 rows x 5 columns) is made. Output is never overwritten.
usage: CUDA_VISIBLE_DEVICES= envs/dino_wm/bin/python -B results/paper_figures/20261209_verified/fig5_cloth42_qual/fig5_cloth42_qual_v2.py --out <stem>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VERIFIED_DIR = HERE.parent
ROOT = Path(os.environ.get("DINO_WORK") or VERIFIED_DIR.parents[2])


def _ensure_startup_ld() -> None:
    """Same as v1: ld.so must see ~/.mujoco/mujoco210/bin at process start so prebuilt mujoco_py loads without compiling."""
    mj_bin = str(Path.home() / ".mujoco" / "mujoco210" / "bin")
    ld_parts = [x for x in os.environ.get("LD_LIBRARY_PATH", "").split(":") if x]
    if os.environ.get("_FIG5_LD_READY") == "1" or not Path(mj_bin).is_dir() or mj_bin in ld_parts:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
        return
    env = dict(os.environ)
    env["_FIG5_LD_READY"] = "1"
    env.setdefault("CUDA_VISIBLE_DEVICES", "")
    env.setdefault("D4RL_SUPPRESS_IMPORT_ERROR", "1")
    extra = [mj_bin, "/usr/lib/nvidia", str(ROOT / "PyFleX" / "external" / "SDL2-2.0.4" / "lib" / "x64")]
    merged = [p for p in extra if Path(p).is_dir() and p not in ld_parts] + ld_parts
    env["LD_LIBRARY_PATH"] = ":".join(merged)
    py_flags = ["-B"] if sys.dont_write_bytecode else []
    os.execvpe(sys.executable, [sys.executable, *py_flags, str(Path(__file__).resolve()), *sys.argv[1:]], env)


if __name__ == "__main__":
    _ensure_startup_ld()
for _p in (str(HERE), str(VERIFIED_DIR), str(ROOT / "results" / "video_tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fig5_cloth42_qual as V1  # noqa: E402  (passed, unchanged)
import figcommon as F  # noqa: E402  (passed, unchanged)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

STEPS = V1.STEPS
METHOD_SPECS = V1.METHOD_SPECS
# internal key (v1) -> column head drawn in v2; "\n" only wraps the long heads
DISPLAY = {
    "GT": "GT",
    "DINO-WM": "DINO-WM",
    "M": "DINO-WM,\nrollout-trained",
    "PT-C": "Ours",
    "R-TF": "Ours,\nteacher-forced",
}
DISPLAY_FLAT = {k: v.replace("\n", " ") for k, v in DISPLAY.items()}
PAD_INCHES = 0.03
DPI = 300


def draw_figure(frames_by_method: dict, orientation: str = "wide3x5", display: dict | None = None):
    """v1's draw_figure with the head text replaced by display[name]; geometry, colours and sizes are v1's."""
    disp = DISPLAY if display is None else display
    if orientation != "wide3x5":
        raise SystemExit(f"Unknown --orientation {orientation}")
    n_rows, n_cols = len(STEPS), len(METHOD_SPECS)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.40, 3.25), gridspec_kw={"wspace": 0.025, "hspace": 0.025})
    for r_idx, step_t in enumerate(STEPS):
        k_roll = step_t - 3
        for c_idx, (m_name, col_hex, mk, filled) in enumerate(METHOD_SPECS):
            ax = axes[r_idx, c_idx]
            ax.imshow(frames_by_method[m_name][step_t], interpolation="nearest", aspect="equal")
            V1._style_tile_ax(ax)
            if r_idx == 0:
                ax.spines["top"].set_edgecolor(col_hex)
                ax.spines["top"].set_linewidth(1.35)
                ax.set_title(disp[m_name], fontsize=7.5, pad=3.5, color="#111111", linespacing=1.05)
            if c_idx == 0:
                ax.text(-0.06, 0.5, f"Step {step_t}\n($k={k_roll}$)", transform=ax.transAxes, ha="right", va="center",
                        fontsize=7.2, color="#111111", clip_on=False)
    return fig


def _tight_inches(fig) -> Bbox:
    fig.set_dpi(DPI)  # savefig measures the text at its own dpi; measure the same way
    fig.canvas.draw()
    return fig.get_tightbbox(fig.canvas.get_renderer()).padded(PAD_INCHES)


def save_with_v1_edges(fig, ref_fig, out_stem, record: dict) -> dict:
    """Save png/pdf/json. Left, right and bottom edges are v1's; the top edge is v1's moved up by whole pixels (as many as the taller heads need)."""
    bb1, bb2 = _tight_inches(ref_fig), _tight_inches(fig)
    if bb2.x0 < bb1.x0 - 1e-9 or bb2.x1 > bb1.x1 + 1e-9 or bb2.y0 < bb1.y0 - 1e-9:
        raise SystemExit(f"v2 heads reach outside v1's left/right/bottom edge: v1 {bb1.bounds}, v2 {bb2.bounds}")
    n_px = max(0, int(np.ceil((bb2.y1 - bb1.y1) * DPI - 1e-9)))
    bbox = Bbox([[bb1.x0, bb1.y0], [bb1.x1, bb1.y1 + n_px / DPI]])
    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    png, pdf, js = (F.fresh(out_stem.with_suffix(x)) for x in (".png", ".pdf", ".json"))
    fig.savefig(png, bbox_inches=bbox, pad_inches=0.0, dpi=DPI)
    fig.savefig(pdf, bbox_inches=bbox, pad_inches=0.0)
    plt.close(fig)
    plt.close(ref_fig)
    rec = dict(record, extra_top_px=n_px, made_utc=F.utc(), png=str(png), pdf=str(pdf))
    js.write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {png}, {pdf}, {js}", flush=True)
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    ap.add_argument("--out", default=str(HERE / "out" / "fig5_cloth42_qual_v2"))
    ap.add_argument("--seed", type=int, default=1, choices=(0, 1))
    ap.add_argument("--dino_seed", type=int, default=None)
    ap.add_argument("--row", type=int, default=0, choices=(0, 50))
    ap.add_argument("--orientation", default="wide3x5", choices=("wide3x5",))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tamper_check_sha8", default="")
    a = ap.parse_args(argv)

    if a.tamper_check_sha8:
        V1.check_sha8(ROOT / "runs" / "cloth_mid4" / "eval" / "dino_mid4.npz", a.tamper_check_sha8)

    res = V1.load_and_decode_episode(seed=a.seed, dino_seed=a.dino_seed, row=a.row, threads=a.threads)
    fig = draw_figure(res["frames"], orientation=a.orientation)
    ref_fig = V1.draw_figure(res["frames"], orientation=a.orientation)  # v1's own figure: only for its saved edges
    rec = {
        "figure": "fig5_cloth42_qual_v2",
        "orientation": a.orientation,
        "methods_order": [m[0] for m in METHOD_SPECS],
        "column_heads": [DISPLAY_FLAT[m[0]] for m in METHOD_SPECS],
        "v1_script": "results/paper_figures/20261209_verified/fig5_cloth42_qual/fig5_cloth42_qual.py",
        "v1_script_sha256": F.sha256(V1.__file__),
        "script_rel": str(Path(__file__).resolve().relative_to(ROOT)),
        "script_sha256": F.sha256(__file__),
        "figcommon_sha256": F.sha256(F.__file__),
        "provenance": res["provenance"],
    }
    save_with_v1_edges(fig, ref_fig, a.out, rec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
