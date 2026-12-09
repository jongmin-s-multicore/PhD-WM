"""Shared paper-figure style and I/O helpers for verified 2026-12-09 results (Lab and Paper 2026-12-09; Coder1).
Matches results/paper_figures/mid4/figcommon.py: Computer Modern (cmr10 + mathtext cm, no LaTeX install), muted palette,
framed axes with inward ticks on all four sides, small labels, no titles or explanation sentences inside plots.
cmr10 lacks en-dash and arrow glyphs: use math minus ($-$) or plain hyphen (-)."""
import hashlib
import json
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("DINO_WORK") or HERE.parents[2])

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["cmr10"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False,
    "font.size": 8,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.linewidth": 0.6,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "xtick.top": True,
    "ytick.right": True,
    "legend.frameon": False,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
})

# Muted paper palette matching mid4/figcommon.py
PALETTE = {
    "real": "#111111",
    "dinowm": "#7a7a7a",
    "ptc": "#1f6f78",
    "orange": "#b8722c",
    "plum": "#7b3f61",
    "olive": "#4b5d2a",
    "slate": "#3d4f7c",
    "band": "#e8e8e8",
    "light_grid": "#cccccc",
}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_sealed(path, expected_sha8):
    p = Path(path)
    s = sha256(p)
    if not s.startswith(expected_sha8):
        raise SystemExit(f"{p}: sha256 {s[:8]} != expected {expected_sha8}")
    return json.load(open(p)), {"path": str(p), "sha256": s}


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def fresh(p):
    p = Path(p)
    if p.exists():
        raise SystemExit(f"{p} exists: never overwritten (pass a fresh --out)")
    return p


def save_figure(fig, out_stem, record):
    """Write <stem>.png, <stem>.pdf, and <stem>.json (plotted values + sealed source sha256). Never overwrites."""
    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    png, pdf, js = (fresh(out_stem.with_suffix(x)) for x in (".png", ".pdf", ".json"))
    fig.savefig(png, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    rec = dict(record, made_utc=utc(), png=str(png), pdf=str(pdf))
    js.write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {png}, {pdf}, {js}", flush=True)
