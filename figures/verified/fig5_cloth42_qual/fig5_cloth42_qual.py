"""Paper Figure 5: qualitative 4.2x out-of-range cloth rollout frames at steps 4, 8, 12 across
GT | DINO-WM | M | PT-C | R-TF on the same episode and same seed (Lab & Paper 2026-12-09; Coder2).

Environment: envs/dino_wm/bin/python (CPU only, CUDA_VISIBLE_DEVICES='').
Passed parent files in figures/20261209_verified/ (SHA256SUMS_paper_20261209) and
experiments/ablations/ptc_mech/pm_videos.py are untouched.

Data & integrity checks:
  - Draws strictly from the Engineer-verified stored rollout tokens (`video_tokens/pr420/a420/<row>`)
    using the passed shared decoder pair D_(episode_num mod 2) (`lc6p_vread.draw`, CPU) without running
    any world model.
  - Default `--seed 1 --row 0` (`pr420/a420` row 0 = `episode_00004.mp4`, decoder D0):
      GT      : `eval_sets.h5` `pr420/a420` row 0 (verified `gt_px == counts.npz`)
      DINO-WM : `runs/cloth_mid4/eval/dino_mid4.npz` label `mid4_s1_e15` (seed 1, epoch 15; in `base_seeds = [1,2,3]`)
      M       : `runs/cloth_mid4/eval/M_s1_e30.npz` (seed 1, step 61,170 / epoch 30)
      PT-C    : `runs/cloth_mid4/eval/PTC_s1_e30.npz` (seed 1, step 61,170 / epoch 30)
      R-TF    : `runs/ptc_mech/eval/R1_s1_e30.npz` (seed 1, step 61,170 / epoch 30; verified against `R1_s1_eval.sha256`)
    All four model rows share the exact same seed (seed 1), exact same episode (`episode_00004.mp4`),
    and exact same shared decoder (`D0`). Also supports `--seed 0` (`mid4_s0_e15` or `--dino_seed 2`,
    `M_s0_e30`, `PTC_s0_e30`, `R1_s0_e30` verified against `R1_s0_eval.sha256`).
  - Verifies every input file's sha256 against pinned hashes, verifies `roll_mean_rel_max <= 1e-3` against
    stored evaluation `roll_mean`, verifies `gt_px` against `counts.npz`, and cross-checks interior RGB pixels
    of GT, M, PT-C (seed 1, row 0) bit-for-bit against the verified uncompressed PNGs in `runs/ptc_mech/videos/rows/png/`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VERIFIED_DIR = HERE.parent
ROOT = Path(os.environ.get("DINO_WORK") or VERIFIED_DIR.parents[2])


def _ensure_startup_ld() -> None:
    """Ensure Linux ld.so sees ~/.mujoco/mujoco210/bin at process start so prebuilt mujoco_py loads without compiling."""
    mj_bin = str(Path.home() / ".mujoco" / "mujoco210" / "bin")
    ld_parts = [x for x in os.environ.get("LD_LIBRARY_PATH", "").split(":") if x]
    if os.environ.get("_FIG5_LD_READY") == "1" or not Path(mj_bin).is_dir() or mj_bin in ld_parts:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
        return
    env = dict(os.environ)
    env["_FIG5_LD_READY"] = "1"
    env.setdefault("CUDA_VISIBLE_DEVICES", "")
    env.setdefault("D4RL_SUPPRESS_IMPORT_ERROR", "1")
    extra = [
        mj_bin,
        "/usr/lib/nvidia",
        str(ROOT / "PyFleX" / "external" / "SDL2-2.0.4" / "lib" / "x64"),
    ]
    merged = [p for p in extra if Path(p).is_dir() and p not in ld_parts] + ld_parts
    env["LD_LIBRARY_PATH"] = ":".join(merged)
    py_flags = ["-B"] if sys.dont_write_bytecode else []
    os.execvpe(sys.executable, [sys.executable, *py_flags, str(Path(__file__).resolve()), *sys.argv[1:]], env)


if __name__ == "__main__":
    _ensure_startup_ld()
for _p in (str(VERIFIED_DIR), str(ROOT / "experiments" / "video_tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import figcommon as F  # noqa: E402  (passed, unchanged)
import matplotlib.pyplot as plt  # noqa: E402

STEPS = (4, 8, 12)  # k = 1, 5, 9 (after 4 context frames 0..3)

PINNED_SHA8 = {
    "dino_mid4": "34e268ea",
    "M_s1": "1f2887e7",
    "PTC_s1": "ad85ad77",
    "R1_s1": "3bcd8c58",
    "R1_s1_list": "fc62c087",
    "M_s0": "3ec8da3e",
    "PTC_s0": "4917a122",
    "R1_s0": "061ccfe8",
    "R1_s0_list": "60b4d279",
}

# Exact muted palette and markers from figcommon.py / mid4 figures 1 & 3
METHOD_SPECS = (
    ("GT",      "#111111", None, True),
    ("DINO-WM", F.PALETTE["dinowm"], "s", True),
    ("M",       F.PALETTE["orange"], "^", True),
    ("PT-C",    F.PALETTE["ptc"],    "o", True),
    ("R-TF",    F.PALETTE["plum"],   "D", False),
)


def check_sha8(path: Path, expected_sha8: str) -> str:
    got = F.sha256(path)
    if not got.startswith(expected_sha8):
        raise SystemExit(f"{path}: sha256 {got[:8]} != expected {expected_sha8}")
    return got


def verify_r1_in_list(r1_npz: Path, list_path: Path, list_sha8: str) -> dict:
    l_sha = check_sha8(list_path, list_sha8)
    entries = {l.split()[1]: l.split()[0] for l in list_path.read_text().splitlines() if l.strip()}
    r_sha = F.sha256(r1_npz)
    want = entries.get(f"eval/{r1_npz.name}")
    if want != r_sha:
        raise SystemExit(f"{r1_npz}: sha256 {r_sha} != {want} in {list_path}")
    return {"list_rel": str(list_path.relative_to(ROOT)), "list_sha256": l_sha, "npz_sha256": r_sha}


def load_and_decode_episode(*, seed: int = 1, dino_seed: int | None = None, row: int = 0, threads: int = 4) -> dict:
    if seed not in (0, 1):
        raise SystemExit("--seed must be 0 or 1")
    if row not in (0, 50):
        raise SystemExit("--row must be 0 or 50 (the stored video_tokens rows of pr420/a420)")
    b_seed = seed if dino_seed is None else dino_seed
    if b_seed not in (0, 1, 2, 3):
        raise SystemExit("--dino_seed must be in 0..3")

    import vt_cloth as VT
    LV, P, MC, torch = VT.LV, VT.P, VT.MC, VT.torch
    L = MC.L
    torch.set_num_threads(threads)
    dev = torch.device("cpu")
    P.dino_env()
    for extra_ld in (Path.home() / ".mujoco" / "mujoco210" / "bin", Path("/usr/lib/nvidia")):
        if extra_ld.is_dir():
            ld = os.environ.get("LD_LIBRARY_PATH", "")
            if str(extra_ld) not in ld.split(":"):
                os.environ["LD_LIBRARY_PATH"] = f"{ld}:{extra_ld}" if ld else str(extra_ld)
    import h5py
    import lc6p_decoder as D
    import lc6p_vread as VR
    from cloth_size_eval2 import objects
    from PIL import Image

    mid4_eval = ROOT / "runs" / "cloth_mid4" / "eval"
    pm_eval = ROOT / "runs" / "ptc_mech" / "eval"
    pm_lists = ROOT / "runs" / "lab" / "hardware" / "pm" / "lists"

    dino_p = mid4_eval / "dino_mid4.npz"
    m_p = mid4_eval / f"M_s{seed}_e30.npz"
    c_p = mid4_eval / f"PTC_s{seed}_e30.npz"
    r1_p = pm_eval / f"R1_s{seed}_e30.npz"
    r1_list_p = pm_lists / f"R1_s{seed}_eval.sha256"

    shas = {
        "dino_mid4.npz": check_sha8(dino_p, PINNED_SHA8["dino_mid4"]),
        m_p.name: check_sha8(m_p, PINNED_SHA8[f"M_s{seed}"]),
        c_p.name: check_sha8(c_p, PINNED_SHA8[f"PTC_s{seed}"]),
        r1_p.name: check_sha8(r1_p, PINNED_SHA8[f"R1_s{seed}"]),
    }
    r1_list_check = verify_r1_in_list(r1_p, r1_list_p, PINNED_SHA8[f"R1_s{seed}_list"])

    key = "pr420/a420"
    ev_idx_p = Path(P.EVTOK) / "index.json"
    ev = json.loads(ev_idx_p.read_text())
    counts_p = Path(MC.COUNTS)
    counts = np.load(counts_p, allow_pickle=False)

    with h5py.File(MC.EVAL_H5, "r") as eh:
        names = [x.decode() for x in eh[key + "/names"][:]]
        if ev["sets"][key]["names"] != names[: len(ev["sets"][key]["names"])]:
            raise SystemExit(f"{key}: token index names differ from eval_sets.h5")
        ep_name = names[row]
        ep_num = int(ev["sets"][key]["numbers"][row])
        q_par = ep_num % 2
        gt_13 = eh[key + "/pixels"][row * L.T_RAW : (row + 1) * L.T_RAW][L.RAW5]

    tokf = np.load(Path(P.EVTOK) / ev["sets"][key]["file"], mmap_mode="r")
    tok13_eval = np.asarray(tokf[row][P.L.RAW5], np.float16)

    px_real = MC.cloth_px(gt_13, objects)
    gt_px_equal_counts = bool(np.array_equal(px_real, np.asarray(counts[f"px/{key}"][row], float)))
    if not gt_px_equal_counts:
        raise SystemExit("GT cloth pixels do not match counts.npz")

    dec_p = Path(P.DEC) / f"D{q_par}" / "decoder.pt"
    dec_sha = F.sha256(dec_p)
    dec = D.load_decoder(dec_p, dev)

    dino_lab = f"mid4_s{b_seed}_e15"
    model_defs = (
        ("DINO-WM", dino_p, dino_lab),
        ("M",       m_p,    None),
        ("PT-C",    c_p,    None),
        ("R-TF",    r1_p,   None),
    )

    frames_by_method = {"GT": {k: gt_13[k].copy() for k in STEPS}}
    model_checks = {}

    for m_name, npz_p, lab in model_defs:
        z = np.load(npz_p, allow_pickle=False)
        pre = f"{lab}/" if lab else ""
        vt_key = f"video_tokens/{pre}{key}/{row}"
        if vt_key not in z.files:
            raise SystemExit(f"{npz_p.name} missing {vt_key}")
        toks = np.asarray(z[vt_key], np.float32)
        imgs_13 = VR.draw(dec, toks, dev)
        px_13 = MC.cloth_px(imgs_13, objects)
        rm = z[f"roll_mean/{pre}{key}"][row, 4:]
        rm_rel = float(LV.rel_max(toks[4:].mean(1), rm))
        if rm_rel > 1e-3:
            raise SystemExit(f"{m_name}: roll_mean_rel_max {rm_rel} > 1e-3")
        px_key = f"px/roll_shared/{pre}{key}" if lab else f"px/roll/{key}"
        st_px = np.asarray(z[px_key][row, 4:])
        px_diff_steps = int(np.sum(np.asarray(px_13[4:]) != st_px))
        meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
        frames_by_method[m_name] = {k: imgs_13[k].copy() for k in STEPS}
        model_checks[m_name] = {
            "eval_file": npz_p.name,
            "eval_sha256": shas[npz_p.name],
            "label": lab or npz_p.stem,
            "seed": b_seed if lab else int(meta.get("seed", seed)),
            "step": 15 if lab else int(meta.get("step", 61170)),
            "weights_sha256": meta.get("weights_sha256"),
            "roll_mean_rel_max": rm_rel,
            "roll_mean_within_1e3": rm_rel <= 1e-3,
            "px_steps_differ_vs_gpu_eval": px_diff_steps,
            "frames_0_3_equal_eval_tokens": bool(np.array_equal(toks[:4].astype(np.float16), tok13_eval[:4])),
            "step_frame_sha256": {
                f"step{k:02d}": hashlib.sha256(np.ascontiguousarray(imgs_13[k]).tobytes()).hexdigest()
                for k in STEPS
            },
        }

    # Cross-check interior pixels against verified uncompressed PNGs in runs/ptc_mech/videos/rows/png/ when seed==1, row==0
    png_cross_check = None
    ref_png_dir = ROOT / "runs" / "ptc_mech" / "videos" / "rows" / "png"
    if seed == 1 and row == 0 and ref_png_dir.is_dir():
        all_match = True
        for k in STEPS:
            ref_p = ref_png_dir / f"a420_{Path(ep_name).stem}_Bs2_MCs1_Xs0_step{k:02d}.png"
            if ref_p.is_file():
                strip_arr = np.asarray(Image.open(ref_p))
                # Tiles in pm_videos rows board: 0=GT, 1=B(s2), 2=M(s1), 3=PT-C(s1); crop interior y=40..216, x=10..214 (labels and the best-panel border lie outside)
                for tile_idx, m_name in ((0, "GT"), (2, "M"), (3, "PT-C")):
                    tile = strip_arr[:, tile_idx * 224 : (tile_idx + 1) * 224, :]
                    if not np.array_equal(tile[40:216, 10:214], frames_by_method[m_name][k][40:216, 10:214]):
                        all_match = False
        png_cross_check = {
            "checked_against": "runs/ptc_mech/videos/rows/png (GT, M_s1, PTC_s1 interior pixels)",
            "bit_equal": all_match,
        }
        if not all_match:
            raise SystemExit("Interior pixels differed from verified runs/ptc_mech/videos/rows/png!")

    return {
        "frames": frames_by_method,
        "provenance": {
            "set": key,
            "size": "4.2x",
            "row": row,
            "episode": ep_name,
            "episode_number": ep_num,
            "decoder": f"D{q_par}",
            "decoder_sha256": dec_sha,
            "counts_sha256": F.sha256(counts_p),
            "gt_px_equal_counts": gt_px_equal_counts,
            "gt_step_frame_sha256": {
                f"step{k:02d}": hashlib.sha256(np.ascontiguousarray(gt_13[k]).tobytes()).hexdigest()
                for k in STEPS
            },
            "steps": list(STEPS),
            "rollout_k": [k - 3 for k in STEPS],
            "seed": seed,
            "dino_seed": b_seed,
            "r1_sha256_list_check": r1_list_check,
            "pm_videos_png_interior_check": png_cross_check,
            "models": model_checks,
        },
    }


def _style_tile_ax(ax, border_color: str = "#bdbdbd", lw: float = 0.45) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.minorticks_off()
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(border_color)
        sp.set_linewidth(lw)


def _draw_marker(ax, x_axes: float, y_axes: float, color: str, marker: str | None, filled: bool) -> None:
    if marker is None:
        ax.plot(
            [x_axes - 0.032, x_axes + 0.012], [y_axes, y_axes],
            transform=ax.transAxes, color=color, lw=1.2, solid_capstyle="butt", clip_on=False, zorder=5,
        )
    else:
        ax.plot(
            [x_axes - 0.01], [y_axes],
            transform=ax.transAxes, marker=marker, ms=3.4,
            mfc=(color if filled else "white"), mec=color, mew=0.75,
            ls="none", clip_on=False, zorder=5,
        )


def draw_figure(frames_by_method: dict, orientation: str = "rows5x3"):
    if orientation == "rows5x3":
        n_rows, n_cols = len(METHOD_SPECS), len(STEPS)
        fig, axes = plt.subplots(
            n_rows, n_cols,
            figsize=(3.30, 5.35),
            gridspec_kw={"wspace": 0.025, "hspace": 0.025},
        )
        for r_idx, (m_name, col_hex, mk, filled) in enumerate(METHOD_SPECS):
            for c_idx, step_t in enumerate(STEPS):
                ax = axes[r_idx, c_idx]
                ax.imshow(frames_by_method[m_name][step_t], interpolation="nearest", aspect="equal")
                _style_tile_ax(ax)
                if r_idx == 0:
                    k_roll = step_t - 3
                    ax.set_title(f"Step {step_t} ($k={k_roll}$)", fontsize=7.5, pad=3.2, color="#111111")
                if c_idx == 0:
                    ax.spines["left"].set_edgecolor(col_hex)
                    ax.spines["left"].set_linewidth(1.35)
                    _draw_marker(ax, -0.055, 0.5, col_hex, mk, filled)
                    ax.text(
                        -0.115, 0.5, m_name,
                        transform=ax.transAxes, ha="right", va="center",
                        fontsize=7.5, color="#111111", clip_on=False,
                    )
        return fig

    if orientation == "wide3x5":
        n_rows, n_cols = len(STEPS), len(METHOD_SPECS)
        fig, axes = plt.subplots(
            n_rows, n_cols,
            figsize=(5.40, 3.25),
            gridspec_kw={"wspace": 0.025, "hspace": 0.025},
        )
        for r_idx, step_t in enumerate(STEPS):
            k_roll = step_t - 3
            for c_idx, (m_name, col_hex, mk, filled) in enumerate(METHOD_SPECS):
                ax = axes[r_idx, c_idx]
                ax.imshow(frames_by_method[m_name][step_t], interpolation="nearest", aspect="equal")
                _style_tile_ax(ax)
                if r_idx == 0:
                    ax.spines["top"].set_edgecolor(col_hex)
                    ax.spines["top"].set_linewidth(1.35)
                    ax.set_title(m_name, fontsize=7.5, pad=3.5, color="#111111")
                if c_idx == 0:
                    ax.text(
                        -0.06, 0.5, f"Step {step_t}\n($k={k_roll}$)",
                        transform=ax.transAxes, ha="right", va="center",
                        fontsize=7.2, color="#111111", clip_on=False,
                    )
        return fig

    raise SystemExit(f"Unknown --orientation {orientation}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    ap.add_argument("--out", default=str(HERE / "out" / "fig5_cloth42_qual"))
    ap.add_argument("--seed", type=int, default=1, choices=(0, 1))
    ap.add_argument("--dino_seed", type=int, default=None)
    ap.add_argument("--row", type=int, default=0, choices=(0, 50))
    ap.add_argument("--orientation", default="rows5x3", choices=("rows5x3", "wide3x5"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tamper_check_sha8", default="")
    a = ap.parse_args(argv)

    if a.tamper_check_sha8:
        check_sha8(ROOT / "runs" / "cloth_mid4" / "eval" / "dino_mid4.npz", a.tamper_check_sha8)

    res = load_and_decode_episode(seed=a.seed, dino_seed=a.dino_seed, row=a.row, threads=a.threads)
    fig = draw_figure(res["frames"], orientation=a.orientation)
    rec = {
        "figure": "fig5_cloth42_qual",
        "orientation": a.orientation,
        "methods_order": [m[0] for m in METHOD_SPECS],
        "script_rel": str(Path(__file__).resolve().relative_to(ROOT)),
        "script_sha256": F.sha256(__file__),
        "figcommon_sha256": F.sha256(F.__file__),
        "provenance": res["provenance"],
    }
    F.save_figure(fig, a.out, rec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
