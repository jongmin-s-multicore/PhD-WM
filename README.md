# PhD-WM: Patch-level phase-space Dynamics World Model

Jaekyung Kim\*, Hanbin Oh\*, Guebeen Lee\* — Department of Software, Chung-Ang University  
\*Equal contribution

**Project page:** https://jongmin-s-multicore.github.io/PhD-WM/

PhD-WM is a latent world model that augments each frozen DINOv2 patch token with a dynamics latent
initialized from its temporal derivative (causal Savitzky–Golay). A residual Transformer predictor jointly
updates the visual and dynamics latents across patches, predicting changes relative to the current state.

## Links

- Report: https://github.com/jongmin-s-multicore/paper/blob/main/main.pdf
- Code: https://github.com/jongmin-s-multicore
- Data & checkpoints: https://huggingface.co/hanbin5/ptc-cloth

## Project page

This repository hosts the project page (`index.html` + `static/`), built from the
[Academic Project Page Template](https://github.com/eliahuhorwitz/Academic-project-page-template).
To serve it, enable GitHub Pages under **Settings → Pages → Deploy from a branch → `pages` / root**.

The report PDF is at https://github.com/jongmin-s-multicore/paper/blob/main/main.pdf.
