<h1 align="center">TrajLite-Fuse</h1>

<p align="center"><strong>Keeping Targets on Track: Evidence-Grounded Lightweight Infrared–Visible Video Fusion</strong></p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.01933">📄 Paper</a> ·
  <a href="#contributions">💡 Contributions</a> ·
  <a href="#full-comparison-video">🎬 Full video</a> ·
  <a href="#model-overview">🧩 Model overview</a> ·
  <a href="weights/full.pt">📦 Pretrained weights</a> ·
  <a href="#quick-start">⚡ Quick start</a> ·
  <a href="#training">🏋️ Training</a> ·
  <a href="#citation">Citation</a>
</p>

<p align="center"><a href="assets/graphical-abstract.png"><img src="assets/graphical-abstract.png" width="100%" alt="Figure 1. Graphical abstract: scene memory aligns frames and persistent tracks guide target refinement."></a></p>

**Figure 1. Graphical abstract.** Scene memory aligns frames, and persistent tracks guide which targets to refine.

## Contributions

| Contribution | What it adds |
| --- | --- |
| **Causal dual memory** | Motion-aligned scene memory builds a full base frame, while a fixed-capacity trajectory bank carries target identity, geometry, and lifecycle across frames. |
| **Identity-conditioned refinement** | Selected active tracks use persistent identity to guide the mixing and refinement of current infrared, visible, and scene features within a fixed budget. |
| **Normalized Track-to-Pixel composition** | Lifecycle gates and spatial masks weight local corrections. Pixel-wise normalization limits their combined effect where targets overlap and preserves the base elsewhere. |

<p align="center"><a href="assets/motivation-study.png"><img src="assets/motivation-study.png" width="100%" alt="Figure 3. Motivation study: writeback maps and localization IoU for one pedestrian over 16 low-light frames."></a></p>

**Figure 3. Motivation study.** For this pedestrian, localization IoU stays above SDMFusion and the variant without trajectory guidance throughout the 16-frame sequence.

## Full comparison video

<p align="center"><a href="assets/comparison.mp4"><img src="assets/comparison-full.webp" width="100%" alt="Full 38.5-second comparison: M3SVD street and HDO plaza fusion, followed by VTMOT daytime and nighttime tracking."></a></p>

The first two chapters compare fusion, and the last two show downstream tracking.

| Start | Scene | What to look for |
| --- | --- | --- |
| 00:00 | M3SVD · dusk street | The moving silhouette against the car, and the color and edges that remain visible around it. |
| 00:15.3 | HDO · night plaza | The raised arm against a dark doorway; the space between sleeve and torso as the pedestrian moves. |
| 00:24.9 | VTMOT · daytime crossing | Follow the red three-wheeler as a pedestrian crosses in front of it. Green marks a matched prediction; dashed yellow marks a missed target. |
| 00:31.7 | VTMOT · night pedestrians | Follow the same target across the method columns. Track IDs are local to each method. |

## Model overview

<p align="center"><a href="assets/architecture.png"><img src="assets/architecture.png" width="100%" alt="Figure 2. Model architecture showing the motion-aligned scene branch, persistent trajectory bank and local refinement of current features."></a></p>

<p align="center">
  <strong>Figure 2. Overview of TrajLite-Fuse.</strong> Scene memory generates a complete base frame;<br>
  persistent trajectories guide identity-conditioned refinement of current features and lifecycle-gated, normalized writeback.
</p>

## Quick start

Use Python 3.10+ and aligned IR/visible frames with matching filename stems. Choose a new output directory; the included [weights](weights/full.pt) load automatically.

```bash
python -m pip install -r requirements.txt
python infer.py --infrared path/to/ir --visible path/to/vi --output outputs/demo
```

## Training

Set your paired-video and MOT-annotated data paths in [configs/full.yaml](configs/full.yaml), then run all four stages:

```bash
python train.py --config configs/full.yaml
# To resume:
python train.py --config configs/full.yaml --resume outputs/train/checkpoints/last.pt
```

### Demo footage

The comparison shows selected clips from **M3SVD**, **HDO** and **VTMOT**, alongside MAVFusion, DRFusion, SDMFusion and Temcoco. The dataset terms apply to the source imagery.

## Citation

[arXiv:2612.01933](https://arxiv.org/abs/2612.01933)

```bibtex
@misc{fang2026trajlitefuse,
  title         = {Keeping Targets on Track: Evidence-Grounded Lightweight Infrared-Visible Video Fusion},
  author        = {Fang, Chusheng and Li, Xilai and Liu, Hang and Tan, Haishu and Li, Huafeng and Li, Xiaosong},
  year          = {2026},
  eprint        = {2612.01933},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.01933}
}
```
