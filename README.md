<h1 align="center">TrajLite-Fuse</h1>

<p align="center"><strong>Keeping Targets on Track: Evidence-Grounded Lightweight Infrared–Visible Video Fusion</strong></p>

<p align="center">
  <a href="#abstract">📄 Abstract</a> ·
  <a href="#full-comparison-video">🎬 Full video</a> ·
  <a href="#model-overview">🧩 Model overview</a> ·
  <a href="weights/full.pt">📦 Pretrained weights</a> ·
  <a href="#quick-start">⚡ Quick start</a> ·
  <a href="#training">🏋️ Training</a>
</p>

<p align="center"><a href="assets/graphical-abstract.png"><img src="assets/graphical-abstract.png" width="39.6%" alt="Figure 1. Graphical abstract: scene memory aligns frames and persistent tracks guide target refinement."></a><a href="assets/motivation-study.png"><img src="assets/motivation-study.png" width="30.4%" alt="Figure 3. Motivation study: writeback maps and localization IoU for one pedestrian over 16 low-light frames."></a></p>

<p align="center">
  <strong>Left · Graphical abstract (Fig. 1).</strong> Scene memory aligns frames; persistent tracks guide <em>which target</em> to refine.<br>
  <strong>Right · Motivation study (Fig. 3).</strong> For this pedestrian, localization IoU stays above SDMFusion and the variant without trajectory guidance throughout the 16-frame sequence.
</p>

## Abstract

Infrared–visible video fusion preserves recognizable target cues as objects move through changing illumination and occlusion. Frame-level quality, scene-level temporal consistency, and target continuity describe complementary aspects of fused video. Sustaining target continuity requires a direct connection between persistent identity and current image formation. We propose TrajLite-Fuse, a causal framework that makes persistent target identity an explicit control signal for image formation. A motion-aligned scene branch produces a complete base frame, while a fixed-capacity trajectory bank maintains target geometry, identity, and lifecycle state to organize selective refinement. Active trajectories receive a shared refinement budget and guide the mixing and transformation of current infrared, visible, and base features according to persistent identity. Lifecycle gates assign image updates to active trajectories, while normalized track-to-pixel composition combines local residuals and scales their aggregate contribution in overlapping target regions. The resulting image integrates targeted corrections with complete scene coverage, and compact scene and trajectory states support streaming inference. Experiments on multiple datasets demonstrate improved fusion quality and temporal consistency. Gains in downstream tracking further highlight the value of identity-guided image formation in preserving recognizable target cues across frames.

## Full comparison video

<p align="center"><a href="assets/comparison.mp4"><img src="assets/comparison-full.webp" width="70%" alt="Full 38.5-second comparison: M3SVD street and HDO plaza fusion, followed by VTMOT daytime and nighttime tracking."></a></p>

<p align="center">
  <strong><a href="assets/comparison.mp4">▶ Watch the full comparison (1080p MP4, 38.5 s)</a></strong><br>
  The first two chapters compare fusion; the last two show downstream tracking.
</p>

| Start | Scene | What to look for |
| --- | --- | --- |
| 00:00 | M3SVD · dusk street | The moving silhouette against the car, and the color and edges that remain visible around it. |
| 00:15.3 | HDO · night plaza | The raised arm against a dark doorway; the space between sleeve and torso as the pedestrian moves. |
| 00:24.9 | VTMOT · daytime crossing | Follow the red three-wheeler as a pedestrian crosses in front of it. Green marks a matched prediction; dashed yellow marks a missed target. |
| 00:31.7 | VTMOT · night pedestrians | Follow the same target across the method columns. Track IDs are local to each method. |

## Model overview

<p align="center"><a href="assets/architecture.png"><img src="assets/architecture.png" width="70%" alt="Figure 2. Model architecture showing the motion-aligned scene branch, persistent trajectory bank and local refinement of current features."></a></p>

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
