# TrajLite-Fuse

Keeping Targets on Track: Evidence-Grounded Lightweight Infrared–Visible Video Fusion

Complete training and inference code with pretrained weights. The [project homepage](https://github.com/fcsss/TrajLite-Fuse) hosts the optional figures and comparison video.

## Abstract

Infrared–visible video fusion preserves recognizable target cues as objects move through changing illumination and occlusion. Frame-level quality, scene-level temporal consistency, and target continuity describe complementary aspects of fused video. Sustaining target continuity requires a direct connection between persistent identity and current image formation. We propose TrajLite-Fuse, a causal framework that makes persistent target identity an explicit control signal for image formation. A motion-aligned scene branch produces a complete base frame, while a fixed-capacity trajectory bank maintains target geometry, identity, and lifecycle state to organize selective refinement. Active trajectories receive a shared refinement budget and guide the mixing and transformation of current infrared, visible, and base features according to persistent identity. Lifecycle gates assign image updates to active trajectories, while normalized track-to-pixel composition combines local residuals and scales their aggregate contribution in overlapping target regions. The resulting image integrates targeted corrections with complete scene coverage, and compact scene and trajectory states support streaming inference. Experiments on multiple datasets demonstrate improved fusion quality and temporal consistency. Gains in downstream tracking further highlight the value of identity-guided image formation in preserving recognizable target cues across frames.

## Quick start

Use Python 3.10+ and a PyTorch build for your device. From the repository root:

```bash
python -m pip install -r requirements.txt
python infer.py --infrared data/demo/infrared --visible data/demo/visible --output outputs/demo
```

The [pretrained checkpoint](weights/full.pt) is included and loaded by default. Give the two input directories matching frame stems (e.g. `0001.png` and `0001.jpg`); alternatively, give two roots containing matching sequence subdirectories. Choose a new output directory. Input images should be spatially registered.

Frames are naturally sorted, processed at visible-image resolution and padded to a multiple of eight. State resets at each sequence boundary. The network fuses luminance; RGB PNGs restore chroma from the current visible frame. Use `--grayscale` for fused luminance only or `--device cpu` for FP32 inference. CUDA uses autocast to match the release protocol.

Inference needs only the paired frames and the checkpoint. It does not need annotations or an external tracker. One fused PNG is saved per input pair. To try a short clip first, append `--max-frames 5`.

## Training

Set the data roots in [the training configuration](configs/full.yaml). Use separate whole sequences for training and validation. The fusion stream needs aligned frames; the tracking stream also needs MOT-format boxes and persistent object IDs. The expected directory layout is:

```text
data/fusion/{train,val}/{ir,vi}/<sequence>/<frame>
data/tracking/{train,val}/<sequence>/{infrared,visible}/<frame>
data/tracking/{train,val}/<sequence>/gt/gt.txt
```

```bash
python train.py --config configs/full.yaml
# Resume an interrupted run with its training state:
python train.py --config configs/full.yaml --resume outputs/train/checkpoints/last.pt
```

One command trains the scene fusion branch, learns persistent trajectories, enables trajectory-guided local refinement, then jointly trains both data streams. During training, Stage 2 perturbs proposal boxes supplied to the trajectory bank; Stage 3 perturbs the annotation boxes used as guidance. The boxes used as loss targets stay unchanged. Neither validation nor inference applies box jitter. It selects checkpoints by held-out loss; Stage 4 balances the fusion and tracking losses relative to their stage-start values, without the research run’s additional image-metric filter. For inference after training, pass `--checkpoint outputs/train/checkpoints/final.pt` to `infer.py`. The bundled `weights/full.pt` contains the pretrained model, not optimizer state.
