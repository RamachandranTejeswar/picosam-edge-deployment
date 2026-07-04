# Segmentation on the Edge with PicoSAM3

PicoSAM3 is a lightweight promptable image segmentation model distilled from
SAM3, deployed to two edge AI platforms: the Sony IMX500 AI camera and the
Google Coral Dev Board Micro. Trained on a subset of COCO 2017.

Three optimization axes were explored on top of the baseline model:

- **Pruning** — structured channel pruning at 10% / 20% / 30% (P10/P20/P30)
- **Quantization** — PTQ vs. QAT, both int8
- **Width search** — Narrow / Baseline / Wide variants

## Key findings

- The IMX500 is compute + weight-loading bound, so latency scales with
  pruning level.
- The Coral Dev Board Micro is DMA-bound, giving a roughly constant ~7ms
  latency regardless of model size — making it overkill for a model this
  small (1.3M parameters).
- QAT consistently outperforms PTQ, and even exceeds fp32 mIoU across all
  variants — the fake-quantization nodes appear to act as a regularizer
  during fine-tuning.
- Recommended deployment config: **P20 QAT on IMX500** — 65.01% mIoU, 1.2MB,
  5.53ms, 0.398mJ. Best balance of accuracy, size, latency, and energy.

## Repository structure

```
config.py           Central config — paths, hyperparameters, device (EDIT paths before running)

data_prep/           COCO subset creation, TFRecord conversion
pytorch_pipeline/    Training, pruning, quantization, teacher precompute (IMX500 target)
tf_pipeline/         Training, pruning, TFLite conversion (Coral target)
deployment/          On-device inference scripts, firmware, Docker/build setup
profiling/           MACs, parameter counts, latency benchmarking
docs/                Hardware deployment walkthroughs
```

- **`pytorch_pipeline/`** produces PyTorch checkpoints → ONNX → Sony's MCT
  quantization toolchain, for the **IMX500**.
- **`tf_pipeline/`** produces Keras checkpoints → TFLite int8 → Edge TPU
  compiler, for the **Coral Dev Board Micro**.

Both pipelines are faithful 1:1 rewrites of each other (same losses, same
optimizer/warmup schedule, same eval metric) to keep IMX500 vs. Coral
comparisons apples-to-apples.

## Setup

Install dependencies for whichever pipeline you're using — these were
developed across separate virtual environments and are not guaranteed to be
mutually compatible in one environment:

```bash
# PyTorch pipeline (training, pruning, quantization, IMX500 export)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

# TF/Keras training pipeline (Coral side, TF 2.17)
pip install -r requirements-train-tf.txt

# Coral conversion / benchmarking / board client (TF 2.15)
pip install -r requirements-coral.txt

# Raspberry Pi on-device deployment
pip install -r requirements-pi.txt
```

Then edit the paths marked `EDIT ME` in [`config.py`](config.py) to point at
your own COCO dataset location and working directories.

## Typical workflow

1. **Data prep** — `data_prep/create_coco_subset.ipynb` to build a COCO
   subset, then `data_prep/create_tfrecords.py` to convert it to TFRecords
   for the TF pipeline.
2. **Teacher precompute** — `pytorch_pipeline/sam2_teacher_precompute.py` /
   `sam3_teacher_precompute.py` to cache teacher logits for distillation.
3. **Train** — `pytorch_pipeline/train.py` or `tf_pipeline/train_tf.py`.
4. **Prune** — `pytorch_pipeline/prune.py` or `tf_pipeline/prune_tf.py`.
5. **Quantize / convert**:
   - IMX500: `pytorch_pipeline/quantize.py` → `deployment/imx500_convert.py`
     (see [`docs/imx500_deployment.md`](docs/imx500_deployment.md))
   - Coral: `tf_pipeline/coral_convert_tf.py` or `deployment/coral_export.py`
     (see [`docs/coral_deployment.md`](docs/coral_deployment.md))
6. **Profile** — `profiling/` for MACs, parameter counts, and latency.
7. **Deploy** — `deployment/imx500_deploy.py` / `deployment/pi_deploy.py`
   (Raspberry Pi + IMX500), or the Coral Dev Board Micro firmware in
   `deployment/picosam3_segment.cc` + `deployment/picosam3_segment_client.py`.

## External dependencies (not vendored)

This repo does not bundle the following — clone/install them separately per
their own instructions:

- [coralmicro](https://github.com/google-coral/coralmicro) — Coral Dev Board
  Micro SDK, required to build `deployment/picosam3_segment.cc`.
- [SAM2](https://github.com/facebookresearch/sam2) — required for
  `pytorch_pipeline/sam2_teacher_precompute.py`.
- SAM3 — required for `pytorch_pipeline/sam3_teacher_precompute.py`.
