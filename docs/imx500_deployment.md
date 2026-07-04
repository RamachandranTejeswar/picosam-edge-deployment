# Sony IMX500 — Convert, Package & Run

Workflow for converting quantized PicoSAM3 models to Sony's `.rpk` format and
running live segmentation on the IMX500 AI camera (Raspberry Pi).

## Overview

```
fp32 ONNX  (quantize.py --step ptq)
    ↓  imx500_convert.py  (runs on laptop)
packerOut.zip
    ↓  imx500-package.sh  (runs on Raspberry Pi — mandatory, ARM-only)
network.rpk
    ↓  imx500_deploy.py  (runs on Raspberry Pi with IMX500 camera)
live segmentation
```

## Step 1 — Quantize to int8 ONNX (laptop)

Already covered by [`quantize.py`](../pytorch_pipeline/quantize.py):

```bash
python pytorch_pipeline/quantize.py --step ptq --checkpoint checkpoints/picosam3_baseline_best.pth
```

## Step 2 — Compile for IMX500 (laptop)

Install Sony's converter first:

```bash
pip install edge-mdt
# or just the converter:
pip install imx500-converter[pt]
```

Then run:

```bash
# Convert a specific model:
python deployment/imx500_convert.py --onnx exports/picosam3_baseline_best_int8_ptq_paper.onnx

# Convert all int8 ONNX models in exports/:
python deployment/imx500_convert.py --all
```

Only int8 ONNX models exported by MCT are compatible with `imxconv-pt` — fp32
and fp16 exports are skipped automatically. This produces
`imx500_compiled/<model_name>/packerOut.zip` and takes 2-10 minutes per model.

## Step 3 — Package into `.rpk` (Raspberry Pi, mandatory on-device step)

`imx500-package.sh` calls hardware-specific tools that only run on ARM, so
this step cannot run on the laptop.

```bash
sudo apt install imx500-tools
scp imx500_compiled/<model_name>/packerOut.zip pi@<raspberry_pi_ip>:~/imx500_compiled/
# on the Pi:
mkdir -p ~/imx500_rpk/<model_name>
imx500-package.sh -i ~/imx500_compiled/packerOut.zip -o ~/imx500_rpk/<model_name>
# output: ~/imx500_rpk/<model_name>/network.rpk
```

## Step 4 — Run on the Raspberry Pi with the IMX500 camera

```bash
sudo apt install imx500-tools imx500-firmware
pip install picamera2 opencv-python numpy

# Live preview with mask overlay:
python deployment/imx500_deploy.py --model ~/imx500_rpk/<model_name>/network.rpk

# Headless (useful over SSH):
python deployment/imx500_deploy.py --model ~/imx500_rpk/<model_name>/network.rpk --headless

# Record output to MP4:
python deployment/imx500_deploy.py --model ~/imx500_rpk/<model_name>/network.rpk --record

# Benchmark inference speed only:
python deployment/imx500_deploy.py --model ~/imx500_rpk/<model_name>/network.rpk --benchmark
```

Controls (when the display window is open): drag to select a new ROI box to
segment, `R` resets ROI to full frame, `S` saves the current frame, `ESC`/`Q`
quits.

All inference runs on the IMX500 sensor's onboard neural processor — the Pi
only receives the output mask tensor as frame metadata, thresholds it, and
overlays it on the preview.

## Comparison: `pi_deploy.py`

[`pi_deploy.py`](../deployment/pi_deploy.py) runs the same model on the Pi's
CPU via ONNX Runtime instead of the IMX500's onboard processor (IMX500 used
as a plain camera). Useful as a latency/energy baseline against Scenario 1
above.
