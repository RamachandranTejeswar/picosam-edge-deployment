# Coral Dev Board Micro — Build, Flash & Run

Workflow for building the PicoSAM3 firmware for the Coral Dev Board Micro,
flashing each model variant, and running the live segmentation demo.

All commands below assume you're starting from the repo root on the host
machine.

## One-time Docker container setup

The coralmicro SDK build requires an Ubuntu 20.04 environment (see
[`Dockerfile`](../deployment/Dockerfile)).

```bash
# Start the container (mounts the repo root as /project)
sudo docker run -it --privileged -v /dev:/dev -v $(pwd):/project ubuntu:20.04 bash

# Install dependencies
apt update && apt install -y python3 python3-pip git usbutils libusb-1.0-0 \
    libusb-1.0-0-dev libhidapi-hidraw0 libhidapi-libusb0 libudev-dev nano
pip3 install hexformat hidapi progress pyserial pyusb

# Set CMake path
export PATH=/project/coralmicro/cmake-3.18.1-Linux-x86_64/bin:$PATH
```

## Building firmware for all model variants

Inside the container:

```bash
cd /project/coralmicro

# Build all 6 model variants (baseline, pruned P10/P20/P30, narrow, wide)
bash /project/coralmicro/build_all_models.sh
```

`build_all_models.sh` copies each `.tflite` model into
`coralmicro/examples/picosam3_segment/`, rebuilds `picosam3_segment_usb`,
and saves one binary per variant.

If rebuilding the coralmicro SDK from scratch:

```bash
cmake -B /project/coralmicro/out -S /project/coralmicro
bash /project/coralmicro/build_all_models.sh
```

After building, copy the `.libs`/`.data` files per variant:

```bash
for MODEL in baseline_tf pruned_tf_p10 pruned_tf_p20 pruned_tf_p30 narrow_tf wide_tf; do
    cp /project/coralmicro/out/examples/picosam3_segment/picosam3_segment_usb.libs \
       /project/coralmicro/out/examples/picosam3_segment/picosam3_segment_usb_${MODEL}.libs
    cp /project/coralmicro/out/examples/picosam3_segment/picosam3_segment_usb.data \
       /project/coralmicro/out/examples/picosam3_segment/picosam3_segment_usb_${MODEL}.data
done
```

## Flashing and running each model

Run on the host, from `coralmicro/`:

```bash
cd coralmicro

# Baseline
python3 scripts/flashtool.py --build_dir out --elf_path out/examples/picosam3_segment/picosam3_segment_usb_baseline_tf
python3 ../deployment/picosam3_segment_client.py --model ../exports_coral_tf/baseline_tf/baseline_tf_int8_edgetpu.tflite

# Pruned P10
python3 scripts/flashtool.py --build_dir out --elf_path out/examples/picosam3_segment/picosam3_segment_usb_pruned_tf_p10
python3 ../deployment/picosam3_segment_client.py --model ../exports_coral_tf/pruned_tf_p10/pruned_tf_p10_int8_edgetpu.tflite

# Pruned P20
python3 scripts/flashtool.py --build_dir out --elf_path out/examples/picosam3_segment/picosam3_segment_usb_pruned_tf_p20
python3 ../deployment/picosam3_segment_client.py --model ../exports_coral_tf/pruned_tf_p20/pruned_tf_p20_int8_edgetpu.tflite

# Pruned P30
python3 scripts/flashtool.py --build_dir out --elf_path out/examples/picosam3_segment/picosam3_segment_usb_pruned_tf_p30
python3 ../deployment/picosam3_segment_client.py --model ../exports_coral_tf/pruned_tf_p30/pruned_tf_p30_int8_edgetpu.tflite

# Narrow
python3 scripts/flashtool.py --build_dir out --elf_path out/examples/picosam3_segment/picosam3_segment_usb_narrow_tf
python3 ../deployment/picosam3_segment_client.py --model ../exports_coral_tf/narrow_tf/narrow_tf_int8_edgetpu.tflite

# Wide
python3 scripts/flashtool.py --build_dir out --elf_path out/examples/picosam3_segment/picosam3_segment_usb_wide_tf
python3 ../deployment/picosam3_segment_client.py --model ../exports_coral_tf/wide_tf/wide_tf_int8_edgetpu.tflite
```

Each `flashtool.py` call flashes the firmware binary for that variant to the
board over USB; the following `picosam3_segment_client.py` call connects to
the board's RPC server and opens the live segmentation demo window.
