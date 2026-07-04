#!/bin/bash

set -e

EXAMPLES_DIR="/project/coralmicro/examples/picosam3_segment"
OUT_DIR="/project/coralmicro/out"
DEPLOY_DIR="/project/coralmicro/out/examples/picosam3_segment"


MODELS=(
    "baseline_tf:/project/exports_coral_tf/baseline_tf/baseline_tf_int8_edgetpu.tflite"
    "pruned_tf_p10:/project/exports_coral_tf/pruned_tf_p10/pruned_tf_p10_int8_edgetpu.tflite"
    "pruned_tf_p20:/project/exports_coral_tf/pruned_tf_p20/pruned_tf_p20_int8_edgetpu.tflite"
    "pruned_tf_p30:/project/exports_coral_tf/pruned_tf_p30/pruned_tf_p30_int8_edgetpu.tflite"
    "narrow_tf:/project/exports_coral_tf/narrow_tf/narrow_tf_int8_edgetpu.tflite"
    "wide_tf:/project/exports_coral_tf/wide_tf/wide_tf_int8_edgetpu.tflite"
)

mkdir -p $DEPLOY_DIR

for entry in "${MODELS[@]}"; do
    NAME="${entry%%:*}"
    MODEL_FILE="${entry##*:}"

    echo ""
    echo "=================================================="
    echo "  Building firmware for: $NAME"
    echo "=================================================="

    # Copy model file as the embedded model
    cp $MODEL_FILE $EXAMPLES_DIR/baseline_tf_int8_edgetpu.tflite

    # Rebuild
    make -C $OUT_DIR -j$(nproc) picosam3_segment_usb

    # Save binary with model name
    cp $DEPLOY_DIR/picosam3_segment_usb $DEPLOY_DIR/picosam3_segment_usb_${NAME}
    echo "  Saved → picosam3_segment_usb_${NAME}"
done

echo ""
echo "=================================================="
echo "  All firmware binaries built!"
echo "  Location: $DEPLOY_DIR"
ls -la $DEPLOY_DIR/picosam3_segment_usb_*
echo "=================================================="