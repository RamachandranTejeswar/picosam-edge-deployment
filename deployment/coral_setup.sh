#!/bin/bash

echo "============================================================"
echo "  PicoSAM3 Coral Dev Board Micro Setup"
echo "============================================================"

# Step 1: Install host PC dependencies
echo ""
echo "Step 1: Installing host PC Python dependencies..."
pip install pycoral tflite-runtime opencv-python numpy Pillow

# Step 2: Flash RPC firmware on Coral Dev Board Micro
echo ""
echo "Step 2: Flash RPC firmware on Coral Dev Board Micro"
echo "  1. Hold the USER button on the Coral board"
echo "  2. While holding, connect USB to your PC"
echo "  3. Release USER button after 2 seconds"
echo "  4. Run the flash command below:"
echo ""
echo "  # Install flashing tool:"
echo "  pip install mendel-development-tool"
echo ""
echo "  # Flash RPC firmware:"
echo "  mdt flash rpc_demo_firmware.bin"
echo ""
echo "  # Or download firmware from:"
echo "  # https://github.com/google-coral/coralmicro/releases"
echo "  # File: rpc_demo.zip — extract and flash rpc_demo.bin"

# Step 3: Verify connection
echo ""
echo "Step 3: Verify Coral board connection"
echo "  python -c \"from pycoral.utils.edgetpu import list_edge_tpus; print(list_edge_tpus())\""
echo "  # Should show: [{'type': 'usb', 'path': '/dev/bus/usb/...'}]"

# Step 4: Copy models to working directory
echo ""
echo "Step 4: Models are already at:"
echo "  exports_coral_tf/baseline_tf/baseline_tf_int8_edgetpu.tflite"
echo "  exports_coral_tf/pruned_tf_p10/pruned_tf_p10_int8_edgetpu.tflite"
echo "  exports_coral_tf/pruned_tf_p20/pruned_tf_p20_int8_edgetpu.tflite"
echo "  exports_coral_tf/pruned_tf_p30/pruned_tf_p30_int8_edgetpu.tflite"

echo ""
echo "============================================================"
echo "  Ready to run!"
echo "============================================================"
echo ""
echo "  Live demo:"
echo "  python coral_demo.py --model exports_coral_tf/baseline_tf/baseline_tf_int8_edgetpu.tflite"
echo ""
echo "  Benchmark all models:"
echo "  python coral_benchmark.py"
echo ""