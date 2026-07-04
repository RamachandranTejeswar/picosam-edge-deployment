import os
import glob
import argparse
import subprocess
import shutil
import json
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
# These should match your existing project structure
EXPORT_DIR   = "exports"          # where your ONNX files are
COMPILED_DIR = "imx500_compiled"  # where packerOut.zip files will be saved
RPK_DIR      = "imx500_rpk"       # placeholder — actual RPK is built on the Pi

os.makedirs(COMPILED_DIR, exist_ok=True)
os.makedirs(RPK_DIR,      exist_ok=True)


# =============================================================================
# UTILITY: Check imxconv-pt is installed
# =============================================================================

def check_imxconv_installed():
    """
    Verify that imxconv-pt (Sony's IMX500 converter) is installed and accessible.
    If not found, print installation instructions and exit.
    """
    if shutil.which("imxconv-pt") is None:
        print("\n" + "="*62)
        print("  ERROR: imxconv-pt not found")
        print("="*62)
        print("\n  Sony's IMX500 converter is not installed.")
        print("  Install it with one of these commands:\n")
        print("    # Option 1: Sony Edge-MDT (recommended, includes MCT):")
        print("    pip install edge-mdt\n")
        print("    # Option 2: Just the converter:")
        print("    pip install imx500-converter[pt]\n")
        print("  After installation, verify with:")
        print("    imxconv-pt --help\n")
        return False
    
    print("  imxconv-pt found ✓")
    return True


# =============================================================================
# UTILITY: Identify which ONNX files are int8 (MCT-quantized)
# =============================================================================

def is_int8_mct_onnx(onnx_path):
    """
    Check whether an ONNX file was exported by MCT (contains custom quantization ops).
    Only MCT int8 models are compatible with imxconv-pt.

    fp32 and fp16 ONNX files (exported by standard torch.onnx.export) will not
    contain MCT custom ops and cannot be deployed to the IMX500 neural processor.

    Args:
        onnx_path : path to .onnx file

    Returns:
        True if the file appears to be an MCT int8 export, False otherwise
    """
    # Heuristic 1: filename contains int8
    name = os.path.basename(onnx_path).lower()
    if "int8" not in name:
        return False

    # Heuristic 2: file contains MCT quantizer op signatures
    # MCT ONNX files contain "ActivationPOTQuantizer" or "mct_quantizers" strings
    try:
        with open(onnx_path, "rb") as f:
            content = f.read(50000)   # read first 50KB for signature check
        if b"mct_quantizers" in content or b"ActivationPOT" in content:
            return True
        # If no MCT signature but filename has int8, still attempt conversion
        return True
    except Exception:
        return True   # attempt conversion if we can't determine


# =============================================================================
# STEP 2: Run imxconv-pt to compile ONNX → packerOut.zip
# =============================================================================

def compile_for_imx500(onnx_path, output_dir=None, no_input_persistency=True):
    """
    Run Sony's imxconv-pt compiler to convert an MCT int8 ONNX model
    into the intermediate compiled format (packerOut.zip) for IMX500.

    This step runs on your LAPTOP — it is compute-intensive and can take
    several minutes per model.

    Args:
        onnx_path             : path to MCT-exported int8 .onnx file
        output_dir            : directory for compiled output (auto-named if None)
        no_input_persistency  : recommended True for optimal IMX500 memory usage
                                (disables input tensor in output, saves ~20% memory)

    Returns:
        output_dir  : path to the directory containing packerOut.zip
        success     : bool
    """
    onnx_path = os.path.abspath(onnx_path)
    model_name = os.path.basename(onnx_path).replace(".onnx", "")

    if output_dir is None:
        output_dir = os.path.join(COMPILED_DIR, model_name)

    os.makedirs(output_dir, exist_ok=True)

    # Check if already compiled (allows resuming without re-running)
    packer_zip = os.path.join(output_dir, "packerOut.zip")
    if os.path.exists(packer_zip):
        size_kb = os.path.getsize(packer_zip) / 1024
        print(f"  Already compiled → {packer_zip}  ({size_kb:.0f} KB)  [skipping]")
        return output_dir, True

    # Build imxconv-pt command
    # imxconv-pt compiles a quantized ONNX to Sony's internal format
    # --no-input-persistency: Sony recommendation for production deployment
    #   (reduces on-chip memory usage, disables debug input tensor)
    cmd = [
        "imxconv-pt",
        "-i", onnx_path,       # input ONNX file (must be MCT int8 export)
        "-o", output_dir,      # output directory for packerOut.zip
        "--overwrite-output",
    ]

    if no_input_persistency:
        cmd.append("--no-input-persistency")

    print(f"\n  Running: {' '.join(cmd)}")
    print(f"  (This takes 2-10 minutes...)\n")

    try:
        result = subprocess.run(
            cmd,
            capture_output=False,   # show live output so you can see progress
            text=True,
            timeout=1200,           # 20 minute timeout
        )

        if result.returncode != 0:
            print(f"\n  ERROR: imxconv-pt failed (return code {result.returncode})")
            return output_dir, False

        # Verify packerOut.zip was created
        if not os.path.exists(packer_zip):
            print(f"\n  ERROR: packerOut.zip not found after conversion.")
            print(f"  Expected at: {packer_zip}")
            return output_dir, False

        size_kb = os.path.getsize(packer_zip) / 1024
        print(f"\n  ✓ Compiled → {packer_zip}  ({size_kb:.0f} KB)")
        return output_dir, True

    except subprocess.TimeoutExpired:
        print(f"\n  ERROR: Conversion timed out after 20 minutes.")
        return output_dir, False

    except FileNotFoundError:
        print(f"\n  ERROR: imxconv-pt not found. Install with: pip install edge-mdt")
        return output_dir, False

    except Exception as e:
        print(f"\n  ERROR: {e}")
        return output_dir, False


# =============================================================================
# STEP 3 INSTRUCTIONS: Print Raspberry Pi commands for the final packaging step
# =============================================================================

def print_raspberry_pi_commands(compiled_results):
    """
    Print the exact commands to run on the Raspberry Pi to complete
    the RPK packaging (Step 3 — mandatory on-device step).

    The Raspberry Pi packaging step (imx500-package.sh) must run on the Pi
    because it calls hardware-specific tools that only run on ARM.

    Args:
        compiled_results : list of (model_name, packer_zip_path) tuples
    """
    print(f"\n{'='*62}")
    print(f"  STEP 3: Raspberry Pi Packaging Commands")
    print(f"  Run these on your Raspberry Pi (NOT on your laptop)")
    print(f"{'='*62}\n")

    print("  # ── On your Raspberry Pi ────────────────────────────────\n")
    print("  # Step 3a: Install packaging tools (run once)")
    print("  sudo apt update")
    print("  sudo apt install imx500-tools\n")

    print("  # Step 3b: Create output directory")
    print("  mkdir -p ~/imx500_rpk\n")

    for model_name, packer_zip_path in compiled_results:
        rpk_name = model_name.replace("_int8", "").replace("_ptq", "").replace("_qat", "")
        rpk_dir  = f"~/imx500_rpk/{model_name}"
        print(f"  # ── {model_name} ──")
        print(f"  # First copy packerOut.zip to the Pi:")
        print(f"  scp {packer_zip_path} pi@<raspberry_pi_ip>:~/imx500_compiled/")
        print(f"  # Then on the Pi:")
        print(f"  mkdir -p {rpk_dir}")
        print(f"  imx500-package.sh -i ~/imx500_compiled/packerOut.zip -o {rpk_dir}")
        print(f"  # Output: {rpk_dir}/network.rpk")
        print()

    print(f"  # ── Update imx500_deployment.py with your RPK path ──")
    print(f'  # Change MODEL_PATH = "/path/to/network.rpk"')
    print(f"  # Then run: python imx500_deployment.py\n")

    print(f"{'='*62}")


# =============================================================================
# STEP 4 INSTRUCTIONS: Update imx500_deployment.py
# =============================================================================

def print_deployment_instructions(compiled_results):
    """
    Print instructions for updating imx500_deployment.py with the new RPK path.
    """
    print(f"\n{'='*62}")
    print(f"  STEP 4: Deployment")
    print(f"{'='*62}\n")
    print(f"  After Step 3 creates network.rpk on the Raspberry Pi:")
    print(f"  Update MODEL_PATH in imx500_deployment.py:\n")

    for model_name, _ in compiled_results:
        rpk_path = f"~/imx500_rpk/{model_name}/network.rpk"
        print(f"    # {model_name}:")
        print(f'    MODEL_PATH = "{rpk_path}"\n')

    print(f"  Then run on the Raspberry Pi with IMX500 camera connected:")
    print(f"    python imx500_deployment.py\n")


# =============================================================================
# SUMMARY: Print model size comparison
# =============================================================================

def print_size_summary(compiled_results):
    """
    Print a table showing ONNX → packerOut.zip size reduction.
    The packerOut.zip size approximates the final RPK size.
    """
    if not compiled_results:
        return

    print(f"\n{'='*62}")
    print(f"  MODEL SIZE SUMMARY")
    print(f"{'='*62}")
    print(f"  {'Model':<45} {'ONNX':>8} {'Compiled':>10}")
    print(f"  {'─'*45} {'─'*8} {'─'*10}")

    for model_name, packer_zip_path in compiled_results:
        onnx_path = os.path.join(EXPORT_DIR, f"{model_name}.onnx")
        onnx_mb   = os.path.getsize(onnx_path) / 1024**2 if os.path.exists(onnx_path) else 0
        zip_kb    = os.path.getsize(packer_zip_path) / 1024 if os.path.exists(packer_zip_path) else 0
        print(f"  {model_name:<45} {onnx_mb:>6.2f}MB  {zip_kb:>8.0f}KB")

    print(f"\n  Note: Final .rpk size on the Pi will be similar to Compiled size.")
    print(f"  The IMX500 actually stores weights as true int8 in the .rpk —")
    print(f"  this is where the 4× compression vs fp32 is realised.\n")


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Convert MCT int8 ONNX models to IMX500 RPK format"
    )
    parser.add_argument(
        "--onnx",
        type=str,
        default=None,
        help="Path to a specific MCT int8 .onnx file to convert",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Convert all int8 ONNX files in the exports/ directory",
    )
    parser.add_argument(
        "--show_pi_commands",
        action="store_true",
        default=True,
        help="Print the Raspberry Pi packaging commands after conversion",
    )
    parser.add_argument(
        "--keep_input_persistency",
        action="store_true",
        default=False,
        help="Keep input tensor in output (not recommended — uses more memory)",
    )
    args = parser.parse_args()

    if not args.onnx and not args.all:
        parser.error("Specify --onnx <path> or --all")

    # Check imxconv-pt is available
    if not check_imxconv_installed():
        return

    # Collect ONNX files to convert
    if args.all:
        all_onnx = sorted(glob.glob(os.path.join(EXPORT_DIR, "*.onnx")))
        onnx_files = [f for f in all_onnx if is_int8_mct_onnx(f)]
        skipped    = [f for f in all_onnx if not is_int8_mct_onnx(f)]

        print(f"\nFound {len(onnx_files)} int8 ONNX files to convert:")
        for f in onnx_files:
            size_mb = os.path.getsize(f) / 1024**2
            print(f"  {os.path.basename(f):<55} ({size_mb:.2f} MB)")

        if skipped:
            print(f"\nSkipping {len(skipped)} non-int8 files (fp32/fp16 not supported by IMX500):")
            for f in skipped:
                print(f"  {os.path.basename(f)}")
    else:
        if not os.path.exists(args.onnx):
            print(f"ERROR: File not found: {args.onnx}")
            return
        if not is_int8_mct_onnx(args.onnx):
            print(f"WARNING: {args.onnx} may not be an MCT int8 model.")
            print(f"Only MCT int8 ONNX files are compatible with the IMX500.")
            print(f"Attempting conversion anyway...\n")
        onnx_files = [args.onnx]

    if not onnx_files:
        print("\nNo int8 ONNX files found. Run quantize.py first:")
        print("  python quantize.py --step ptq --checkpoint checkpoints/picosam3_baseline_best.pth")
        return

    # Convert each model
    no_input_persistency = not args.keep_input_persistency
    compiled_results     = []

    print(f"\n{'='*62}")
    print(f"  Converting {len(onnx_files)} model(s) for IMX500")
    print(f"  --no-input-persistency: {no_input_persistency}")
    print(f"{'='*62}")

    for onnx_path in onnx_files:
        model_name = os.path.basename(onnx_path).replace(".onnx", "")
        print(f"\n[{onnx_files.index(onnx_path)+1}/{len(onnx_files)}] {model_name}")

        output_dir, success = compile_for_imx500(
            onnx_path,
            no_input_persistency=no_input_persistency,
        )

        if success:
            packer_zip = os.path.join(output_dir, "packerOut.zip")
            compiled_results.append((model_name, packer_zip))
            print(f"  ✓ Success")
        else:
            print(f"  ✗ Failed — check error above")

    # Print summaries
    print(f"\n{'='*62}")
    print(f"  Conversion complete: {len(compiled_results)}/{len(onnx_files)} succeeded")
    print(f"{'='*62}")

    if compiled_results:
        print_size_summary(compiled_results)

        if args.show_pi_commands:
            print_raspberry_pi_commands(compiled_results)
            print_deployment_instructions(compiled_results)

    print(f"\nNext step: Copy packerOut.zip files to your Raspberry Pi")
    print(f"and run the imx500-package.sh commands shown above.\n")


if __name__ == "__main__":
    main()