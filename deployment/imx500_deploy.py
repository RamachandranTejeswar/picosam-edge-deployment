import os
import time
import argparse
import numpy as np
import cv2

# Picamera2 and IMX500 — only available on Raspberry Pi
try:
    from picamera2 import Picamera2, CompletedRequest
    from picamera2.devices import IMX500
    from picamera2.devices.imx500 import NetworkIntrinsics
except ImportError:
    raise ImportError(
        "picamera2 not found. This script must run on a Raspberry Pi.\n"
        "Install with: pip install picamera2"
    )


# =============================================================================
# CONFIG
# =============================================================================

# Display window settings — matches imx500_deployment.py from the paper repo
WINDOW_NAME  = "PicoSAM3 — IMX500 Segmentation"
DISPLAY_SIZE = (640, 480)         # preview window size in pixels

# Sensor full resolution — Sony IMX500 native resolution
SENSOR_W = 4056
SENSOR_H = 3040

# Recording settings
RECORD_FPS = 30.0                 # output video FPS

# ROI update throttle — prevents flooding the sensor with ROI changes
# on every mouse move (matches imx500_deployment.py)
ROI_UPDATE_INTERVAL = 0.15        # seconds

# Mask overlay colour: (B, G, R) — green tint on segmented region
MASK_COLOR = (0, 200, 0)
MASK_ALPHA = 0.45                 # overlay opacity (0=transparent, 1=opaque)

# Benchmark config
BENCHMARK_FRAMES = 200            # number of frames to time for FPS measurement


latest_mask   = None    # binary uint8 mask (96×96) from last inference
latest_frame  = None    # BGR frame resized to DISPLAY_SIZE
last_request  = None    # last CompletedRequest (needed for get_roi_scaled)

# ROI state — updated by mouse callback, applied to sensor via apply_roi()
roi_x = 0
roi_y = 0
roi_w = SENSOR_W
roi_h = SENSOR_H

# Mouse drag state for interactive ROI selection
dragging   = False
drag_start = (0, 0)
drag_end   = (0, 0)

last_roi_update = 0.0

# IMX500 and camera handles — set in main()
imx500 = None
picam2 = None

# Stats
frame_count     = 0
inference_times = []


def apply_roi(force=False):

    global last_roi_update
    now = time.time()
    if not force and now - last_roi_update < ROI_UPDATE_INTERVAL:
        return

    # Clamp to valid sensor bounds
    rx = max(0, min(roi_x, SENSOR_W - roi_w))
    ry = max(0, min(roi_y, SENSOR_H - roi_h))
    rw = max(64, min(roi_w, SENSOR_W))   # minimum 64px to avoid degenerate ROI
    rh = max(64, min(roi_h, SENSOR_H))

    imx500.set_inference_roi_abs((rx, ry, rw, rh))
    last_roi_update = now


def reset_roi():
    
    global roi_x, roi_y, roi_w, roi_h
    roi_x, roi_y = 0, 0
    roi_w, roi_h = SENSOR_W, SENSOR_H
    apply_roi(force=True)
    print("  ROI reset to full frame")


# =============================================================================
# MOUSE CALLBACK
# From imx500_deployment.py — converts display pixel coordinates to sensor
# pixel coordinates and updates the inference ROI on button release.
# =============================================================================

def mouse_callback(event, x, y, flags, param):

    global dragging, drag_start, drag_end
    global roi_x, roi_y, roi_w, roi_h

    if event == cv2.EVENT_LBUTTONDOWN:
        dragging   = True
        drag_start = (x, y)
        drag_end   = (x, y)

    elif event == cv2.EVENT_MOUSEMOVE and dragging:
        drag_end = (x, y)    # update rubber-band rectangle while dragging

    elif event == cv2.EVENT_LBUTTONUP:
        dragging = False
        drag_end = (x, y)

        # Sort corners so direction of drag doesn't matter
        x0, y0 = drag_start
        x1, y1 = drag_end
        dx0, dx1 = sorted([x0, x1])
        dy0, dy1 = sorted([y0, y1])

        # Scale display coords → sensor coords
        sx = int(dx0 * SENSOR_W / DISPLAY_SIZE[0])
        sy = int(dy0 * SENSOR_H / DISPLAY_SIZE[1])
        sw = int((dx1 - dx0) * SENSOR_W / DISPLAY_SIZE[0])
        sh = int((dy1 - dy0) * SENSOR_H / DISPLAY_SIZE[1])

        # Only apply if the drag was large enough to be intentional
        if sw >= 64 and sh >= 64:
            roi_x, roi_y, roi_w, roi_h = sx, sy, sw, sh
            apply_roi(force=True)
            print(f"  ROI set: sensor ({sx},{sy}) {sw}×{sh}px")
        else:
            print("  ROI too small — drag a larger box")


# =============================================================================
# CAMERA CALLBACK
# Runs in Picamera2's internal thread on every captured frame.
# Reads the inference output from the frame metadata and stores it globally
# so the main display loop can pick it up.
# =============================================================================

def segmentation_callback(request: CompletedRequest):

    global latest_mask, latest_frame, last_request, frame_count, inference_times

    t0 = time.perf_counter()

    # Get the raw output tensor from the IMX500 metadata
    # Returns None if no inference result is available yet (first few frames)
    outputs = imx500.get_outputs(request.get_metadata())

    if outputs is None:
        return
    
    metadata = request.get_metadata()
    inference_time_ms = imx500.get_inference_time(metadata)

    logits = outputs[0]


    if logits.ndim == 4:
        logits = logits[0, 0]
    elif logits.ndim == 3:
        logits = logits[0]
    elif logits.ndim == 1:
        side = int(np.sqrt(logits.size))
        logits = logits.reshape(side, side)

    # Binary mask: 255 where the model predicts "object", 0 elsewhere
    mask = (logits > 0.2).astype(np.uint8) * 255

    # Capture the RGB frame and convert to BGR for OpenCV display
    frame = request.make_array("main")
    if frame.shape[2] == 4:
        frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
    else:
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    latest_mask  = mask
    latest_frame = cv2.resize(frame, DISPLAY_SIZE)
    last_request = request

    # Track timing for FPS/latency stats
    inference_times.append({
        "ondevice_ms": inference_time_ms,
        "host_ms":     (time.perf_counter() - t0) * 1000,
    })
    
    frame_count += 1


# =============================================================================
# OVERLAY RENDERING
# =============================================================================

def render_overlay(frame, mask, request, show_stats=True):

    overlay = frame.copy()

    # ── Scale mask to ROI region and apply coloured overlay ──────────────────

    try:
        rx, ry, rw, rh = imx500.get_roi_scaled(request)
        rw = max(1, min(rw, DISPLAY_SIZE[0] - rx))
        rh = max(1, min(rh, DISPLAY_SIZE[1] - ry))

        # Resize the 96×96 model output mask to match the ROI region on screen
        roi_mask = cv2.resize(mask, (rw, rh), interpolation=cv2.INTER_NEAREST)
        mask_bin = roi_mask > 0

        # Apply colour tint where mask is active
        # Each channel separately to support custom MASK_COLOR
        for c, color_val in enumerate(MASK_COLOR):
            channel = overlay[ry:ry+rh, rx:rx+rw, c].astype(np.float32)
            channel = np.where(
                mask_bin,
                np.clip(channel * (1 - MASK_ALPHA) + color_val * MASK_ALPHA, 0, 255),
                channel
            )
            overlay[ry:ry+rh, rx:rx+rw, c] = channel.astype(np.uint8)

        # Draw ROI bounding box in green
        cv2.rectangle(overlay, (rx, ry), (rx+rw, ry+rh), (0, 255, 0), 2)

    except Exception:
        # get_roi_scaled can fail on the first frame — skip overlay gracefully
        pass

    # ── Draw rubber-band rectangle while user is dragging ────────────────────
    if dragging:
        cv2.rectangle(overlay, drag_start, drag_end, (0, 255, 255), 2)

    # ── Stats overlay ─────────────────────────────────────────────────────────
    if show_stats and len(inference_times) > 10:
        recent = inference_times[-30:]
        fps    = 1.0 / (sum(recent) / len(recent)) if recent else 0
        cv2.putText(
            overlay,
            f"FPS: {fps:.1f}  Frames: {frame_count}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA
        )
        cv2.putText(
            overlay,
            "Drag to set ROI  |  R=reset  |  S=save  |  ESC=quit",
            (10, DISPLAY_SIZE[1] - 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA
        )

    return overlay


# =============================================================================
# BENCHMARK MODE
# =============================================================================

def run_benchmark(n_frames=BENCHMARK_FRAMES):
    print(f"\n  Benchmarking over {n_frames} frames...")
    start = time.time()

    while frame_count < n_frames:
        time.sleep(0.005)

    elapsed = time.time() - start

    ondevice = [t["ondevice_ms"] for t in inference_times[:n_frames] if t["ondevice_ms"] is not None]
    host     = [t["host_ms"]     for t in inference_times[:n_frames]]

    print(f"\n{'='*50}")
    print(f"  BENCHMARK RESULTS ({n_frames} frames)")
    print(f"{'='*50}")
    print(f"  Total time                     : {elapsed:.2f}s")
    print(f"  On-device latency (IMX500 DSP) : {np.mean(ondevice):.2f} ms  ? use this for profiling")
    print(f"  Host callback time             : {np.mean(host):.2f} ms  (includes USB + overhead)")
    print(f"  Throughput                     : {n_frames/elapsed:.1f} FPS")
    print(f"  p95 on-device                  : {np.percentile(ondevice, 95):.2f} ms")
    print(f"{'='*50}\n")


# =============================================================================
# MAIN
# =============================================================================

def main():
    global imx500, picam2

    parser = argparse.ArgumentParser(
        description="PicoSAM3 real-time segmentation on IMX500"
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to network.rpk (produced by imx500-package.sh on the Pi)"
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without display window (useful over SSH)"
    )
    parser.add_argument(
        "--record",
        action="store_true",
        help="Record overlay video to imx500_output.mp4"
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help=f"Run {BENCHMARK_FRAMES}-frame benchmark and print stats, then exit"
    )
    args = parser.parse_args()

    # ── Validate RPK path ─────────────────────────────────────────────────────
    if not os.path.exists(args.model):
        print(f"ERROR: RPK file not found: {args.model}")
        print(f"Run imx500-package.sh on the Pi first, then copy network.rpk here.")
        return

    print(f"\n{'='*62}")
    print(f"  PicoSAM3 IMX500 Deployment")
    print(f"  Model : {args.model}")
    print(f"  Mode  : {'headless' if args.headless else 'display'}"
          + (" + recording" if args.record else "")
          + (" + benchmark" if args.benchmark else ""))
    print(f"{'='*62}\n")

    # ── Initialise IMX500 sensor ──────────────────────────────────────────────
    # IMX500() loads the .rpk into the sensor firmware.
    # This takes a few seconds as the firmware flashes the neural network
    # weights into the sensor's on-chip SRAM.
    print("  Loading RPK into IMX500 sensor (may take ~10s)...")
    imx500 = IMX500(args.model)

    # Set task type so Picamera2 knows how to interpret the output tensor
    intr      = imx500.network_intrinsics or NetworkIntrinsics()
    intr.task = "segmentation"
    intr.update_with_defaults()

    # ── Initialise camera ─────────────────────────────────────────────────────
    picam2 = Picamera2(imx500.camera_num)

    # Create preview configuration — buffer_count=8 avoids dropped frames
    # FrameRate is set from the model's intrinsics (the .rpk encodes the rate
    # the model was compiled for)
    config = picam2.create_preview_configuration(
        controls    = {"FrameRate": intr.inference_rate},
        buffer_count = 8,
    )

    # Register our callback — fires on every captured frame
    picam2.pre_callback = segmentation_callback

    # Start camera (show_preview=False — we render our own overlay window)
    picam2.start(config, show_preview=False)
    print("  Camera started ✓")

    # Apply initial full-frame ROI
    apply_roi(force=True)

    # ── Set up video writer if recording ──────────────────────────────────────
    video_writer = None
    if args.record:
        fourcc       = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(
            "imx500_output.mp4", fourcc, RECORD_FPS, DISPLAY_SIZE
        )
        print(f"  Recording to imx500_output.mp4  ({RECORD_FPS} FPS)")

    # ── Set up display window ─────────────────────────────────────────────────
    if not args.headless:
        cv2.namedWindow(WINDOW_NAME)
        #cv2.setMouseCallback(WINDOW_NAME, mouse_callback)/
        print(f"  Display window open — drag to set ROI, ESC to quit\n")
    else:
        print(f"  Running headless — press Ctrl+C to stop\n")

    # ── Benchmark mode ────────────────────────────────────────────────────────
    if args.benchmark:
        run_benchmark()
        picam2.stop()
        return

    # ── Main display loop ─────────────────────────────────────────────────────
    last_save_time = 0.0

    try:
        while True:
            # Wait for first frame to arrive
            if latest_frame is None or latest_mask is None:
                time.sleep(0.005)
                continue

            # Build overlay frame
            overlay = render_overlay(
                latest_frame, latest_mask, last_request,
                show_stats=not args.headless,
            )

            # Write to video file
            if video_writer is not None:
                video_writer.write(overlay)

            if not args.headless:
                cv2.imshow(WINDOW_NAME, overlay)

                key = cv2.waitKey(1) & 0xFF

                if key in (27, ord('q')):
                    # ESC or Q — quit
                    print("\n  Quitting...")
                    break

                elif key == ord('r'):
                    # R — reset ROI to full frame
                    reset_roi()

                elif key == ord('s'):
                    # S — save current frame as PNG
                    now = time.time()
                    if now - last_save_time > 1.0:   # debounce 1s
                        fname = f"imx500_capture_{int(now)}.png"
                        cv2.imwrite(fname, overlay)
                        print(f"  Saved: {fname}")
                        last_save_time = now
            else:
                # Headless — just print periodic stats
                if frame_count > 0 and frame_count % 100 == 0:
                    recent = inference_times[-30:]
                    fps    = 1.0 / (sum(recent) / len(recent)) if recent else 0
                    print(f"  Frame {frame_count:5d}  |  FPS: {fps:.1f}")

    except KeyboardInterrupt:
        print("\n  Stopped by user")

    finally:
        # ── Clean up ──────────────────────────────────────────────────────────
        if video_writer is not None:
            video_writer.release()
            print(f"  Video saved: imx500_output.mp4")

        if not args.headless:
            cv2.destroyAllWindows()

        picam2.stop()
        print(f"  Camera stopped. Total frames: {frame_count}")

        # Print final stats
        if inference_times:
            print(f"\n  Session stats:")
            print(f"    Mean callback : {np.mean(inference_times)*1000:.2f} ms")
            print(f"    Throughput    : {frame_count / (sum(inference_times)):.1f} FPS (callback)")


if __name__ == "__main__":
    main()
