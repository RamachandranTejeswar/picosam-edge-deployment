
import os
import time
import argparse
import numpy as np
import cv2
import onnxruntime as ort

try:
    from picamera2 import Picamera2
except ImportError:
    raise ImportError("picamera2 not found. Must run on Raspberry Pi.")

# ── Config ────────────────────────────────────────────────────────────────────
DISPLAY_SIZE   = (640, 480)
IMAGE_SIZE     = 96
SENSOR_W       = 4056
SENSOR_H       = 3040
ROI_UPDATE_INTERVAL = 0.15
BENCHMARK_FRAMES    = 200
MASK_COLOR     = (0, 200, 0)
MASK_ALPHA     = 0.45

IMAGENET_MEAN  = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD   = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# ── Global state ──────────────────────────────────────────────────────────────
roi_x, roi_y   = 0, 0
roi_w, roi_h   = SENSOR_W, SENSOR_H
dragging       = False
drag_start     = (0, 0)
drag_end       = (0, 0)
frame_count    = 0
inference_times = []

picam2         = None
session        = None   # ONNX Runtime session
input_name     = None


def preprocess_crop(frame_bgr, rx, ry, rw, rh):

    crop = frame_bgr[ry:ry+rh, rx:rx+rw]
    crop = cv2.resize(crop, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
    crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    arr  = crop.astype(np.float32) / 255.0
    arr  = (arr - IMAGENET_MEAN) / IMAGENET_STD   # (96, 96, 3) HWC
    arr  = np.transpose(arr, (2, 0, 1))            # (3, 96, 96) CHW
    arr  = arr[np.newaxis, ...]                    # (1, 3, 96, 96) NCHW
    return arr


def run_inference(arr):
    logits = session.run(None, {input_name: arr})[0]   # (1, 1, 96, 96)
    return logits[0, 0]


def get_display_roi():
    rx = int(roi_x * DISPLAY_SIZE[0] / SENSOR_W)
    ry = int(roi_y * DISPLAY_SIZE[1] / SENSOR_H)
    rw = max(1, int(roi_w * DISPLAY_SIZE[0] / SENSOR_W))
    rh = max(1, int(roi_h * DISPLAY_SIZE[1] / SENSOR_H))
    return rx, ry, rw, rh


def mouse_callback(event, x, y, flags, param):
    global dragging, drag_start, drag_end, roi_x, roi_y, roi_w, roi_h

    if event == cv2.EVENT_LBUTTONDOWN:
        dragging   = True
        drag_start = (x, y)
        drag_end   = (x, y)

    elif event == cv2.EVENT_MOUSEMOVE and dragging:
        drag_end = (x, y)

    elif event == cv2.EVENT_LBUTTONUP:
        dragging = False
        drag_end = (x, y)
        x0, y0   = drag_start
        x1, y1   = drag_end
        dx0, dx1 = sorted([x0, x1])
        dy0, dy1 = sorted([y0, y1])
        sw = int((dx1 - dx0) * SENSOR_W / DISPLAY_SIZE[0])
        sh = int((dy1 - dy0) * SENSOR_H / DISPLAY_SIZE[1])
        if sw >= 64 and sh >= 64:
            roi_x = int(dx0 * SENSOR_W / DISPLAY_SIZE[0])
            roi_y = int(dy0 * SENSOR_H / DISPLAY_SIZE[1])
            roi_w = sw
            roi_h = sh
            print(f"  ROI set: sensor ({roi_x},{roi_y}) {roi_w}×{roi_h}px")


def main():
    global picam2, session, input_name, frame_count

    parser = argparse.ArgumentParser(
        description="PicoSAM3 inference on Raspberry Pi CPU (Scenario 2)"
    )
    parser.add_argument("--model",     type=str, required=True,
                        help="Path to ONNX model (fp32 or int8)")
    parser.add_argument("--headless",  action="store_true")
    parser.add_argument("--record",    action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()

    # ── Load ONNX model ───────────────────────────────────────────────────────
    print(f"\n  Loading ONNX model: {args.model}")
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    # Use CPU only — Pi does not have CUDA
    session    = ort.InferenceSession(args.model, sess_options,
                                      providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    print(f"  Model loaded ✓  input: {session.get_inputs()[0].shape}")

    # ── Start camera as plain camera (no RPK, no IMX500 neural processor) ─────
    picam2 = Picamera2()
    config = picam2.create_preview_configuration(
        main={"size": DISPLAY_SIZE, "format": "RGB888"},
        buffer_count=4,
    )
    picam2.start(config)
    print("  Camera started (plain capture mode — no IMX500 inference) ✓\n")

    # ── Set up display ────────────────────────────────────────────────────────
    if not args.headless:
        cv2.namedWindow("PicoSAM3 — Pi CPU Inference")
        cv2.setMouseCallback("PicoSAM3 — Pi CPU Inference", mouse_callback)

    video_writer = None
    if args.record:
        fourcc       = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(
            "pi_cpu_output.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 10.0, DISPLAY_SIZE
        )

    # ── Main loop ─────────────────────────────────────────────────────────────
    print("  Running inference on Pi CPU...")
    try:
        while True:
            # Capture frame from camera (plain RGB — no IMX500 processing)
            frame_rgb = picam2.capture_array("main")   # (H, W, 3) RGB
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            display   = cv2.resize(frame_bgr, DISPLAY_SIZE)

            # Get display-space ROI
            rx, ry, rw, rh = get_display_roi()

            # ── Inference on Pi CPU ───────────────────────────────────────────
            t0  = time.perf_counter()
            arr = preprocess_crop(display, rx, ry, rw, rh)
            logits = run_inference(arr)              # (96, 96) float32
            t1  = time.perf_counter()

            lat_ms = (t1 - t0) * 1000
            inference_times.append(lat_ms)
            frame_count += 1

            # ── Build overlay ─────────────────────────────────────────────────
            mask     = (logits > 0.0).astype(np.uint8) * 255
            roi_mask = cv2.resize(mask, (rw, rh), interpolation=cv2.INTER_NEAREST)
            overlay  = display.copy()
            mask_bin = roi_mask > 0

            for c, cv in enumerate(MASK_COLOR):
                ch = overlay[ry:ry+rh, rx:rx+rw, c].astype(np.float32)
                ch = np.where(mask_bin,
                              np.clip(ch * (1-MASK_ALPHA) + cv * MASK_ALPHA, 0, 255), ch)
                overlay[ry:ry+rh, rx:rx+rw, c] = ch.astype(np.uint8)

            cv2.rectangle(overlay, (rx, ry), (rx+rw, ry+rh), (0, 255, 0), 2)

            if dragging:
                cv2.rectangle(overlay, drag_start, drag_end, (0, 255, 255), 2)

            # Stats text
            if len(inference_times) > 5:
                recent = inference_times[-30:]
                avg_ms = sum(recent) / len(recent)
                fps    = 1000.0 / avg_ms if avg_ms > 0 else 0
                cv2.putText(overlay,
                    f"Pi CPU | {avg_ms:.1f}ms | {fps:.1f} FPS",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2, cv2.LINE_AA)

            if video_writer:
                video_writer.write(overlay)

            if args.benchmark and frame_count >= BENCHMARK_FRAMES:
                break

            if not args.headless:
                cv2.imshow("PicoSAM3 — Pi CPU Inference", overlay)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord('q')):
                    break
                elif key == ord('r'):
                    roi_x, roi_y, roi_w, roi_h = 0, 0, SENSOR_W, SENSOR_H
                    print("  ROI reset")

    except KeyboardInterrupt:
        print("\n  Stopped")

    finally:
        if video_writer:
            video_writer.release()
        cv2.destroyAllWindows()
        picam2.stop()

        # ── Print benchmark summary ───────────────────────────────────────────
        if inference_times:
            times = np.array(inference_times)
            print(f"\n{'='*50}")
            print(f"  Pi CPU INFERENCE SUMMARY ({frame_count} frames)")
            print(f"{'='*50}")
            print(f"  Mean latency : {times.mean():.2f} ms")
            print(f"  Median       : {np.median(times):.2f} ms")
            print(f"  p95          : {np.percentile(times, 95):.2f} ms")
            print(f"  p99          : {np.percentile(times, 99):.2f} ms")
            print(f"  Throughput   : {1000/times.mean():.1f} FPS")
            print(f"{'='*50}\n")


if __name__ == "__main__":
    main()