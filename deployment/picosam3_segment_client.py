
import argparse
import base64
import time
import sys
import json
import os

from PIL import Image
import numpy as np
import cv2
import requests

DEVICE_IP   = "10.10.10.1"
RPC_PORT    = 80
IMAGE_SIZE  = 96


def call_rpc(session, device_ip, method, params=None):
    """Call RPC method on the board."""
    url     = f"http://{device_ip}:{RPC_PORT}/jsonrpc"
    payload = {"id": 1, "jsonrpc": "2.0", "method": method}
    if params:
        payload["params"] = [params]
    try:
        resp = session.post(url, json=payload, timeout=10)
        return resp.json()
    except Exception as e:
        print(f"RPC error: {e}")
        return None

def decode_result(result):
    width  = result["width"]
    height = result["height"]

    # Decode RGB image — same as segment_objects_client.py
    image_data = base64.b64decode(result["image"])
    im = Image.frombytes('RGB', (width, height), image_data, 'raw')
    image_bgr = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)

    # Decode binary mask
    mask_data = base64.b64decode(result["mask"])
    mask_arr  = np.frombuffer(mask_data, dtype=np.uint8).reshape(height, width)

    inference_us = result.get("inference_us", 0)

    return image_bgr, mask_arr, inference_us

def overlay_mask(frame, mask, alpha=0.5, color=(0, 255, 0)):

    colored_mask = np.zeros_like(frame)
    colored_mask[mask > 127] = color

    result     = frame.copy()
    mask_bool  = mask > 127
    result[mask_bool] = cv2.addWeighted(
        frame, 1 - alpha, colored_mask, alpha, 0)[mask_bool]

    contours, _ = cv2.findContours(
        (mask > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(result, contours, -1, color, 1)

    return result


def draw_stats(frame, inference_us, fps, latency_buf, model_name="PicoSAM3 baseline"):

    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 80), (0, 0, 0), -1)

    font   = cv2.FONT_HERSHEY_SIMPLEX
    color  = (0, 255, 0)
    scale  = 0.45
    thick  = 1

    inf_ms = inference_us / 1000.0
    avg_ms = np.mean(latency_buf) if latency_buf else 0

    lines = [
        f"Edge TPU inference: {inf_ms:.2f} ms  |  FPS: {fps:.1f}",
        f"Avg inference: {avg_ms:.2f} ms  |  Input: {IMAGE_SIZE}x{IMAGE_SIZE}",
        f"Model: {model_name} (INT8 Edge TPU)  |  Q to quit, S to save",
    ]
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (8, 18 + i * 20), font, scale, color, thick)

    return frame


def main():
    parser = argparse.ArgumentParser(description="PicoSAM3 Coral Dev Board Micro Demo")
    parser.add_argument("--device_ip", default=DEVICE_IP,
                        help=f"Board IP address (default: {DEVICE_IP})")
    parser.add_argument("--save_dir", default=".",
                        help="Directory to save frames")
    parser.add_argument("--model", default="unknown", help="Path to model file for size reporting")
    args = parser.parse_args()

    print(f"\nConnecting to Coral Dev Board Micro at {args.device_ip}...")

    session = requests.Session()

    # Test connection
    resp = call_rpc(session, args.device_ip, "segment_from_camera")
    if not resp or "result" not in resp:
        print(f"ERROR: Cannot connect to board at {args.device_ip}")
        print("Make sure the board is connected and PicoSAM3 firmware is flashed.")
        sys.exit(1)

    print("Connected! Starting live segmentation demo...")
    print("Press Q to quit, S to save frame\n")

    # Print model metrics
    result = resp["result"]
    width  = result["width"]
    height = result["height"]

    # Model file size
    model_path   = args.model if hasattr(args, 'model') else 'unknown'
    edgetpu_size = os.path.getsize(model_path) if os.path.exists(model_path) else 0

    # Buffer sizes (INT8 = 1 byte per element)
    input_buf  = width * height * 3      # (96, 96, 3) INT8
    output_buf = width * height * 1      # (96, 96, 1) INT8
    total_mem  = edgetpu_size + input_buf + output_buf

    print(f"\n{'='*50}")
    print(f"  MODEL METRICS")
    print(f"{'='*50}")
    print(f"  Model size     : {edgetpu_size/1024:.2f} KB")
    print(f"  Input buffer   : {input_buf} bytes ({input_buf/1024:.2f} KB)")
    print(f"  Output buffer  : {output_buf} bytes ({output_buf/1024:.2f} KB)")
    print(f"  Total memory   : {total_mem/1024:.2f} KB")
    print(f"{'='*50}\n")
    model_name = os.path.basename(args.model).replace('_int8_edgetpu.tflite', '')

    latency_buf = []
    fps_timer   = time.time()
    fps         = 0.0
    frame_count = 0
    save_count  = 0

    cv2.namedWindow("PicoSAM3 — Edge TPU Segmentation", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("PicoSAM3 — Edge TPU Segmentation", 960, 480)

    while True:
        t0   = time.time()
        resp = call_rpc(session, args.device_ip, "segment_from_camera")
        t1   = time.time()

        if not resp or "result" not in resp:
            print("ERROR: Failed to get frame from board")
            time.sleep(0.1)
            continue

        result = resp["result"]
        frame, mask, inference_us = decode_result(result)

        # Track latency
        latency_buf.append(inference_us / 1000.0)
        if len(latency_buf) > 100:
            latency_buf.pop(0)

        # FPS
        frame_count += 1
        if frame_count % 10 == 0:
            fps       = 10.0 / (time.time() - fps_timer)
            fps_timer = time.time()


        # Scale up for display
        display_size = 480
        frame_large  = cv2.resize(frame, (display_size, display_size), interpolation=cv2.INTER_LINEAR)
        mask_large   = cv2.resize(mask,  (display_size, display_size), interpolation=cv2.INTER_LINEAR)
        mask_large   = cv2.GaussianBlur(mask_large, (5, 5), 0)

        # Overlay
        # result_frame = overlay_mask(frame_large, mask_large)
        result_frame = overlay_mask(frame_large, mask_large, alpha=0.3)
        result_frame = draw_stats(result_frame, inference_us, fps, latency_buf, model_name)

        # Show mask separately
        mask_vis = cv2.applyColorMap(mask_large, cv2.COLORMAP_JET)

        # cv2.imshow("PicoSAM3 — Edge TPU Segmentation", result_frame)
        # cv2.imshow("Segmentation Mask", mask_vis)

        combined = np.hstack([result_frame, mask_vis])
        cv2.imshow("PicoSAM3 — Edge TPU Segmentation", combined)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break
        elif key == ord('s'):
            fname = f"{args.save_dir}/picosam3_frame_{save_count:04d}.png"
            mname = f"{args.save_dir}/picosam3_mask_{save_count:04d}.png"
            cv2.imwrite(fname, result_frame)
            cv2.imwrite(mname, mask_vis)
            print(f"Saved {fname}")
            save_count += 1

    cv2.destroyAllWindows()

    # Final stats
    if latency_buf:
        print(f"\n{'='*50}")
        print(f"Session Summary")
        print(f"{'='*50}")
        print(f"Frames captured  : {frame_count}")
        print(f"Avg inference    : {np.mean(latency_buf):.3f} ms")
        print(f"Min inference    : {np.min(latency_buf):.3f} ms")
        print(f"Max inference    : {np.max(latency_buf):.3f} ms")
        print(f"{'='*50}")


if __name__ == "__main__":
    main()