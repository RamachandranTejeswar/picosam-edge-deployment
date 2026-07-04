import os
import time
import numpy as np
import csv

try:
    from pycoral.utils.edgetpu import make_interpreter
    PYCORAL_AVAILABLE = True
except ImportError:
    import tflite_runtime.interpreter as tflite
    PYCORAL_AVAILABLE = False

IMAGE_SIZE = 96
N_RUNS     = 200

MODELS = {
    'baseline_tf'    : 'exports_coral_tf/baseline_tf/baseline_tf_int8_edgetpu.tflite',
    'pruned_tf_p10'  : 'exports_coral_tf/pruned_tf_p10/pruned_tf_p10_int8_edgetpu.tflite',
    'pruned_tf_p20'  : 'exports_coral_tf/pruned_tf_p20/pruned_tf_p20_int8_edgetpu.tflite',
    'pruned_tf_p30'  : 'exports_coral_tf/pruned_tf_p30/pruned_tf_p30_int8_edgetpu.tflite',
}

# MACs from edgetpu_compiler logs (fill in from your logs)
MODEL_MACS = {
    'baseline_tf'  : 332.551e6,   # 332.551 M MACs from compiler log
    'pruned_tf_p10': 274.334e6,   # 274.334 M MACs
    'pruned_tf_p20': 0,           # fill in from p20 compiler log
    'pruned_tf_p30': 0,           # fill in from p30 compiler log
}

# INT8 mIoU from conversion script results
MODEL_MIOU = {
    'baseline_tf'  : 61.49,
    'pruned_tf_p10': 63.67,
    'pruned_tf_p20': 0.0,   # fill in
    'pruned_tf_p30': 0.0,   # fill in
}


def benchmark_model(name, model_path):
    print(f"\n{'='*55}")
    print(f"  Benchmarking: {name}")
    print(f"{'='*55}")

    if not os.path.exists(model_path):
        print(f"  SKIPPED — file not found: {model_path}")
        return None

    # Load
    if PYCORAL_AVAILABLE:
        interp = make_interpreter(model_path)
    else:
        interp = tflite.Interpreter(model_path)
    interp.allocate_tensors()

    in_d  = interp.get_input_details()[0]
    out_d = interp.get_output_details()[0]

    # Model file sizes
    int8_path    = model_path.replace('_edgetpu.tflite', '.tflite')
    edgetpu_path = model_path
    int8_mb      = os.path.getsize(int8_path)    / 1024**2 if os.path.exists(int8_path)    else 0
    edgetpu_mb   = os.path.getsize(edgetpu_path) / 1024**2 if os.path.exists(edgetpu_path) else 0

    # Input/output buffer sizes (bytes)
    input_buf_bytes  = np.prod(in_d['shape'])  * np.dtype(in_d['dtype']).itemsize
    output_buf_bytes = np.prod(out_d['shape']) * np.dtype(out_d['dtype']).itemsize

    # Warm up
    dummy = np.zeros(in_d['shape'], dtype=in_d['dtype'])
    interp.set_tensor(in_d['index'], dummy)
    for _ in range(20):
        interp.invoke()

    # Benchmark
    times = []
    for _ in range(N_RUNS):
        t0 = time.perf_counter()
        interp.invoke()
        times.append((time.perf_counter() - t0) * 1000)

    times = np.array(times)
    avg_ms = times.mean()
    macs   = MODEL_MACS.get(name, 0)

    results = {
        'model'              : name,
        'avg_latency_ms'     : round(avg_ms, 3),
        'std_latency_ms'     : round(times.std(), 3),
        'min_latency_ms'     : round(times.min(), 3),
        'max_latency_ms'     : round(times.max(), 3),
        'p95_latency_ms'     : round(np.percentile(times, 95), 3),
        'throughput_fps'     : round(1000 / avg_ms, 2),
        'macs'               : int(macs),
        'macs_per_ms'        : round(macs / avg_ms / 1e6, 2) if avg_ms > 0 else 0,
        'int8_model_mb'      : round(int8_mb, 3),
        'edgetpu_model_mb'   : round(edgetpu_mb, 3),
        'input_buffer_bytes' : input_buf_bytes,
        'output_buffer_bytes': output_buf_bytes,
        'total_buffer_bytes' : input_buf_bytes + output_buf_bytes,
        'input_dtype'        : in_d['dtype'].__name__,
        'output_dtype'       : out_d['dtype'].__name__,
        'input_shape'        : str(list(in_d['shape'])),
        'output_shape'       : str(list(out_d['shape'])),
        'miou_int8_pct'      : MODEL_MIOU.get(name, 0),
    }

    print(f"  Avg latency   : {results['avg_latency_ms']} ms")
    print(f"  Throughput    : {results['throughput_fps']} FPS")
    print(f"  MACs          : {macs/1e6:.3f} M")
    print(f"  MACs/ms       : {results['macs_per_ms']} M")
    print(f"  INT8 size     : {int8_mb:.3f} MB")
    print(f"  Edge TPU size : {edgetpu_mb:.3f} MB")
    print(f"  Input buffer  : {input_buf_bytes} bytes")
    print(f"  Output buffer : {output_buf_bytes} bytes")
    print(f"  INT8 mIoU     : {results['miou_int8_pct']}%")

    return results


def main():
    all_results = []

    for name, path in MODELS.items():
        r = benchmark_model(name, path)
        if r:
            all_results.append(r)

    if not all_results:
        print("No models benchmarked.")
        return

    # Save CSV
    csv_path = 'coral_benchmark_results.csv'
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
        writer.writeheader()
        writer.writerows(all_results)
    print(f"\n  Results saved → {csv_path}")

    # Print summary table
    print(f"\n{'='*75}")
    print(f"  CORAL EDGE TPU BENCHMARK SUMMARY")
    print(f"{'='*75}")
    print(f"  {'Model':<18} {'Latency':>10} {'FPS':>8} {'MACs/ms':>10} {'Size':>8} {'mIoU':>7}")
    print(f"  {'─'*18} {'─'*10} {'─'*8} {'─'*10} {'─'*8} {'─'*7}")
    for r in all_results:
        print(f"  {r['model']:<18} {r['avg_latency_ms']:>9.3f}ms "
              f"{r['throughput_fps']:>7.1f} "
              f"{r['macs_per_ms']:>9.2f}M "
              f"{r['int8_model_mb']:>7.2f}MB "
              f"{r['miou_int8_pct']:>6.2f}%")
    print(f"{'='*75}\n")


if __name__ == "__main__":
    main()