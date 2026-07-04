import onnxruntime as ort
import numpy as np
import time
import glob
import os

# Register MCT quantizer ops
try:
    import mct_quantizers
    sess_options = mct_quantizers.get_ort_session_options()
except Exception:
    sess_options = ort.SessionOptions()

models = glob.glob("exports/pruned_p10/*.onnx")
dummy = np.random.randn(1, 3, 96, 96).astype(np.float32)

for model_path in sorted(models):
    try:
        sess = ort.InferenceSession(
            model_path, 
            sess_options,
            providers=["CPUExecutionProvider"]
        )
        input_name = sess.get_inputs()[0].name
        
        if "fp16" in model_path:
            inp = dummy.astype(np.float16)
        else:
            inp = dummy
        
        # Warmup
        for _ in range(10):
            sess.run(None, {input_name: inp})
        
        # Time 100 runs
        t0 = time.perf_counter()
        for _ in range(100):
            sess.run(None, {input_name: inp})
        elapsed = (time.perf_counter() - t0) / 100 * 1000

        size_mb = os.path.getsize(model_path) / 1024**2
        print(f"{os.path.basename(model_path):<50} {elapsed:.3f} ms  {size_mb:.2f} MB")

    except Exception as e:
        print(f"{os.path.basename(model_path):<50} FAILED: {e}")