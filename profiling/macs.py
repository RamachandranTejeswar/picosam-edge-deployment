import os
import sys
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "pytorch_pipeline"))

import torch
from ptflops import get_model_complexity_info
from quantize import load_model

model = load_model(os.path.join(_ROOT, "checkpoints/pruned_p20_best.pth"))
model.eval()

macs, params = get_model_complexity_info(
    model, (3, 96, 96), as_strings=False, print_per_layer_stat=False
)
print(f"MACs: {macs/1e6:.2f}M")
print(f"Params: {params/1e6:.3f}M")