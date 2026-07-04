import json
import sys
import os
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(_ROOT)
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "deployment"))
from coral_convert_tf import build_pruned_picosam3

for name, channels_path in [
    ('pruned_p10', 'checkpoints_tf/pruned_tf_p10_best_channels.json'),
    ('pruned_p20', 'checkpoints_tf/pruned_tf_p20_best_channels.json'),
    ('pruned_p30', 'checkpoints_tf/pruned_tf_p30_best_channels.json'),
]:
    with open(channels_path) as f:
        channel_info = json.load(f)
    model = build_pruned_picosam3(channel_info)
    print(f"{name}: {model.count_params()/1e6:.3f}M params")