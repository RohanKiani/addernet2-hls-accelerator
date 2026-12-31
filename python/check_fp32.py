"""FP32 baseline. Also checks that common.forward_fp32 matches the original resnet20.py."""
import os
import sys

import torch

from common import ADDER_DIR, evaluate, forward_fp32, load_state_dict, load_test_set, normalize

# resnet20.py imports os.wait/os.wait3 (unused), which do not exist on Windows
os.wait = getattr(os, 'wait', None)
os.wait3 = getattr(os, 'wait3', None)
sys.path.insert(0, ADDER_DIR)
import resnet20  # noqa: E402

sd = load_state_dict()
x, y = load_test_set()

net = resnet20.resnet20_z()
net.load_state_dict(sd)
net.eval()
with torch.no_grad():
    xb = normalize(x[:8])
    diff = (net(xb) - forward_fp32(xb, sd)).abs().max().item()
print('max logit difference vs resnet20.py: %.2e' % diff)
print('FP32 top-1: %.2f%%' % evaluate(forward_fp32, sd, x, y))
