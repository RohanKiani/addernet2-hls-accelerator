"""Precision of the first conv (stem) and the FC layer; adder layers stay INT6 AOQ + FBR, OFW 11.
Full test set. usage (from python/): python experiments/stem_fc_precision.py
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import quant_model as qm
from common import evaluate, load_state_dict, load_test_set

# stem weight bits, FC weight bits, input image bits
VARIANTS = [(8, 8, 8), (6, 6, 8), (6, 6, 6), (12, 8, 8), (16, 8, 8)]
X_RANGE = 2.75   # normalized CIFAR-10 pixels lie in [-2.43, 2.75]

sd = load_state_dict()
x, y = load_test_set()
deltas = json.load(open(os.path.join(os.path.dirname(qm.__file__), 'deltas_int6.json')))

for sw, fw, ib in VARIANTS:
    imax = 2 ** (ib - 1) - 1
    step = 1.0 / 32.0 if ib == 8 else X_RANGE / imax
    qm.X_IN_STEP = step
    qm.quant_input = lambda xn, s=step, m=imax: torch.clamp(qm.rnd(xn.double() / s), -m - 1, m)
    # wider stem weights shrink the BN multiplier; one more fraction bit per extra weight bit keeps
    # its precision (a coarser input step needs two fewer bits to fit the 18-bit DSP port)
    sh = 24 + max(sw - 8, 0) if ib == 8 else 22
    qm.stem_sh = lambda b, s=sh: s
    qp = qm.build_qparams(sd, deltas, 6, stem_wbits=sw, fc_wbits=fw)
    qp['ofw'] = 11
    print('stem W%-2d  FC W%-2d  input %d-bit   %.2f%%' % (sw, fw, ib, evaluate(qm.forward_int, qp, x, y)),
          flush=True)
