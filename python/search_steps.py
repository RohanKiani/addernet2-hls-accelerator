"""Per-tensor search of the activation steps, starting from calib_choice.json.

Greedy coordinate descent over clipping percentiles, minimizing KL(FP32 || quantized) on
600 training images. Test images are not used.

usage: python search_steps.py 6      writes deltas_int6.json
"""
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

from common import forward_fp32, load_batch, load_state_dict, normalize
from quant_model import build_qparams, calib_acts, deltas_from_acts, forward_int

b = int(sys.argv[1]) if len(sys.argv) > 1 else 6
amax = 2 ** (b - 1) - 1
sd = load_state_dict()
acts = calib_acts(sd)
x, _ = load_batch('data_batch_2', 0, 600)
xs = normalize(x)
with torch.no_grad():
    fp = forward_fp32(xs, sd)


def score(deltas):
    with torch.no_grad():
        lg = forward_int(xs, build_qparams(sd, deltas, b)).float()
    lg = lg * (fp.std() / lg.std())   # integer logits have an arbitrary scale
    kl = F.kl_div(F.log_softmax(lg, 1), F.softmax(fp, 1), reduction='batchmean').item()
    agree = (lg.argmax(1) == fp.argmax(1)).float().mean().item() * 100
    return kl, agree


cur = deltas_from_acts(acts, b, json.load(open('calib_choice.json'))[str(b)])
best = score(cur)
print('start: KL %.4f, agreement %.2f%%' % best, flush=True)
for sweep in range(2):
    for k in list(cur):
        for p in [99.8, 99.9, 99.95, 99.97, 99.99, 99.995]:
            trial = dict(cur)
            trial[k] = float(np.percentile(acts[k], p)) / amax
            s = score(trial)
            if s[0] < best[0]:
                best, cur = s, trial
        print('sweep %d  %-12s KL %.4f, agreement %.2f%%' % (sweep, k, *best), flush=True)
json.dump(cur, open('deltas_int%d.json' % b, 'w'), indent=1)
