"""Pick one clipping percentile per bit-width. Uses training images only.

usage: python calibrate.py [bits ...]      writes calib_choice.json
"""
import json
import sys

from common import evaluate, load_batch, load_state_dict
from quant_model import build_qparams, calib_acts, deltas_from_acts, forward_int

sd = load_state_dict()
acts = calib_acts(sd)
xv, yv = load_batch('data_batch_1', 500, 2500)

best = {}
for b in [int(a) for a in sys.argv[1:]] or [8, 6]:
    res = []
    for pct in [99.9, 99.95, 99.99, 99.995, 99.999, 100.0]:
        acc = evaluate(forward_int, build_qparams(sd, deltas_from_acts(acts, b, pct), b), xv, yv)
        res.append((acc, pct))
        print('INT%d  pct %-7s  acc %.2f' % (b, pct, acc), flush=True)
    best[str(b)] = max(res)[1]
print('selected', best)
json.dump(best, open('calib_choice.json', 'w'))
