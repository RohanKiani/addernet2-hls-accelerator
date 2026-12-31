"""Test accuracy of the integer model and the bit-width needed to store the adder outputs.

examples:
    python evaluate.py --bits 6 --deltas deltas_int6.json --ofw 11     final INT6 model
    python evaluate.py --bits 6 --deltas deltas_int6.json --nofbr      INT6 without FBR
    python evaluate.py --bits 10 --pct 99.99 --nofbr --n 1000          INT10 baseline (bit-width only)
"""
import argparse
import json
import math

import torch

from common import evaluate, load_state_dict, load_test_set, normalize
from quant_model import build_qparams, calib_acts, deltas_from_acts, forward_int

ap = argparse.ArgumentParser()
ap.add_argument('--bits', type=int, default=6)
ap.add_argument('--deltas', help='json of activation steps; otherwise --pct is used')
ap.add_argument('--pct', type=float, default=99.99)
ap.add_argument('--nofbr', action='store_true')
ap.add_argument('--ofw', type=int, help='saturate stored adder outputs to this many bits')
ap.add_argument('--n', type=int, default=10000, help='number of test images')
ap.add_argument('--bits-images', type=int, default=1000, help='images used for the bit-width statistics')
args = ap.parse_args()

sd = load_state_dict()
deltas = json.load(open(args.deltas)) if args.deltas else deltas_from_acts(calib_acts(sd), args.bits, args.pct)
qp = build_qparams(sd, deltas, args.bits, fbr=not args.nofbr)
qp['ofw'] = args.ofw
x, y = load_test_set()

trace = {}
with torch.no_grad():
    forward_int(normalize(x[:args.bits_images]), qp, trace)
need = {}
for k, t in trace.items():
    m = max(-t.min().item(), t.max().item() + 1)
    need[k] = int(math.ceil(math.log2(m))) + 1
print('adder output bits per layer:', need)
print('max adder output bits: %d' % max(need.values()))

acc = evaluate(lambda xb, q: forward_int(xb, q), qp, x[:args.n], y[:args.n])
print('INT%d %s top-1 on %d test images: %.2f%%' % (args.bits, 'no-FBR' if args.nofbr else 'FBR', args.n, acc))
