"""Write the integer model in the format read by the HLS kernel and testbench.

usage: python export_hls.py --bits 6 --ofw 11 --deltas deltas_int6.json [--nofbr] [--n 200]

hls/data/<int6_fbr|...>/: weights.bin   128-bit words, 16 clipped weights each
                          params.bin    int32: stem, then FBp/Mq/Bq per layer, then FC
                          images.bin    one uint32 per pixel (3 x int8)
                          labels.bin, golden_logits.bin
hls/src/net_cfg.h:        layer table (same for every variant)
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from common import BLOCKS, load_state_dict, load_test_set, normalize
from quant_model import (adder_int, build_qparams, calib_acts, deltas_from_acts, forward_int,
                         quant_input, rq)

LANES = 16
HLS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'hls')
MODE_RELU, MODE_SIGNED, MODE_RES = 0, 1, 2

ap = argparse.ArgumentParser()
ap.add_argument('--bits', type=int, default=6)
ap.add_argument('--ofw', type=int, default=11)
ap.add_argument('--nofbr', action='store_true')
ap.add_argument('--n', type=int, default=200)
ap.add_argument('--deltas')
ap.add_argument('--pct', type=float, default=99.99)
ap.add_argument('--out', help='output folder name, default int<b>_<fbr|nofbr>')
args = ap.parse_args()
b, fbr, ofw = args.bits, not args.nofbr, args.ofw
qmin, amax = -2 ** (b - 1), 2 ** (b - 1) - 1
variant = 'int%d_%s' % (b, 'fbr' if fbr else 'nofbr')
outdir = os.path.join(HLS_DIR, 'data', args.out or variant)
os.makedirs(outdir, exist_ok=True)

sd = load_state_dict()
deltas = json.load(open(args.deltas)) if args.deltas else deltas_from_acts(calib_acts(sd), b, args.pct)
qp = build_qparams(sd, deltas, b, fbr=fbr)
qp['ofw'] = ofw

# Layer schedule with three feature buffers. P holds the block input; for identity blocks it is
# also the residual. conv2 writes back into the buffer it read from (its result sits in OF first).
ops = []
P, free = 0, [1, 2]
h = 32
for name, cin, cout, stride, ds in BLOCKS:
    ho = h // stride
    blk = qp[name]
    if ds:
        R, M = free
        ops.append(dict(L=blk['ds'], cin=cin, cout=cout, hin=h, hout=ho, k=1, stride=stride, pad=0,
                        src=P, dst=R, res=0, mode=MODE_SIGNED, tag=name + '.ds'))
    else:
        R, M = P, free[0]
    ops.append(dict(L=blk['a1'], cin=cin, cout=cout, hin=h, hout=ho, k=3, stride=stride, pad=1,
                    src=P, dst=M, res=0, mode=MODE_RELU, tag=name + '.conv1'))
    ops.append(dict(L=blk['a2'], cin=cout, cout=cout, hin=ho, hout=ho, k=3, stride=1, pad=1,
                    src=M, dst=M, res=R, mode=MODE_RES, tag=name + '.conv2'))
    free = [P, R] if ds else [P, free[1]]
    P, h = M, ho
final_bank = P


def run_ops(x_norm):
    # runs the network in the same order as the hardware, as a check of the schedule
    st = qp['stem']
    acc = F.conv2d(quant_input(x_norm), st['Wq'], padding=1)
    bank = {0: torch.clamp(rq(acc, st['Mq'], st['Bq'], st['sh']), 0, amax)}
    for op in ops:
        y = rq(adder_int(bank[op['src']], op['L'], op['stride'], op['pad'], fbr, ofw), op['L']['Mq'], op['L']['Bq'])
        if op['mode'] == MODE_RELU:
            y = torch.clamp(y, 0, amax)
        elif op['mode'] == MODE_SIGNED:
            y = torch.clamp(y, qmin, amax)
        else:
            y = torch.clamp(torch.clamp(y, qmin, amax) + bank[op['res']], 0, amax)
        bank[op['dst']] = y
    pool = bank[final_bank].sum((2, 3))
    return pool @ qp['fc']['Wq'].t() + qp['fc']['Bq'].view(1, -1)


x_test, y_test = load_test_set()
xn = normalize(x_test[:args.n])
with torch.no_grad():
    logits = forward_int(xn, qp)
    assert torch.equal(run_ops(xn), logits), 'layer schedule does not match the reference model'


def pack_words(rows, width):
    out = np.zeros((len(rows), 16), dtype=np.uint8)
    mask = (1 << width) - 1
    for i, row in enumerate(rows):
        v = 0
        for j, e in enumerate(row):
            v |= (int(e) & mask) << (width * j)
        out[i] = np.frombuffer(v.to_bytes(16, 'little'), dtype=np.uint8)
    return out


st = qp['stem']
params = [int(v) for v in st['Wq'].permute(0, 2, 3, 1).reshape(-1)]
params += [int(v) for v in st['Mq']] + [int(v) for v in st['Bq']]
words, w_off = [], 0
for op in ops:
    L, k = op['L'], op['k']
    Wc = L['Wc'].long()
    rows = []
    # order: output-channel group, kernel position, input-channel group, lane
    for cg in range(op['cout'] // LANES):
        for kp in range(k * k):
            kh, kw = divmod(kp, k)
            for ig in range(op['cin'] // LANES):
                for lane in range(LANES):
                    rows.append(Wc[cg * LANES + lane, ig * LANES:(ig + 1) * LANES, kh, kw].numpy())
    op['w_off'], op['p_off'] = w_off, len(params)
    words.append(pack_words(rows, b))
    w_off += len(rows)
    params += [int(v) for v in (L['FBp'] if fbr else L['Wbias'])]
    params += [int(v) for v in L['Mq']] + [int(v) for v in L['Bq']]
fc_off = len(params)
params += [int(v) for v in qp['fc']['Wq'].reshape(-1)] + [int(v) for v in qp['fc']['Bq']]
params = np.array(params, dtype=np.int64)
assert np.abs(params).max() < 2 ** 31

np.concatenate(words).tofile(os.path.join(outdir, 'weights.bin'))
params.astype(np.int32).tofile(os.path.join(outdir, 'params.bin'))
pix = quant_input(xn).numpy().astype(np.int8).transpose(0, 2, 3, 1).astype(np.uint8).astype(np.uint32)
(pix[..., 0] | (pix[..., 1] << 8) | (pix[..., 2] << 16)).astype(np.uint32).tofile(os.path.join(outdir, 'images.bin'))
y_test[:args.n].astype(np.int32).tofile(os.path.join(outdir, 'labels.bin'))
logits.numpy().astype(np.int64).astype(np.int32).tofile(os.path.join(outdir, 'golden_logits.bin'))
acc = (logits.argmax(1).numpy() == y_test[:args.n]).mean() * 100
print('%s: %d images, %d weight words, %d params, golden accuracy %.2f%%' % (variant, args.n, w_off, len(params), acc))

lines = ['// written by export_hls.py', '#pragma once',
         '#define N_OPS %d' % len(ops), '#define FINAL_BANK %d' % final_bank,
         '#define STEM_P_OFF 0', '#define FC_P_OFF %d' % fc_off,
         '#define N_WORDS %d' % w_off, '#define N_PARAMS %d' % len(params), '',
         '// cin, cout, hin, hout, k, stride, pad, src, dst, res, mode, w_off, p_off',
         'static const int OPS[N_OPS][13] = {']
for op in ops:
    lines.append('  {%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d}, // %s' % (
        op['cin'], op['cout'], op['hin'], op['hout'], op['k'], op['stride'], op['pad'],
        op['src'], op['dst'], op['res'], op['mode'], op['w_off'], op['p_off'], op['tag']))
lines += ['};', '']
open(os.path.join(HLS_DIR, 'src', 'net_cfg.h'), 'w').write('\n'.join(lines))
