"""Integer model of AdderNet 2.0 (AOQ + FBR), ResNet-20. This is the golden reference for the HLS code.

Values are kept in float64 tensors but are always integers.

For b-bit quantization: ReLU outputs are in [0, 2^(b-1)-1], BN outputs and clipped weights
in [-2^(b-1), 2^(b-1)-1]. For an adder layer with input step d:
    Wq = round(W / d),  Wc = clip(Wq),  Wbias = -sum|Wq - Wc|
    FB = mu / d - Wbias,  FBp = round(FB / (k*k))
    OF = sum over kernel positions of ( -sum_c |X - Wc| - FBp )
    BN = (OF * Mq + Bq + 2^(SH-1)) >> SH
"""
import numpy as np
import torch
import torch.nn.functional as F

from common import BLOCKS, adder2d, bn

SH = 16
X_IN_STEP = 1.0 / 32.0
EPS = 1e-5


def stem_sh(b):
    # the stem multiplier is ~1e-3, so it needs more fraction bits; 22 keeps INT8 inside 18 bits
    return 24 if b <= 6 else 22


def rnd(x):
    # round half away from zero, like std::round
    if isinstance(x, torch.Tensor):
        return torch.sign(x) * torch.floor(torch.abs(x) + 0.5)
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def rq(acc, Mq, Bq, sh=SH):
    v = acc * Mq.view(1, -1, 1, 1) + Bq.view(1, -1, 1, 1) + 2 ** (sh - 1)
    return torch.floor(v / 2 ** sh)


def bn_params(sd, name):
    g, b = sd[name + '.weight'].double(), sd[name + '.bias'].double()
    m, v = sd[name + '.running_mean'].double(), sd[name + '.running_var'].double()
    return g / torch.sqrt(v + EPS), b, m


def adder_layer_params(W, sd, bn_name, d_in, d_out, b, fbr=True):
    qmin, amax = -2 ** (b - 1), 2 ** (b - 1) - 1
    W = W.double()
    f, _, kh, kw = W.shape
    kk = kh * kw
    Wq = rnd(W / d_in)
    Wc = torch.clamp(Wq, qmin, amax)
    Wbias = -(Wq - Wc).abs().reshape(f, -1).sum(1)
    s, beta, mu = bn_params(sd, bn_name)
    M = s * d_in / d_out
    if fbr:
        FB = mu / d_in - Wbias
        FBp = rnd(FB / kk)
        # the rounding of FBp is folded back into the BN bias
        B = (beta + s * d_in * (kk * FBp - FB)) / d_out
    else:
        FBp = torch.zeros(f, dtype=torch.float64)
        B = (beta - s * mu) / d_out
    Mq, Bq = rnd(M * 2 ** SH), rnd(B * 2 ** SH)
    assert Mq.abs().max() < 2 ** 17, 'BN multiplier does not fit an 18-bit DSP input'
    return dict(Wq=Wq, Wc=Wc, Wbias=Wbias, FBp=FBp, Mq=Mq, Bq=Bq, kk=kk)


def build_qparams(sd, deltas, b, fbr=True, stem_wbits=8, fc_wbits=8):
    """deltas: steps for 'stage1'..'stage3' (block inputs/outputs) and '<block>.mid'."""
    qp = dict(b=b, fbr=fbr, deltas=deltas)

    w = sd['conv1.weight'].double()
    sw = w.abs().reshape(16, -1).max(1)[0] / (2 ** (stem_wbits - 1) - 1)
    s, beta, mu = bn_params(sd, 'bn1')
    d1 = deltas['stage1']
    sh = stem_sh(b)
    Mq = rnd(s * X_IN_STEP * sw / d1 * 2 ** sh)
    assert Mq.abs().max() < 2 ** 17
    qp['stem'] = dict(Wq=rnd(w / sw.view(-1, 1, 1, 1)), Mq=Mq, Bq=rnd((beta - s * mu) / d1 * 2 ** sh), sh=sh)

    prev = 'stage1'
    for name, cin, cout, stride, ds in BLOCKS:
        st = 'stage' + name[5]
        d_in, d_mid, d_out = deltas[prev], deltas[name + '.mid'], deltas[st]
        blk = dict(stride=stride, ds=ds)
        blk['a1'] = adder_layer_params(sd[name + '.conv1.adder'], sd, name + '.bn1', d_in, d_mid, b, fbr)
        blk['a2'] = adder_layer_params(sd[name + '.conv2.adder'], sd, name + '.bn2', d_mid, d_out, b, fbr)
        if ds:
            blk['ds'] = adder_layer_params(sd[name + '.downsample.0.adder'], sd, name + '.downsample.1',
                                           d_in, d_out, b, fbr)
        qp[name] = blk
        prev = st

    # avgpool is a plain sum in hardware, the 1/64 and bn2 are folded into the FC weights
    s, beta, mu = bn_params(sd, 'bn2')
    wf = sd['fc.weight'].double().reshape(10, 64) * s.view(-1, 1)
    s_fc = wf.abs().max() / (2 ** (fc_wbits - 1) - 1)
    d3 = deltas['stage3']
    qp['fc'] = dict(Wq=rnd(wf / s_fc), Bq=rnd((beta - s * mu) / (s_fc * d3 / 64.0)))
    return qp


def quant_input(x_norm):
    return torch.clamp(rnd(x_norm.double() / X_IN_STEP), -128, 127)


def adder_int(x, L, stride, pad, fbr, ofw=None):
    sad = adder2d(x, L['Wc'], stride, pad)
    if fbr:
        of = sad - L['kk'] * L['FBp'].view(1, -1, 1, 1)
    else:
        of = sad + L['Wbias'].view(1, -1, 1, 1)
    if ofw is not None:
        of = torch.clamp(of, -2 ** (ofw - 1), 2 ** (ofw - 1) - 1)
    return of


def forward_int(x_norm, qp, trace=None):
    b, fbr, ofw = qp['b'], qp['fbr'], qp.get('ofw')
    qmin, amax = -2 ** (b - 1), 2 ** (b - 1) - 1
    st = qp['stem']
    acc = F.conv2d(quant_input(x_norm), st['Wq'], padding=1)
    h = torch.clamp(rq(acc, st['Mq'], st['Bq'], st['sh']), 0, amax)
    for name, cin, cout, stride, ds in BLOCKS:
        blk = qp[name]
        of1 = adder_int(h, blk['a1'], stride, 1, fbr, ofw)
        m = torch.clamp(rq(of1, blk['a1']['Mq'], blk['a1']['Bq']), 0, amax)
        of2 = adder_int(m, blk['a2'], 1, 1, fbr, ofw)
        y = torch.clamp(rq(of2, blk['a2']['Mq'], blk['a2']['Bq']), qmin, amax)
        if ds:
            ofd = adder_int(h, blk['ds'], stride, 0, fbr, ofw)
            r = torch.clamp(rq(ofd, blk['ds']['Mq'], blk['ds']['Bq']), qmin, amax)
        else:
            r = h
        if trace is not None:
            trace[name + '.of1'], trace[name + '.of2'] = of1, of2
            if ds:
                trace[name + '.ofd'] = ofd
        h = torch.clamp(y + r, 0, amax)
    pool = h.sum((2, 3))
    return pool @ qp['fc']['Wq'].t() + qp['fc']['Bq'].view(1, -1)


def collect_fp32_acts(x_norm, sd):
    acts = {}
    with torch.no_grad():
        h = torch.relu(bn(F.conv2d(x_norm, sd['conv1.weight'], padding=1), sd, 'bn1'))
        acts['stage1'] = [h]
        for name, cin, cout, stride, ds in BLOCKS:
            r = h
            o = torch.relu(bn(adder2d(h, sd[name + '.conv1.adder'], stride, 1), sd, name + '.bn1'))
            acts[name + '.mid'] = [o]
            o = bn(adder2d(o, sd[name + '.conv2.adder'], 1, 1), sd, name + '.bn2')
            if ds:
                r = bn(adder2d(h, sd[name + '.downsample.0.adder'], stride, 0), sd, name + '.downsample.1')
            h = torch.relu(o + r)
            acts.setdefault('stage' + name[5], []).append(h)
    return {k: torch.cat([t.flatten() for t in v]).numpy() for k, v in acts.items()}


def deltas_from_acts(acts, b, pct):
    amax = 2 ** (b - 1) - 1
    return {k: float(np.percentile(v, pct)) / amax for k, v in acts.items()}


def calib_acts(sd, n=500):
    from common import load_batch, normalize
    x, _ = load_batch('data_batch_1', 0, n)
    return collect_fp32_acts(normalize(x), sd)
