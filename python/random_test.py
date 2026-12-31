"""Bit-exact test without the checkpoint or CIFAR-10.

Builds a ResNet-20 AdderNet with random weights, takes the BN statistics from random images, and runs
export_hls.py on it. The accuracy has no meaning here. The test only shows that the HLS code gives
the same logits as the integer model.

usage: python random_test.py [n_images]      writes hls/data/random/
"""
import os
import runpy
import sys

import numpy as np
import torch
import torch.nn.functional as F

import common
from common import BLOCKS, adder2d, bn, normalize

n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
gen = torch.Generator().manual_seed(0)
rng = np.random.default_rng(0)
images = rng.integers(0, 256, (500, 32, 32, 3), dtype=np.uint8)
labels = rng.integers(0, 10, 500)
sd = {}


def norm(x, name):
    # BN layer whose statistics match its input
    c = x.shape[1]
    sd[name + '.weight'] = 0.5 + 0.5 * torch.rand(c, generator=gen)
    sd[name + '.bias'] = 0.2 * torch.randn(c, generator=gen)
    sd[name + '.running_mean'] = x.mean((0, 2, 3))
    sd[name + '.running_var'] = x.var((0, 2, 3)) + 1e-3
    return bn(x, sd, name)


def adder(x, name, cout, k, stride, pad):
    sd[name + '.adder'] = torch.randn(cout, x.shape[1], k, k, generator=gen)
    return adder2d(x, sd[name + '.adder'], stride, pad)


with torch.no_grad():
    sd['conv1.weight'] = 0.2 * torch.randn(16, 3, 3, 3, generator=gen)
    x = torch.relu(norm(F.conv2d(normalize(images[:64]), sd['conv1.weight'], padding=1), 'bn1'))
    for name, cin, cout, stride, ds in BLOCKS:
        o = torch.relu(norm(adder(x, name + '.conv1', cout, 3, stride, 1), name + '.bn1'))
        o = norm(adder(o, name + '.conv2', cout, 3, 1, 1), name + '.bn2')
        r = norm(adder(x, name + '.downsample.0', cout, 1, stride, 0), name + '.downsample.1') if ds else x
        x = torch.relu(o + r)
    sd['fc.weight'] = 0.1 * torch.randn(10, 64, 1, 1, generator=gen)
    norm(F.conv2d(F.avg_pool2d(x, 8), sd['fc.weight']), 'bn2')

common.load_state_dict = lambda: sd
common.load_batch = lambda name, n0=0, n1=None: (images[n0:n1], labels[n0:n1])
common.load_test_set = lambda: (images, labels)
sys.argv = ['export_hls.py', '--bits', '6', '--ofw', '11', '--n', str(n), '--out', 'random']
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'export_hls.py'), run_name='__main__')
