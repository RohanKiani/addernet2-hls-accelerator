import os
import pickle

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ADDER_DIR = os.environ.get('ADDERNET_DIR', os.path.join(HERE, '..', '..', 'AdderNet'))
DATA_DIR = os.path.join(ADDER_DIR, 'data', 'cifar-10-batches-py')
MODEL_PATH = os.environ.get('ADDERNET_MODEL', os.path.join(ADDER_DIR, 'models', 'ResNet20-AdderNet.pth'))

MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
STD = np.array([0.2023, 0.1994, 0.2010], dtype=np.float32)

# name, in_ch, out_ch, stride, has_downsample
BLOCKS = [
    ('layer1.0', 16, 16, 1, False), ('layer1.1', 16, 16, 1, False), ('layer1.2', 16, 16, 1, False),
    ('layer2.0', 16, 32, 2, True), ('layer2.1', 32, 32, 1, False), ('layer2.2', 32, 32, 1, False),
    ('layer3.0', 32, 64, 2, True), ('layer3.1', 64, 64, 1, False), ('layer3.2', 64, 64, 1, False),
]


def load_batch(name, n0=0, n1=None):
    with open(os.path.join(DATA_DIR, name), 'rb') as f:
        d = pickle.load(f, encoding='bytes')
    x = d[b'data'][n0:n1].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    y = np.array(d[b'labels'][n0:n1], dtype=np.int64)
    return x, y


def load_test_set():
    return load_batch('test_batch')


def normalize(x_u8):
    x = (x_u8.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(0, 3, 1, 2).copy())


def load_state_dict():
    sd = torch.load(MODEL_PATH, map_location='cpu', weights_only=True)
    return {k.replace('module.', ''): v for k, v in sd.items()}


def adder2d(x, w, stride=1, padding=0):
    # same result as adder.adder2d, but cdist avoids building the F x K x N*H*W tensor
    n, c, h, wd = x.shape
    f, _, kh, kw = w.shape
    ho = (h - kh + 2 * padding) // stride + 1
    wo = (wd - kw + 2 * padding) // stride + 1
    cols = F.unfold(x, (kh, kw), padding=padding, stride=stride)
    cols = cols.transpose(1, 2).reshape(-1, c * kh * kw)
    out = -torch.cdist(cols.double(), w.reshape(f, -1).double(), p=1).to(x.dtype)
    return out.reshape(n, ho * wo, f).transpose(1, 2).reshape(n, f, ho, wo)


def bn(x, sd, name, eps=1e-5):
    g, b = sd[name + '.weight'], sd[name + '.bias']
    m, v = sd[name + '.running_mean'], sd[name + '.running_var']
    s = g / torch.sqrt(v + eps)
    return x * s.view(1, -1, 1, 1) + (b - m * s).view(1, -1, 1, 1)


def forward_fp32(x, sd):
    x = F.conv2d(x, sd['conv1.weight'], padding=1)
    x = torch.relu(bn(x, sd, 'bn1'))
    for name, cin, cout, stride, ds in BLOCKS:
        r = x
        o = adder2d(x, sd[name + '.conv1.adder'], stride, 1)
        o = torch.relu(bn(o, sd, name + '.bn1'))
        o = adder2d(o, sd[name + '.conv2.adder'], 1, 1)
        o = bn(o, sd, name + '.bn2')
        if ds:
            r = bn(adder2d(x, sd[name + '.downsample.0.adder'], stride, 0), sd, name + '.downsample.1')
        x = torch.relu(o + r)
    x = F.avg_pool2d(x, 8)
    x = F.conv2d(x, sd['fc.weight'])
    x = bn(x, sd, 'bn2')
    return x.flatten(1)


def evaluate(forward, sd, x_u8, y, batch=500):
    correct = 0
    with torch.no_grad():
        for i in range(0, len(y), batch):
            out = forward(normalize(x_u8[i:i + batch]), sd)
            correct += (out.argmax(1).numpy() == y[i:i + batch]).sum()
    return 100.0 * correct / len(y)
