"""Program-style networks with explicit channel-dependency groups, BN folding, quantization and masking.

A network is a list of *instructions* executed over named registers:
  ('conv', lid, src, dst)          conv layer lid reads register src, writes dst (activation per layer)
  ('add',  a, b, dst, relu)        dst = a + b (optionally followed by ReLU)
  ('head', src, lid)               global average pool + fully connected layer lid
Every conv/fc layer has an input group and an output group.  A *group* is a set of channels that must be
pruned together (identity residual additions merge the groups of their operands; a depth-wise convolution
keeps its input group).  Groups 'in' and 'out' (network input / logits) are never pruned.
"""
import math, copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------- architecture builders
class Builder:
    def __init__(self, dim, cin, in_size):
        self.dim = dim; self.layers = []; self.prog = []; self.blocks = []
        self.parent = {}; self.gsize = {'in': cin, 'out': None}; self.nreg = 0
        self.cur = ('r0', 'in', cin, list(in_size))      # register, group, channels, spatial size

    # union-find over groups
    def find(self, g):
        while self.parent.get(g, g) != g: g = self.parent[g]
        return g

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b: self.parent[b] = a
        return a

    def newgroup(self, c):
        g = f'g{len(self.gsize)}'; self.gsize[g] = c; self.parent[g] = g; return g

    def reg(self):
        self.nreg += 1; return f'r{self.nreg}'

    def conv(self, src, gin, cin, size, cout, k, stride=1, groups=1, act='relu', gout=None):
        if gout is None: gout = gin if groups > 1 else self.newgroup(cout)
        lid = len(self.layers)
        osz = [(s + stride - 1) // stride for s in size]
        self.layers.append(dict(kind='conv', cin=cin, cout=cout, k=k, stride=stride, groups=groups, act=act,
                                gin=gin, gout=gout, osize=osz))
        dst = self.reg(); self.prog.append(('conv', lid, src, dst))
        return lid, dst, gout, osz

    def stem(self, cout, k=3, stride=1):
        r, g, c, sz = self.cur
        lid, dst, go, osz = self.conv(r, g, c, sz, cout, k, stride)
        self.blocks.append(dict(gin=g, gout=go, layers=[lid], internal=[]))
        self.cur = (dst, go, cout, osz)

    def basic(self, cout, stride=1):
        r, g, c, sz = self.cur
        l1, d1, g1, s1 = self.conv(r, g, c, sz, cout, 3, stride)
        l2, d2, g2, s2 = self.conv(d1, g1, cout, s1, cout, 3, 1, act='none')
        layers = [l1, l2]
        if stride == 1 and c == cout:
            gs = self.union(g, g2); sc = r
        else:
            l3, d3, g3, _ = self.conv(r, g, c, sz, cout, 1, stride, act='none')
            gs = self.union(g2, g3); sc = d3; layers.append(l3)
        dst = self.reg(); self.prog.append(('add', d2, sc, dst, True))
        self.blocks.append(dict(gin=g, gout=gs, layers=layers, internal=[g1]))
        self.cur = (dst, gs, cout, s2)

    def ir(self, cout, stride=1, t=6):
        r, g, c, sz = self.cur
        layers = []; internal = []
        if t != 1:
            hid = int(round(c * t))
            l1, d1, g1, s1 = self.conv(r, g, c, sz, hid, 1, 1)
            layers.append(l1); internal.append(g1); src, gsrc, csrc = d1, g1, hid
        else:
            src, gsrc, csrc, s1 = r, g, c, sz
        l2, d2, g2, s2 = self.conv(src, gsrc, csrc, s1, csrc, 3, stride, groups=csrc)
        l3, d3, g3, s3 = self.conv(d2, g2, csrc, s2, cout, 1, 1, act='none')
        layers += [l2, l3]
        if stride == 1 and c == cout:
            gs = self.union(g, g3); dst = self.reg(); self.prog.append(('add', d3, r, dst, False))
        else:
            gs = g3; dst = d3
        self.blocks.append(dict(gin=g, gout=gs, layers=layers, internal=internal))
        self.cur = (dst, gs, cout, s3)

    def pw(self, cout):                        # point-wise "head" conv (MobileNetV2 last layer)
        r, g, c, sz = self.cur
        l, d, go, s = self.conv(r, g, c, sz, cout, 1, 1)
        self.blocks.append(dict(gin=g, gout=go, layers=[l], internal=[]))
        self.cur = (d, go, cout, s)

    def head(self, ncls):
        r, g, c, sz = self.cur
        lid = len(self.layers)
        self.layers.append(dict(kind='fc', cin=c, cout=ncls, k=1, stride=1, groups=1, act='none', gin=g, gout='out', osize=[1]))
        self.prog.append(('head', r, lid))
        self.blocks.append(dict(gin=g, gout='out', layers=[lid], internal=[]))

    def finish(self):
        f = self.find
        for L in self.layers:
            L['gin'] = f(L['gin']) if L['gin'] not in ('in', 'out') else L['gin']
            L['gout'] = f(L['gout']) if L['gout'] not in ('in', 'out') else L['gout']
        for B in self.blocks:
            B['gin'] = f(B['gin']) if B['gin'] not in ('in', 'out') else B['gin']
            B['gout'] = f(B['gout']) if B['gout'] not in ('in', 'out') else B['gout']
            B['internal'] = [f(g) for g in B['internal']]
        groups = sorted({L['gout'] for L in self.layers if L['gout'] not in ('in', 'out')}, key=lambda s: int(s[1:]))
        gsize = {g: self.gsize[g] for g in groups}
        return dict(dim=self.dim, layers=self.layers, prog=self.prog, blocks=self.blocks, groups=groups, gsize=gsize)


def arch(name, ncls):
    if name == 'resnet20':          # CIFAR ResNet-20 (He et al. option-B shortcuts)
        b = Builder(2, 3, (32, 32)); b.stem(16)
        for c, s in [(16, 1), (32, 2), (64, 2)]:
            for i in range(3): b.basic(c, s if i == 0 else 1)
        b.head(ncls); return b.finish()
    if name == 'mbv2_050':          # MobileNetV2 width 0.5 for 32x32 inputs
        b = Builder(2, 3, (32, 32)); b.stem(16)
        cfg = [(1, 8, 1, 1), (6, 12, 2, 1), (6, 16, 3, 2), (6, 32, 4, 2), (6, 48, 3, 1), (6, 80, 3, 2), (6, 160, 1, 1)]
        for t, c, n, s in cfg:
            for i in range(n): b.ir(c, s if i == 0 else 1, t)
        b.pw(640); b.head(ncls); return b.finish()
    if name == 'kwsres':            # 2-D ResNet for 40x101 log-mel keyword spotting
        b = Builder(2, 1, (40, 101)); b.stem(24, 3, 2)
        for c, s in [(24, 1), (48, 2), (96, 2)]:
            for i in range(2): b.basic(c, s if i == 0 else 1)
        b.head(ncls); return b.finish()
    if name == 'har1d':             # 1-D ResNet for 9x128 inertial windows
        b = Builder(1, 9, (128,)); b.stem(32, 5, 1)
        for c, s in [(32, 1), (64, 2), (128, 2)]:
            for i in range(2): b.basic(c, s if i == 0 else 1)
        b.head(ncls); return b.finish()
    raise ValueError(name)


def kernel_numel(L, dim):
    return L['k'] ** dim if L['kind'] == 'conv' else 1


# ----------------------------------------------------------------------------- FP32 trainable model
class ProgNet(nn.Module):
    def __init__(self, A):
        super().__init__()
        self.A = A; self.dim = A['dim']
        Conv = nn.Conv2d if self.dim == 2 else nn.Conv1d
        BN = nn.BatchNorm2d if self.dim == 2 else nn.BatchNorm1d
        self.convs = nn.ModuleList(); self.bns = nn.ModuleList()
        for L in A['layers']:
            if L['kind'] == 'conv':
                self.convs.append(Conv(L['cin'], L['cout'], L['k'], L['stride'], L['k'] // 2, groups=L['groups'], bias=False))
                self.bns.append(BN(L['cout']))
            else:
                self.convs.append(nn.Linear(L['cin'], L['cout'])); self.bns.append(nn.Identity())

    def forward(self, x):
        R = {'r0': x}
        for ins in self.A['prog']:
            if ins[0] == 'conv':
                _, lid, s, d = ins; L = self.A['layers'][lid]
                y = self.bns[lid](self.convs[lid](R[s]))
                R[d] = F.relu(y) if L['act'] == 'relu' else y
            elif ins[0] == 'add':
                _, a, b, d, relu = ins; y = R[a] + R[b]; R[d] = F.relu(y) if relu else y
            else:
                _, s, lid = ins; z = R[s].mean(dim=tuple(range(2, R[s].dim())))
                return self.convs[lid](z)


# ----------------------------------------------------------------------------- quantizers
def round_ste(x): return (x.round() - x).detach() + x
def grad_scale(x, g): return (x - x * g).detach() + x * g
def qrange(b): return 2 ** (b - 1), 2 ** (b - 1) - 1


def mse_step(w, b, grid=50):
    Qn, Qp = qrange(b); wf = w.reshape(w.shape[0], -1)
    mx = wf.abs().max(1).values.clamp_min(1e-8)
    best_e = torch.full_like(mx, float('inf')); best_s = mx / Qp
    for a in torch.linspace(0.15, 1.0, grid, device=w.device):
        s = (a * mx / Qp).unsqueeze(1)
        e = ((torch.clamp(torch.round(wf / s), -Qn, Qp) * s - wf) ** 2).sum(1)
        m = e < best_e; best_e = torch.where(m, e, best_e); best_s = torch.where(m, s.squeeze(1), best_s)
    return best_s


def quant_w(w, s, b):
    Qn, Qp = qrange(b); sh = (-1,) + (1,) * (w.dim() - 1)
    s = grad_scale(s.abs().view(sh) + 1e-12, 1.0 / math.sqrt(w[0].numel() * Qp))
    return round_ste(torch.clamp(w / s, -Qn, Qp)) * s


def fq(x, s, signed):
    lo, hi = (-127, 127) if signed else (0, 255)
    return round_ste(torch.clamp(x / s, lo, hi)) * s


# ----------------------------------------------------------------------------- folded, compressible network
class QNet(nn.Module):
    def __init__(self, fp: ProgNet):
        super().__init__()
        self.A = A = fp.A; self.dim = A['dim']
        dev = next(fp.parameters()).device
        W, B = [], []
        for lid, L in enumerate(A['layers']):
            c = fp.convs[lid]
            if L['kind'] == 'conv':
                bn = fp.bns[lid]; g = bn.weight / torch.sqrt(bn.running_var + bn.eps)
                W.append((c.weight * g.view((-1,) + (1,) * (c.weight.dim() - 1))).detach())
                B.append((bn.bias - bn.running_mean * g).detach())
            else:
                W.append(c.weight.detach().clone()); B.append(c.bias.detach().clone())
        self.W = nn.ParameterList([nn.Parameter(w.clone()) for w in W])
        self.B = nn.ParameterList([nn.Parameter(b.clone()) for b in B])
        self.S = nn.ParameterList([nn.Parameter(torch.ones(w.shape[0], device=dev)) for w in W])
        self.masks = {g: torch.ones(A['gsize'][g], device=dev) for g in A['groups']}
        self.bits = [None] * len(W)
        self.aq = False; self.ascale = {}; self.capture = False; self._record = None

    def set_mask(self, g, m): self.masks[g] = m.to(self.masks[g].device)
    def keep(self, g): return int(self.masks[g].sum().item())
    def keeps(self): return {g: self.keep(g) for g in self.A['groups']}

    def masked_w(self, lid):
        L = self.A['layers'][lid]; w = self.W[lid]
        if L['gout'] not in ('in', 'out'):
            w = w * self.masks[L['gout']].view((-1,) + (1,) * (w.dim() - 1))
        return w

    def configure(self, bits, init=True):
        self.bits = list(bits)
        if init:
            with torch.no_grad():
                for lid, b in enumerate(bits):
                    if b is not None: self.S[lid].data.copy_(mse_step(self.masked_w(lid), b))

    def _out(self, d, y, signed):
        if self._record is not None: self._record[d] = y.detach()
        if self.aq and d in self.ascale: y = fq(y, self.ascale[d], signed)
        if self.capture: y.retain_grad(); self.acts[d] = y
        return y

    def forward(self, x):
        A = self.A; conv = F.conv2d if self.dim == 2 else F.conv1d
        if self.aq and 'r0' in self.ascale: x = fq(x, self.ascale['r0'], True)
        R = {'r0': x}; self.acts = {}
        for ins in A['prog']:
            if ins[0] == 'conv':
                _, lid, s, d = ins; L = A['layers'][lid]
                w = self.masked_w(lid); b = self.B[lid]
                if L['gout'] not in ('in', 'out'): b = b * self.masks[L['gout']]
                if self.bits[lid] is not None: w = quant_w(w, self.S[lid], self.bits[lid])
                y = conv(R[s], w, b, L['stride'], L['k'] // 2, 1, L['groups'])
                if L['act'] == 'relu': y = F.relu(y)
                R[d] = self._out(d, y, L['act'] != 'relu')
            elif ins[0] == 'add':
                _, a, b2, d, relu = ins; y = R[a] + R[b2]
                if relu: y = F.relu(y)
                R[d] = self._out(d, y, not relu)
            else:
                _, s, lid = ins; z = R[s].mean(dim=tuple(range(2, R[s].dim())))
                w = self.W[lid]
                if self.bits[lid] is not None: w = quant_w(w, self.S[lid], self.bits[lid])
                return F.linear(z, w, self.B[lid])

    @torch.no_grad()
    def calibrate(self, X, bs=256, q=0.9999):
        """Per-register activation scales from the q-quantile of |activation| (unsigned after ReLU)."""
        aq, self.aq = self.aq, False; rec = {}
        for i in range(0, len(X), bs):
            self._record = {}; self.forward(X[i:i + bs])
            for k, v in self._record.items():
                v = v.flatten(); rec.setdefault(k, []).append(v[torch.randint(0, v.numel(), (min(v.numel(), 100000),), device=v.device)])
        self._record = None
        unsigned = {ins[3] for ins in self.A['prog'] if ins[0] == 'conv' and self.A['layers'][ins[1]]['act'] == 'relu'} | \
                   {ins[3] for ins in self.A['prog'] if ins[0] == 'add' and ins[4]}
        for k, v in rec.items():
            v = torch.cat(v).abs().float(); v = v[torch.randint(0, v.numel(), (min(v.numel(), 1_000_000),), device=v.device)]
            self.ascale[k] = max(torch.quantile(v, q).item(), 1e-6) / (255.0 if k in unsigned else 127.0)
        v = X[:1024].flatten().abs().float(); v = v[torch.randint(0, v.numel(), (min(v.numel(), 1_000_000),), device=v.device)]
        self.ascale['r0'] = max(torch.quantile(v, q).item(), 1e-6) / 127.0
        self.aq = aq


# ----------------------------------------------------------------------------- size and MAC accounting
def layer_cost(L, kin, kout, b, dim):
    """Deployed bits of one layer: packed weights + 32-bit bias + 32-bit per-channel scale (if quantized)."""
    k = kernel_numel(L, dim)
    if L['kind'] == 'conv' and L['groups'] > 1:
        w = kout * k                         # depth-wise: one filter per kept channel
    else:
        w = kout * kin * k
    bb = 32 if b is None else b
    return w * bb + kout * (32 + (0 if b is None else 32))


def group_keep(A, keeps, g, L=None):
    if g == 'in': return A['layers'][0]['cin']
    if g == 'out': return A['layers'][-1]['cout']
    return keeps[g]


def model_size_bits(A, keeps, bits):
    tot = 0
    for lid, L in enumerate(A['layers']):
        tot += layer_cost(L, group_keep(A, keeps, L['gin']), group_keep(A, keeps, L['gout']), bits[lid], A['dim'])
    return tot


def model_macs(A, keeps):
    tot = 0
    for L in A['layers']:
        kin, kout = group_keep(A, keeps, L['gin']), group_keep(A, keeps, L['gout'])
        n = int(np.prod(L['osize'])); k = kernel_numel(L, A['dim'])
        tot += n * kout * k * (1 if (L['kind'] == 'conv' and L['groups'] > 1) else kin)
    return tot
