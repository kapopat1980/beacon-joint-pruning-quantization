"""Shared code: datasets, models, BN folding, quantizers, sensitivity, DP allocator."""
import os, glob, gzip, math, json, time, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.io import wavfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get('BEACON_DATA', os.path.join(ROOT, 'data'))
CACHE = os.path.join(ROOT, 'cache')
os.makedirs(CACHE, exist_ok=True)


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)

# ----------------------------------------------------------------------------- data

def _mel_fb(sr, n_fft, n_mels, fmin=20.0, fmax=None):
    fmax = fmax or sr / 2
    hz2mel = lambda f: 2595 * np.log10(1 + f / 700.0)
    mel2hz = lambda m: 700 * (10 ** (m / 2595.0) - 1)
    mels = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)
    hz = mel2hz(mels)
    bins = np.fft.rfftfreq(n_fft, 1.0 / sr)
    fb = np.zeros((n_mels, len(bins)), dtype=np.float32)
    for i in range(n_mels):
        l, c, r = hz[i], hz[i + 1], hz[i + 2]
        up = (bins - l) / (c - l); down = (r - bins) / (r - c)
        fb[i] = np.maximum(0, np.minimum(up, down))
    return torch.tensor(fb)


def load_fsdd():
    """Free Spoken Digit Dataset, speaker-independent protocol: speaker 'theo' -> test,
    speaker 'yweweler' -> validation, remaining four speakers -> training.
    Features: 40-band log-mel, n_fft=256, hop=128, 1 s at 8 kHz."""
    cp = f'{CACHE}/fsdd.pt'
    if os.path.exists(cp):
        return torch.load(cp)
    files = sorted(glob.glob(f'{DATA}/fsdd/recordings/*.wav'))
    fb = _mel_fb(8000, 256, 40)
    X, y, idx, spks = [], [], [], []
    for f in files:
        d, spk, i = os.path.basename(f)[:-4].split('_')
        sr, w = wavfile.read(f)
        w = w.astype(np.float32)
        if w.ndim > 1: w = w.mean(1)
        w = w / (np.abs(w).max() + 1e-8)
        L = 8000
        if len(w) >= L:
            s = (len(w) - L) // 2; w = w[s:s + L]
        else:
            p = L - len(w); w = np.pad(w, (p // 2, p - p // 2))
        st = torch.stft(torch.tensor(w), 256, 128, window=torch.hann_window(256), return_complex=True)
        mel = torch.log(fb @ (st.abs() ** 2) + 1e-6)  # [40, 63]
        X.append(mel); y.append(int(d)); idx.append(int(i)); spks.append(spk)
    X = torch.stack(X).unsqueeze(1); y = torch.tensor(y); idx = torch.tensor(idx)
    spk = np.array(spks); te = torch.tensor(spk == 'theo'); va = torch.tensor(spk == 'yweweler'); tr = ~(te | va)
    mu, sd = X[tr].mean(), X[tr].std()
    X = (X - mu) / sd
    out = dict(Xtr=X[tr], ytr=y[tr], Xva=X[va], yva=y[va], Xte=X[te], yte=y[te], ncls=10)
    torch.save(out, cp)
    return out


def _idx(path):
    with gzip.open(path) as f:
        data = f.read()
    if data[2] == 8 and data[3] == 3:
        n, r, c = np.frombuffer(data[4:16], '>i4')
        return np.frombuffer(data[16:], np.uint8).reshape(n, r, c)
    return np.frombuffer(data[8:], np.uint8)


def load_fmnist():
    cp = f'{CACHE}/fmnist.pt'
    if os.path.exists(cp):
        return torch.load(cp)
    Xtr = _idx(f'{DATA}/fm_train-images-idx3-ubyte.gz'); ytr = _idx(f'{DATA}/fm_train-labels-idx1-ubyte.gz')
    Xte = _idx(f'{DATA}/fm_t10k-images-idx3-ubyte.gz'); yte = _idx(f'{DATA}/fm_t10k-labels-idx1-ubyte.gz')
    Xtr = torch.tensor(Xtr.copy()).float().div(255).unsqueeze(1); Xte = torch.tensor(Xte.copy()).float().div(255).unsqueeze(1)
    ytr = torch.tensor(ytr.copy()).long(); yte = torch.tensor(yte.copy()).long()
    mu, sd = 0.2860, 0.3530
    Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd
    g = torch.Generator().manual_seed(1234); p = torch.randperm(len(Xtr), generator=g)
    va, tr = p[:5000], p[5000:]
    out = dict(Xtr=Xtr[tr], ytr=ytr[tr], Xva=Xtr[va], yva=ytr[va], Xte=Xte, yte=yte, ncls=10)
    torch.save(out, cp)
    return out


def load_har():
    """UCI-HAR raw inertial windows (9 x 128). Official subject-disjoint test split.
    Validation: training subjects {25,26,27,28,29,30} held out (subject-disjoint)."""
    cp = f'{CACHE}/har.pt'
    if os.path.exists(cp):
        return torch.load(cp)
    base = f'{DATA}/UCI HAR Dataset'
    sig = ['body_acc_x', 'body_acc_y', 'body_acc_z', 'body_gyro_x', 'body_gyro_y', 'body_gyro_z',
           'total_acc_x', 'total_acc_y', 'total_acc_z']
    def load(split):
        X = np.stack([np.loadtxt(f'{base}/{split}/Inertial Signals/{s}_{split}.txt', dtype=np.float32) for s in sig], 1)
        y = np.loadtxt(f'{base}/{split}/y_{split}.txt', dtype=np.int64) - 1
        sub = np.loadtxt(f'{base}/{split}/subject_{split}.txt', dtype=np.int64)
        return torch.tensor(X), torch.tensor(y), torch.tensor(sub)
    Xa, ya, sa = load('train'); Xte, yte, _ = load('test')
    vam = torch.isin(sa, torch.tensor([25, 26, 27, 28, 29, 30]))
    Xtr, ytr, Xva, yva = Xa[~vam], ya[~vam], Xa[vam], ya[vam]
    mu = Xtr.mean((0, 2), keepdim=True); sd = Xtr.std((0, 2), keepdim=True)
    f = lambda x: (x - mu) / sd
    out = dict(Xtr=f(Xtr), ytr=ytr, Xva=f(Xva), yva=yva, Xte=f(Xte), yte=yte, ncls=6)
    torch.save(out, cp)
    return out


LOADERS = dict(audio=load_fsdd, image=load_fmnist, sensor=load_har)

# conv spec: (cin, cout, k, pool)
SPECS = {
    'audio': dict(dim=2, layers=[(1, 16, 3, 2), (16, 32, 3, 2), (32, 64, 3, 1), (64, 64, 3, 2), (64, 128, 3, 1)], ncls=10),
    'image': dict(dim=2, layers=[(1, 16, 3, 2), (16, 32, 3, 1), (32, 48, 3, 2), (48, 64, 3, 1), (64, 128, 3, 1)], ncls=10),
    'sensor': dict(dim=1, layers=[(9, 32, 5, 1), (32, 64, 5, 2), (64, 64, 5, 1), (64, 128, 5, 2), (128, 128, 3, 1)], ncls=6),
}

# ----------------------------------------------------------------------------- FP32 model

class Net(nn.Module):
    def __init__(self, spec):
        super().__init__()
        Conv = nn.Conv2d if spec['dim'] == 2 else nn.Conv1d
        BN = nn.BatchNorm2d if spec['dim'] == 2 else nn.BatchNorm1d
        self.dim = spec['dim']
        self.convs = nn.ModuleList(); self.bns = nn.ModuleList(); self.pools = []
        for cin, cout, k, p in spec['layers']:
            self.convs.append(Conv(cin, cout, k, padding=k // 2, bias=False)); self.bns.append(BN(cout)); self.pools.append(p)
        self.fc = nn.Linear(spec['layers'][-1][1], spec['ncls'])

    def forward(self, x):
        pool = F.max_pool2d if self.dim == 2 else F.max_pool1d
        for c, b, p in zip(self.convs, self.bns, self.pools):
            x = F.relu(b(c(x)))
            if p > 1: x = pool(x, p)
        x = x.mean(dim=tuple(range(2, x.dim())))
        return self.fc(x)


def augment(x, ds):
    if ds == 'image':
        flip = torch.rand(x.shape[0]) < 0.5
        x = x.clone(); x[flip] = x[flip].flip(-1)
        return x
    if ds == 'audio':
        s = int(torch.randint(-6, 7, (1,)))
        return torch.roll(x, s, dims=-1)
    if ds == 'sensor':
        return x * (1 + 0.05 * torch.randn(x.shape[0], x.shape[1], 1))
    return x


@torch.no_grad()
def evaluate(model, X, y, bs=1000):
    model.eval(); correct = 0; preds = []
    for i in range(0, len(X), bs):
        o = model(X[i:i + bs]); p = o.argmax(1); preds.append(p)
        correct += (p == y[i:i + bs]).sum().item()
    return correct / len(X), torch.cat(preds)


def macro_f1(pred, y, ncls):
    f = []
    for c in range(ncls):
        tp = ((pred == c) & (y == c)).sum().item(); fp = ((pred == c) & (y != c)).sum().item(); fn = ((pred != c) & (y == c)).sum().item()
        f.append(0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def train_fp32(ds, D, seed, epochs, bs=128, lr=2e-3, log=print):
    set_seed(seed)
    m = Net(SPECS[ds])
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    n = len(D['Xtr']); steps = epochs * math.ceil(n / bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.15)
    best, best_sd = -1, None
    for ep in range(epochs):
        m.train(); perm = torch.randperm(n)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            loss = F.cross_entropy(m(augment(D['Xtr'][b], ds)), D['ytr'][b], label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        va, _ = evaluate(m, D['Xva'], D['yva'])
        if va >= best: best, best_sd = va, {k: v.clone() for k, v in m.state_dict().items()}
        log(f'  [fp32 {ds} s{seed}] ep{ep} val={va:.4f}')
    m.load_state_dict(best_sd)
    return m

# ----------------------------------------------------------------------------- quantizers

def round_ste(x):
    return (x.round() - x).detach() + x


def grad_scale(x, g):
    return (x - x * g).detach() + x * g


def qrange(b):
    return 2 ** (b - 1), 2 ** (b - 1) - 1   # Qn, Qp (signed, symmetric grid)


def mse_step_init(w, b, grid=60):
    """Per-output-channel step size minimising ||Q(w)-w||^2 (used by PTQ and as LSQ init)."""
    Qn, Qp = qrange(b)
    wf = w.reshape(w.shape[0], -1)
    mx = wf.abs().max(1).values.clamp_min(1e-8)
    best_err = torch.full_like(mx, float('inf')); best_s = mx / Qp
    for a in torch.linspace(0.15, 1.0, grid):
        s = (a * mx / Qp).unsqueeze(1)
        q = torch.clamp(torch.round(wf / s), -Qn, Qp) * s
        e = ((q - wf) ** 2).sum(1)
        better = e < best_err
        best_err = torch.where(better, e, best_err); best_s = torch.where(better, s.squeeze(1), best_s)
    return best_s


def quant_w(w, s, b, lsq=True):
    Qn, Qp = qrange(b)
    shape = (-1,) + (1,) * (w.dim() - 1)
    s = s.abs().view(shape) + 1e-12
    if lsq:
        g = 1.0 / math.sqrt(w[0].numel() * Qp)
        s = grad_scale(s, g)
    return round_ste(torch.clamp(w / s, -Qn, Qp)) * s


def fq_u8(x, s):
    return round_ste(torch.clamp(x / s, 0, 255)) * s


def fq_s8(x, s):
    return round_ste(torch.clamp(x / s, -127, 127)) * s

# ----------------------------------------------------------------------------- folded, compressible network

class QNet(nn.Module):
    """BN-folded network. Every layer l (convs then FC) has a weight bit-width bits[l]
    (None = FP32) and conv layers have an output-channel keep mask. Activations: 8-bit."""
    def __init__(self, fp: Net):
        super().__init__()
        self.dim = fp.dim; self.pools = list(fp.pools)
        Ws, bs = [], []
        for c, bn in zip(fp.convs, fp.bns):
            g = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            shape = (-1,) + (1,) * (c.weight.dim() - 1)
            Ws.append(c.weight.detach() * g.detach().view(shape))
            bs.append((bn.bias - bn.running_mean * g).detach())
        Ws.append(fp.fc.weight.detach().clone()); bs.append(fp.fc.bias.detach().clone())
        self.W = nn.ParameterList([nn.Parameter(w.clone()) for w in Ws])
        self.B = nn.ParameterList([nn.Parameter(b.clone()) for b in bs])
        self.L = len(Ws) - 1
        self.ksz = [w[0, 0].numel() for w in Ws]
        self.cout = [w.shape[0] for w in Ws]; self.cin = [w.shape[1] for w in Ws]
        for l in range(self.L):
            self.register_buffer(f'm{l}', torch.ones(self.cout[l]))
        self.S = nn.ParameterList([nn.Parameter(torch.ones(w.shape[0])) for w in Ws])
        self.bits = [None] * (self.L + 1)
        self.aq = False
        self.register_buffer('a_scale', torch.ones(self.L)); self.register_buffer('in_scale', torch.ones(1))
        self.capture = False

    def mask(self, l):
        return getattr(self, f'm{l}')

    def set_mask(self, l, m):
        getattr(self, f'm{l}').copy_(m)

    def keep(self, l):
        return int(self.mask(l).sum().item())

    def configure(self, bits, init_steps=True):
        self.bits = list(bits)
        if init_steps:
            with torch.no_grad():
                for l, b in enumerate(bits):
                    if b is not None:
                        self.S[l].data.copy_(mse_step_init(self._masked_w(l), b))

    def _masked_w(self, l):
        w = self.W[l]
        if l < self.L:
            w = w * self.mask(l).view((-1,) + (1,) * (w.dim() - 1))
        if l > 0:  # zero input columns of pruned previous channels (purely cosmetic: inputs are zero anyway)
            m = self.mask(l - 1)
            w = w * m.view((1, -1) + (1,) * (w.dim() - 2))
        return w

    @torch.no_grad()
    def calibrate_acts(self, X, q=0.9999):
        aq, self.aq = self.aq, False
        acts = []
        self._record = acts
        self.forward(X)
        self._record = None
        for l, a in enumerate(acts):
            v = a.flatten()
            if v.numel() > 2_000_000: v = v[torch.randint(0, v.numel(), (2_000_000,))]
            self.a_scale[l] = max(torch.quantile(v, q).item(), 1e-6) / 255.0
        v = X.flatten()
        if v.numel() > 2_000_000: v = v[torch.randint(0, v.numel(), (2_000_000,))]
        self.in_scale[0] = torch.quantile(v.abs(), q).item() / 127.0
        self.aq = aq

    _record = None

    def forward(self, x):
        conv = F.conv2d if self.dim == 2 else F.conv1d
        pool = F.max_pool2d if self.dim == 2 else F.max_pool1d
        if self.aq: x = fq_s8(x, self.in_scale[0])
        self.acts = []
        for l in range(self.L):
            w = self._masked_w(l); b = self.B[l] * self.mask(l)
            if self.bits[l] is not None: w = quant_w(w, self.S[l], self.bits[l])
            x = F.relu(conv(x, w, b, padding=w.shape[-1] // 2))
            if self._record is not None: self._record.append(x.detach())
            if self.aq: x = fq_u8(x, self.a_scale[l])
            if self.capture:
                x.retain_grad(); self.acts.append(x)
            if self.pools[l] > 1: x = pool(x, self.pools[l])
        x = x.mean(dim=tuple(range(2, x.dim())))
        w = self._masked_w(self.L)
        if self.bits[self.L] is not None: w = quant_w(w, self.S[self.L], self.bits[self.L])
        return F.linear(x, w, self.B[self.L])

    # ---- size accounting (deployed, BN folded; pruned channels physically removed) ----
    def size_bits(self, bits=None, keeps=None):
        bits = bits or self.bits
        keeps = keeps or [self.keep(l) for l in range(self.L)]
        return size_bits_cfg(self.cin, self.cout, self.ksz, bits, keeps)


def size_bits_cfg(cin, cout, ksz, bits, keeps):
    L = len(cout) - 1; tot = 0
    for l in range(L + 1):
        co = keeps[l] if l < L else cout[l]
        ci = cin[l] if l == 0 else keeps[l - 1]
        b = 32 if bits[l] is None else bits[l]
        tot += co * ci * ksz[l] * b + co * (32 + (32 if bits[l] is not None else 0))  # weights + bias + per-channel scale
    return tot


def macs_cfg(spec, keeps, in_shape):
    """Multiply-accumulates for the compact deployed model."""
    sp = list(in_shape[1:]); tot = 0; cin = in_shape[0]
    for l, (ci, co, k, p) in enumerate(spec['layers']):
        co_k = keeps[l]
        n = int(np.prod(sp))
        tot += n * co_k * cin * (k ** spec['dim'])
        cin = co_k
        if p > 1: sp = [s // p for s in sp]
    tot += cin * spec['ncls']
    return tot

# ----------------------------------------------------------------------------- channel saliency

def taylor_importance(q: QNet, X, y, bs=256):
    q.capture = True; imp = [torch.zeros(c) for c in q.cout[:-1]]
    for i in range(0, len(X), bs):
        q.zero_grad()
        out = q(X[i:i + bs]); F.cross_entropy(out, y[i:i + bs], reduction='sum').backward()
        for l, a in enumerate(q.acts):
            red = tuple(d for d in range(a.dim()) if d != 1 and d != 0)
            imp[l] += (a * a.grad).sum(dim=red).abs().sum(0).detach()
    q.capture = False; q.zero_grad()
    return imp


def l1_importance(q: QNet):
    return [q.W[l].detach().abs().reshape(q.cout[l], -1).sum(1) for l in range(q.L)]


def mask_from_importance(imp, keep):
    m = torch.zeros_like(imp)
    m[torch.argsort(imp, descending=True)[:keep]] = 1
    return m

# ----------------------------------------------------------------------------- DP allocator (chain-coupled multiple-choice knapsack)

def keep_count(c, r):
    return max(1, int(round(c * (1 - r))))


def dp_allocate(cin, cout, ksz, R, Bset, delta, budget_bits, nbins=3000):
    """Wrapper: solves on a discretised budget and verifies the exact deployed size;
    shrinks the discretised budget by 0.1% steps until the exact size is within budget."""
    L = len(cout) - 1
    for rnd in (round, math.floor):   # floor-rounded unit costs as fallback for budgets met with equality
        for k in range(200):
            res = _dp(cin, cout, ksz, R, Bset, delta, budget_bits * (1 - 0.001 * k), budget_bits, nbins, rnd)
            if res is None: continue
            rs, bs, obj = res
            keeps = [keep_count(cout[l], rs[l]) for l in range(L)]
            if size_bits_cfg(cin, cout, ksz, bs, keeps) <= budget_bits: return rs, bs, obj
    raise RuntimeError('no feasible allocation')


def _dp(cin, cout, ksz, R, Bset, delta, budget_bits, true_budget, nbins, rnd=round):
    """Exact (up to cost discretisation, rounded up => always feasible) minimisation of
    sum_l delta[l][(ri,bi)] s.t. deployed size <= budget, where the cost of layer l depends
    on its own keep ratio AND the previous layer's keep ratio (input channels).
    delta[l] : array [len(R), len(Bset)] (FC layer uses row 0 only)."""
    L = len(cout) - 1
    unit = budget_bits / nbins
    INF = np.inf
    # state: index of previous keep ratio. layer 0 has a single virtual prev state (input, keep=1)
    best = {None: np.full(nbins + 1, INF)}; best[None][0] = 0.0
    back = []
    for l in range(L + 1):
        new = {}; bp = {}
        Rl = R if l < L else [0.0]
        for ri, r in enumerate(Rl):
            arr = np.full(nbins + 1, INF); ptr = np.full((nbins + 1, 2), -1, dtype=np.int64)
            co = keep_count(cout[l], r) if l < L else cout[l]
            for pk, prev in best.items():
                ci = cin[l] if pk is None else keep_count(cin[l], R[pk])
                for bi, b in enumerate(Bset):
                    d = delta[l][ri, bi]
                    if not np.isfinite(d): continue
                    c = int(rnd((co * ci * ksz[l] * b + co * 64) / unit))
                    if c > nbins: continue
                    cand = np.full(nbins + 1, INF); cand[c:] = prev[:nbins + 1 - c] + d
                    better = cand < arr
                    arr[better] = cand[better]
                    ptr[better, 0] = -2 if pk is None else pk; ptr[better, 1] = bi
            new[ri] = arr; bp[ri] = ptr
        back.append(bp); best = new
    arr = best[0]; c = int(np.argmin(arr)); obj = arr[c]
    if not np.isfinite(obj): return None
    # backtrack
    cfg_r = [0] * (L + 1); cfg_b = [0] * (L + 1); ri = 0
    for l in range(L, -1, -1):
        pk, bi = back[l][ri][c]
        cfg_r[l] = ri; cfg_b[l] = bi
        Rl = R if l < L else [0.0]
        co = keep_count(cout[l], Rl[ri]) if l < L else cout[l]
        ci = cin[l] if pk == -2 else keep_count(cin[l], R[pk])
        c -= int(rnd((co * ci * ksz[l] * Bset[bi] + co * 64) / unit))
        ri = 0 if pk == -2 else pk
    rs = [R[cfg_r[l]] for l in range(L)]
    bs = [Bset[cfg_b[l]] for l in range(L + 1)]
    return rs, bs, obj


def kl_div(p_logits, q_logits):
    p = F.log_softmax(p_logits, 1); q = F.log_softmax(q_logits, 1)
    return (p.exp() * (p - q)).sum(1).mean().item()
