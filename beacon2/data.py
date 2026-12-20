"""Dataset preparation. All datasets are turned into tensors once (cached as .pt) and kept on the device.
CIFAR-10/100 : torchvision download; 45k/5k seeded train/val split of the official training set; official test set.
Speech Commands v0.02 : 35 keywords, official validation_list/testing_list split; 40-band log-mel, 1 s @16 kHz -> 40x101.
UCI-HAR : raw 9x128 inertial windows; official subject-disjoint test split; training subjects 25-30 -> validation.
"""
import os, glob, tarfile, zipfile, urllib.request
import numpy as np
import torch
import torch.nn.functional as F

DATA = os.environ.get('BEACON_DATA', './data')
CIFAR_MEAN = {10: (0.4914, 0.4822, 0.4465), 100: (0.5071, 0.4865, 0.4409)}
CIFAR_STD = {10: (0.2470, 0.2435, 0.2616), 100: (0.2673, 0.2564, 0.2762)}


def _split(n, nval, seed=1234):
    g = torch.Generator().manual_seed(seed); p = torch.randperm(n, generator=g)
    return p[nval:], p[:nval]


def cifar(nc):
    cp = f'{DATA}/cifar{nc}.pt'
    if os.path.exists(cp): return torch.load(cp)
    import torchvision
    C = torchvision.datasets.CIFAR10 if nc == 10 else torchvision.datasets.CIFAR100
    tr = C(DATA, train=True, download=True); te = C(DATA, train=False, download=True)
    f = lambda d: torch.tensor(d.data).permute(0, 3, 1, 2).contiguous()          # uint8 N,3,32,32
    Xa, ya = f(tr), torch.tensor(tr.targets); Xte, yte = f(te), torch.tensor(te.targets)
    itr, iva = _split(len(Xa), 5000)
    out = dict(Xtr=Xa[itr], ytr=ya[itr], Xva=Xa[iva], yva=ya[iva], Xte=Xte, yte=yte, ncls=nc, kind='image',
               mean=CIFAR_MEAN[nc], std=CIFAR_STD[nc])
    torch.save(out, cp); return out


SC_URL = 'http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz'


def _mel_fb(sr, n_fft, n_mels, fmin=20.0):
    hz2mel = lambda f: 2595 * np.log10(1 + f / 700.0); mel2hz = lambda m: 700 * (10 ** (m / 2595.0) - 1)
    hz = mel2hz(np.linspace(hz2mel(fmin), hz2mel(sr / 2), n_mels + 2)); bins = np.fft.rfftfreq(n_fft, 1.0 / sr)
    fb = np.zeros((n_mels, len(bins)), np.float32)
    for i in range(n_mels):
        l, c, r = hz[i], hz[i + 1], hz[i + 2]
        fb[i] = np.maximum(0, np.minimum((bins - l) / (c - l), (r - bins) / (r - c)))
    return torch.tensor(fb)


def speech_commands(device='cpu'):
    cp = f'{DATA}/speechcommands.pt'
    if os.path.exists(cp): return torch.load(cp)
    from scipy.io import wavfile
    root = f'{DATA}/speech_commands_v0.02'
    if not os.path.exists(f'{root}/testing_list.txt'):
        os.makedirs(root, exist_ok=True); tgz = f'{DATA}/sc.tar.gz'
        if not os.path.exists(tgz): urllib.request.urlretrieve(SC_URL, tgz)
        with tarfile.open(tgz) as t: t.extractall(root)
        os.remove(tgz)
    words = sorted(d for d in os.listdir(root) if os.path.isdir(f'{root}/{d}') and not d.startswith('_'))
    val = set(open(f'{root}/validation_list.txt').read().split()); test = set(open(f'{root}/testing_list.txt').read().split())
    files, labels, split = [], [], []
    for wi, w in enumerate(words):
        for f in sorted(glob.glob(f'{root}/{w}/*.wav')):
            rel = f'{w}/{os.path.basename(f)}'; files.append(f); labels.append(wi)
            split.append(2 if rel in test else (1 if rel in val else 0))
    fb = _mel_fb(16000, 480, 40).to(device); win = torch.hann_window(480, device=device)
    feats = []
    for i in range(0, len(files), 2048):
        batch = []
        for f in files[i:i + 2048]:
            sr, w = wavfile.read(f); w = w.astype(np.float32) / 32768.0
            w = w[:16000] if len(w) >= 16000 else np.pad(w, (0, 16000 - len(w)))
            batch.append(w)
        x = torch.tensor(np.stack(batch), device=device)
        st = torch.stft(x, 480, 160, window=win, return_complex=True)          # B, 241, 101
        feats.append(torch.log(fb @ st.abs() ** 2 + 1e-6).half().cpu())
    X = torch.cat(feats).unsqueeze(1); y = torch.tensor(labels); s = torch.tensor(split)
    mu, sd = X[s == 0].float().mean(), X[s == 0].float().std()
    X = ((X.float() - mu) / sd).half()
    out = dict(Xtr=X[s == 0], ytr=y[s == 0], Xva=X[s == 1], yva=y[s == 1], Xte=X[s == 2], yte=y[s == 2], ncls=len(words), kind='audio', words=words)
    torch.save(out, cp); return out


HAR_URLS = ['https://github.com/MaxBenChrist/human-activity-dataset/raw/master/UCI%20HAR%20Dataset.zip',
            'https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip']


def har():
    cp = f'{DATA}/har.pt'
    if os.path.exists(cp): return torch.load(cp)
    base = f'{DATA}/UCI HAR Dataset'
    if not os.path.exists(base):
        os.makedirs(DATA, exist_ok=True); z = f'{DATA}/har.zip'
        for u in HAR_URLS:
            try:
                urllib.request.urlretrieve(u, z); zf = zipfile.ZipFile(z)
                inner = [n for n in zf.namelist() if n.endswith('.zip')]
                if inner:
                    zf.extract(inner[0], DATA); zipfile.ZipFile(f'{DATA}/{inner[0]}').extractall(DATA)
                else:
                    zf.extractall(DATA)
                if os.path.exists(base): break
            except Exception as e:
                print('HAR download failed from', u, e)
    sig = ['body_acc_x', 'body_acc_y', 'body_acc_z', 'body_gyro_x', 'body_gyro_y', 'body_gyro_z', 'total_acc_x', 'total_acc_y', 'total_acc_z']
    def load(sp):
        X = np.stack([np.loadtxt(f'{base}/{sp}/Inertial Signals/{s}_{sp}.txt', dtype=np.float32) for s in sig], 1)
        return torch.tensor(X), torch.tensor(np.loadtxt(f'{base}/{sp}/y_{sp}.txt', dtype=np.int64) - 1), torch.tensor(np.loadtxt(f'{base}/{sp}/subject_{sp}.txt', dtype=np.int64))
    Xa, ya, sa = load('train'); Xte, yte, _ = load('test')
    vm = torch.isin(sa, torch.tensor([25, 26, 27, 28, 29, 30]))
    Xtr, ytr, Xva, yva = Xa[~vm], ya[~vm], Xa[vm], ya[vm]
    mu = Xtr.mean((0, 2), keepdim=True); sd = Xtr.std((0, 2), keepdim=True); f = lambda x: (x - mu) / sd
    out = dict(Xtr=f(Xtr), ytr=ytr, Xva=f(Xva), yva=yva, Xte=f(Xte), yte=yte, ncls=6, kind='sensor')
    torch.save(out, cp); return out


def synthetic(task):
    """Random data with the right shapes, used only for smoke tests."""
    shp, nc = dict(cifar10=((3, 32, 32), 10), cifar100=((3, 32, 32), 100), speechcmd=((1, 40, 101), 35), har=((9, 128), 6))[task]
    g = torch.Generator().manual_seed(0)
    mk = lambda n: (torch.randint(0, 256, (n,) + shp, generator=g).to(torch.uint8) if task.startswith('cifar') else torch.randn((n,) + shp, generator=g),
                    torch.randint(0, nc, (n,), generator=g))
    (Xtr, ytr), (Xva, yva), (Xte, yte) = mk(1200), mk(300), mk(300)
    d = dict(Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva, Xte=Xte, yte=yte, ncls=nc, kind='image' if task.startswith('cifar') else 'x')
    if task.startswith('cifar'): d.update(mean=CIFAR_MEAN[10], std=CIFAR_STD[10])
    return d


TASKS = dict(cifar10=('resnet20', lambda: cifar(10)), cifar100=('mbv2_050', lambda: cifar(100)),
             speechcmd=('kwsres', speech_commands), har=('har1d', har))


class Feeder:
    """Keeps a dataset on the device; returns normalised float batches with augmentation for training."""
    def __init__(self, D, device):
        self.D = D; self.dev = device; self.kind = D['kind']
        for k in ['Xtr', 'Xva', 'Xte']: D[k] = D[k].to(device)
        for k in ['ytr', 'yva', 'yte']: D[k] = D[k].to(device)
        if self.kind == 'image':
            self.mean = torch.tensor(D['mean'], device=device).view(1, 3, 1, 1); self.std = torch.tensor(D['std'], device=device).view(1, 3, 1, 1)

    def prep(self, x):
        if self.kind == 'image': return (x.float() / 255.0 - self.mean) / self.std
        return x.float()

    def augment(self, x):
        if self.kind == 'image':                            # random crop (pad 4) + horizontal flip, on device
            n = x.shape[0]
            x = F.pad(x, (4, 4, 4, 4))
            i = torch.randint(0, 9, (n,), device=x.device); j = torch.randint(0, 9, (n,), device=x.device)
            idx_r = (i.view(n, 1) + torch.arange(32, device=x.device).view(1, 32))
            idx_c = (j.view(n, 1) + torch.arange(32, device=x.device).view(1, 32))
            x = x[torch.arange(n, device=x.device).view(n, 1, 1, 1), torch.arange(3, device=x.device).view(1, 3, 1, 1),
                  idx_r.view(n, 1, 32, 1), idx_c.view(n, 1, 1, 32)]
            flip = torch.rand(n, device=x.device) < 0.5
            return torch.where(flip.view(n, 1, 1, 1), x.flip(-1), x)
        if self.kind == 'audio':                            # random time shift up to +-10 frames
            return torch.roll(x, int(torch.randint(-10, 11, (1,))), dims=-1)
        if self.kind == 'sensor':
            return x * (1 + 0.05 * torch.randn(x.shape[0], x.shape[1], 1, device=x.device))
        return x

    def batches(self, split, bs, train=False, n=None):
        X, y = self.D['X' + split], self.D['y' + split]
        N = len(X); idx = torch.randperm(N, device=self.dev) if train else torch.arange(N, device=self.dev)
        if n is not None: idx = idx[:n]
        for i in range(0, len(idx), bs):
            b = idx[i:i + bs]; x = self.prep(X[b])
            if train: x = self.augment(x)
            yield x, y[b]

    def take(self, split, idx):
        return self.prep(self.D['X' + split][idx]), self.D['y' + split][idx]
