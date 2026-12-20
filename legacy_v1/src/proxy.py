"""Main experiment driver.  usage: python run.py <dataset> <seed> [--ablate-all]"""
import sys, os, json, math, time, copy
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
from common import *
RES = os.path.join(ROOT, 'results')

ds, seed = sys.argv[1], int(sys.argv[2])
ABL_ALL = '--ablate-all' in sys.argv
torch.set_num_threads(int(os.environ.get('NT', '2')))
CFG = dict(audio=dict(pre=40, ft=12), image=dict(pre=10, ft=2, sub=20000), sensor=dict(pre=30, ft=8))[ds]
if os.environ.get('QUICK'): CFG = dict(pre=1, ft=1)
R = [0.0, 0.25, 0.5, 0.75]
BSET = [2, 3, 4, 5, 6, 8]
BUDGETS = [float(x) if '.' in x else int(x) for x in os.environ.get('BUDGETS', '4,3,2,1.5').split(',')]
OUT = f'{RES}/proxy_{ds}_unused.json'
os.makedirs(os.path.dirname(OUT), exist_ok=True)
logf = open(f'{RES}/proxy_{ds}.log', 'a')
def log(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); logf.write(s + '\n'); logf.flush()

D = LOADERS[ds]()
spec = SPECS[ds]
ckpt = f'{CACHE}/{ds}_fp32_s{seed}.pt'
t0 = time.time()
assert os.path.exists(ckpt)
if True:
    fp = Net(spec); fp.load_state_dict(torch.load(ckpt))
else:
    fp = train_fp32(ds, D, seed, CFG['pre'], log=log)
    if not os.environ.get('QUICK'): torch.save(fp.state_dict(), ckpt)
fp.eval()
log(f'pretrain done {time.time()-t0:.0f}s')
fp_acc, fp_pred = evaluate(fp, D['Xte'], D['yte'])
set_seed(seed + 100)
cal_idx = torch.randperm(len(D['Xtr']))[:512]
Xc, yc = D['Xtr'][cal_idx], D['ytr'][cal_idx]
with torch.no_grad(): ref_logits = fp(Xc)

base = QNet(fp); base.eval()
LAMBDA = 0.05


def dmetric(p_logits, q_logits):
    """Output damage: top-1 prediction flip rate w.r.t. FP32 plus a small KL term that smooths ties."""
    flip = (p_logits.argmax(1) != q_logits.argmax(1)).float().mean().item()
    return flip + LAMBDA * kl_div(p_logits, q_logits)



base.calibrate_acts(Xc)
set_seed(seed + 300)
Xt = D['Xtr'][torch.randperm(len(D['Xtr']))[:1024]]
with torch.no_grad(): ref_t = fp(Xt)
in_shape = tuple(D['Xtr'].shape[1:])
full_keeps = base.cout[:-1]
N_W = sum(base.cout[l] * base.cin[l] * base.ksz[l] for l in range(base.L + 1))
FP_BITS = size_bits_cfg(base.cin, base.cout, base.ksz, [None] * (base.L + 1), full_keeps)
results = dict(dataset=ds, seed=seed, fp32_acc=fp_acc, fp32_f1=macro_f1(fp_pred, D['yte'], D['ncls']),
               n_weights=N_W, fp32_bits=FP_BITS, fp32_macs=macs_cfg(spec, full_keeps, in_shape), runs=[])
# A8 only (no weight quant) reference
q = copy.deepcopy(base); q.aq = True
results['a8_acc'] = evaluate(q, D['Xte'], D['yte'])[0]
log(f'FP32 acc={fp_acc:.4f}  A8-only acc={results["a8_acc"]:.4f}  N_W={N_W}')

# ------------------------------------------------------------------ sensitivities
t1 = time.time()
taylor = taylor_importance(copy.deepcopy(base), Xc, yc)
l1imp = l1_importance(base)


def kl_tables(imp, Rset):
    """Proposed: empirical output-KL for every (layer, keep ratio, bit-width)."""
    q = copy.deepcopy(base); q.aq = True; q.configure([None] * (q.L + 1), init_steps=False)
    with torch.no_grad(): kl0 = dmetric(ref_t, q(Xt))
    tabs = []
    for l in range(q.L + 1):
        Rl = Rset if l < q.L else [0.0]
        T = np.zeros((len(Rl), len(BSET)))
        for ri, r in enumerate(Rl):
            qq = copy.deepcopy(q)
            if l < q.L and r > 0:
                qq.set_mask(l, mask_from_importance(imp[l], keep_count(q.cout[l], r)))
            for bi, b in enumerate(BSET):
                bits = [None] * (q.L + 1); bits[l] = b
                qq.configure(bits)
                with torch.no_grad(): T[ri, bi] = max(dmetric(ref_t, qq(Xt)) - kl0, 0.0)
        tabs.append(T)
    return tabs


def hessian_tables(n_v=32):
    """HAWQ-V2-style: mean Hessian trace (Hutchinson) x quantisation perturbation norm."""
    q = copy.deepcopy(base); q.aq = False
    tabs, traces = [], []
    for l in range(q.L + 1):
        W = q.W[l]
        loss = F.cross_entropy(q(Xc), yc)
        g = torch.autograd.grad(loss, W, create_graph=True)[0]
        tr = 0.0
        for _ in range(n_v):
            v = torch.randint_like(W, 2) * 2 - 1
            Hv = torch.autograd.grad(g, W, v, retain_graph=True)[0]
            tr += (Hv * v).sum().item()
        tr /= n_v; traces.append(tr)
        T = np.zeros((1, len(BSET)))
        for bi, b in enumerate(BSET):
            s = mse_step_init(W.detach(), b)
            Qn, Qp = qrange(b); sh = (-1,) + (1,) * (W.dim() - 1)
            dq = torch.clamp(torch.round(W.detach() / s.view(sh)), -Qn, Qp) * s.view(sh) - W.detach()
            T[0, bi] = max(tr, 0) / W.numel() * (dq ** 2).sum().item()
        tabs.append(T)
    return tabs, traces

T_kl = kl_tables(taylor, R)
T_kl_l1 = kl_tables(l1imp, R)
log(f'sensitivity tables {time.time()-t1:.0f}s')


# ------------------------------------------------------------------ fine-tuning

def finetune(q, epochs, kd, bs=128, lr=5e-4):
    set_seed(seed + 7)
    q.aq = True
    opt = torch.optim.Adam(list(q.W) + list(q.B) + list(q.S), lr=lr)
    N = len(D['Xtr']); n = min(N, CFG.get('sub', N)); steps = epochs * math.ceil(n / bs)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    T = 4.0
    for ep in range(epochs):
        q.train(); perm = torch.randperm(N)[:n]
        for i in range(0, n, bs):
            b = perm[i:i + bs]; x = augment(D['Xtr'][b], ds)
            out = q(x)
            loss = F.cross_entropy(out, D['ytr'][b])
            if kd:
                with torch.no_grad(): t = fp(x)
                kl = F.kl_div(F.log_softmax(out / T, 1), F.log_softmax(t / T, 1), log_target=True, reduction='batchmean') * T * T
                loss = 0.5 * loss + 0.5 * kl
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    q.eval()
    return q


def run(name, B, bits, masks, ft, kd, extra=None):
    t = time.time()
    q = copy.deepcopy(base)
    for l, m in enumerate(masks):
        if m is not None: q.set_mask(l, m)
    q.configure(bits); q.aq = True
    pre_acc = evaluate(q, D['Xte'], D['yte'])[0]
    if ft: finetune(q, CFG['ft'], kd)
    acc, pred = evaluate(q, D['Xte'], D['yte']); va = evaluate(q, D['Xva'], D['yva'])[0]
    keeps = [q.keep(l) for l in range(q.L)]
    sb = q.size_bits()
    rec = dict(method=name, budget=B, bits=bits, keeps=keeps, acc=acc, val=va, pre_ft_acc=pre_acc,
               f1=macro_f1(pred, D['yte'], D['ncls']), size_bits=sb, size_kb=sb / 8 / 1024,
               avg_bits=(sb) / N_W, cr=FP_BITS / sb, macs=macs_cfg(spec, keeps, in_shape),
               budget_bits=budget_of(B), within_budget=bool(sb <= budget_of(B)), secs=time.time() - t)
    if extra: rec.update(extra)
    results['runs'].append(rec)
    log(f'B={B} {name:14s} acc={acc:.4f} (pre {pre_acc:.4f}) size={sb/8/1024:.2f}KB CR={rec["cr"]:.1f} '
        f'macs={rec["macs"]/1e6:.2f}M bits={bits} keeps={keeps} {rec["secs"]:.0f}s')
    json.dump(results, open(OUT, 'w'))
    return rec


def budget_of(B):
    return size_bits_cfg(base.cin, base.cout, base.ksz, [B] * (base.L + 1), full_keeps)



L = base.L
def hessian_tables(n_v=32):
    """HAWQ-V2-style: mean Hessian trace (Hutchinson) x quantisation perturbation norm."""
    q = copy.deepcopy(base); q.aq = False
    tabs, traces = [], []
    for l in range(q.L + 1):
        W = q.W[l]
        loss = F.cross_entropy(q(Xc), yc)
        g = torch.autograd.grad(loss, W, create_graph=True)[0]
        tr = 0.0
        for _ in range(n_v):
            v = torch.randint_like(W, 2) * 2 - 1
            Hv = torch.autograd.grad(g, W, v, retain_graph=True)[0]
            tr += (Hv * v).sum().item()
        tr /= n_v; traces.append(tr)
        T = np.zeros((1, len(BSET)))
        for bi, b in enumerate(BSET):
            s = mse_step_init(W.detach(), b)
            Qn, Qp = qrange(b); sh = (-1,) + (1,) * (W.dim() - 1)
            dq = torch.clamp(torch.round(W.detach() / s.view(sh)), -Qn, Qp) * s.view(sh) - W.detach()
            T[0, bi] = max(tr, 0) / W.numel() * (dq ** 2).sum().item()
        tabs.append(T)
    return tabs, traces


T_h, _ = hessian_tables()
T_klpure = []
q0 = copy.deepcopy(base); q0.aq = True; q0.configure([None] * (L + 1), init_steps=False)
with torch.no_grad(): k0 = kl_div(ref_t, q0(Xt))
for l in range(L + 1):
    Rl = R if l < L else [0.0]; T = np.zeros((len(Rl), len(BSET)))
    for ri, r in enumerate(Rl):
        qq = copy.deepcopy(q0)
        if l < L and r > 0: qq.set_mask(l, mask_from_importance(taylor[l], keep_count(q0.cout[l], r)))
        for bi, b in enumerate(BSET):
            bits = [None] * (L + 1); bits[l] = b; qq.configure(bits)
            with torch.no_grad(): T[ri, bi] = max(kl_div(ref_t, qq(Xt)) - k0, 0)
    T_klpure.append(T)
rng = np.random.default_rng(1); pts = []
for trial in range(60):
    joint = trial >= 30
    ri = [int(rng.integers(0, len(R))) if joint else 0 for _ in range(L)] + [0]
    bi = [int(rng.integers(0, len(BSET))) for _ in range(L + 1)]
    q = copy.deepcopy(base); q.aq = True
    for l in range(L):
        if R[ri[l]] > 0: q.set_mask(l, mask_from_importance(taylor[l], keep_count(q.cout[l], R[ri[l]])))
    q.configure([BSET[b] for b in bi])
    va = evaluate(q, D['Xva'], D['yva'])[0]
    pts.append(dict(joint=joint, val=va, flip=sum(T_kl[l][ri[l], bi[l]] for l in range(L + 1)),
                    kl=sum(T_klpure[l][ri[l], bi[l]] for l in range(L + 1)), hess=sum(T_h[l][0, bi[l]] for l in range(L + 1))))
json.dump(dict(pts=pts, flip=[t.tolist() for t in T_kl], kl=[t.tolist() for t in T_klpure], R=R, B=BSET), open(f'{RES}/proxy_{ds}.json', 'w'))
from scipy.stats import spearmanr
for j in [False, True]:
    P = [p for p in pts if p['joint'] == j]
    print(ds, 'joint' if j else 'bits-only', {k: round(-spearmanr([p[k] for p in P], [p['val'] for p in P])[0], 3) for k in ['flip', 'kl', 'hess']})
