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
OUT = f'{RES}/{ds}_s{seed}_v2.json'
os.makedirs(os.path.dirname(OUT), exist_ok=True)
logf = open(f'{RES}/{ds}_s{seed}_v2.log', 'a')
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
_old = json.load(open(OUT))['runs'] if os.path.exists(OUT) else []
results = dict(dataset=ds, seed=seed, fp32_acc=fp_acc, fp32_f1=macro_f1(fp_pred, D['yte'], D['ncls']),
               n_weights=N_W, fp32_bits=FP_BITS, fp32_macs=macs_cfg(spec, full_keeps, in_shape), runs=[])
results['runs'] = [r for r in _old if r['budget'] not in BUDGETS]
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
set_seed(seed + 200)
sel_idx = torch.randperm(len(D['Xtr']))[:1024]
Xs = D['Xtr'][sel_idx]
with torch.no_grad(): ref_s = fp(Xs)


def build(rs, bs, imp):
    q = copy.deepcopy(base); q.aq = True
    for l in range(L):
        if rs[l] > 0: q.set_mask(l, mask_from_importance(imp[l], keep_count(q.cout[l], rs[l])))
    q.configure(bs)
    return q


def measured_kl(rs, bs, imp, X=None, ref=None):
    X = Xs if X is None else X; ref = ref_s if ref is None else ref
    q = build(rs, bs, imp)
    with torch.no_grad(): return dmetric(ref, q(X))


def ctx_tables(rs, bs, imp, Rset):
    """Context-conditioned sensitivities: change one layer at a time around the current configuration."""
    q = build(rs, bs, imp)
    with torch.no_grad(): k0 = dmetric(ref_t, q(Xt))
    tabs = []
    for l in range(L + 1):
        Rl = Rset if l < L else [0.0]
        T = np.zeros((len(Rl), len(BSET)))
        m_old = q.mask(l).clone() if l < L else None; b_old = q.bits[l]
        S_old = [q.S[j].data.clone() for j in range(L + 1)]
        for ri, r in enumerate(Rl):
            if l < L:
                q.set_mask(l, mask_from_importance(imp[l], keep_count(q.cout[l], r)) if r > 0 else torch.ones(q.cout[l]))
            for bi, b in enumerate(BSET):
                q.bits[l] = b
                with torch.no_grad():
                    q.S[l].data.copy_(mse_step_init(q._masked_w(l), b))
                    if l + 1 <= L and q.bits[l + 1] is not None: q.S[l + 1].data.copy_(mse_step_init(q._masked_w(l + 1), q.bits[l + 1]))
                    T[ri, bi] = dmetric(ref_t, q(Xt)) - k0
        if l < L: q.set_mask(l, m_old)
        q.bits[l] = b_old
        for j in range(L + 1): q.S[j].data.copy_(S_old[j])
        tabs.append(T)
    return tabs


def beacon(budget, imp, T0, Rset, iters=2):
    """One-shot DP, then context-refined DP iterations; pick the candidate with the lowest
    measured output KL on an independent 512-sample selection set drawn from the training data."""
    rs, bs, _ = dp_allocate(base.cin, base.cout, base.ksz, Rset, BSET, T0, budget)
    cands = [(rs, bs)]
    for it in range(iters):
        Tc = ctx_tables(rs, bs, imp, Rset)
        rs, bs, _ = dp_allocate(base.cin, base.cout, base.ksz, Rset, BSET, Tc, budget)
        if any(c[0] == rs and c[1] == bs for c in cands): break
        cands.append((rs, bs))
    scores = [measured_kl(r_, b_, imp) for r_, b_ in cands]
    k = int(np.argmin(scores))
    return cands[k][0], cands[k][1], dict(cands=[[list(c[0]), list(c[1])] for c in cands], sel_kl=scores, chosen=k)


def beacon_joint(budget, imp, T0):
    """Joint search space contains the bits-only space: run both refinement paths and keep the
    configuration with the lowest measured selection-set KL."""
    a = beacon(budget, imp, T0, R)
    try:
        b = beacon(budget, imp, [t[:1] for t in T0], [0.0])
    except RuntimeError:          # bits-only space infeasible (budget below 2 bits/weight)
        return a[0], a[1], dict(joint=a[2], bitsonly=dict(sel_kl=[]), picked='joint')
    sa, sb = min(a[2]['sel_kl']), min(b[2]['sel_kl'])
    info = dict(joint=a[2], bitsonly=b[2], picked='joint' if sa <= sb else 'bitsonly')
    return (a[0], a[1], info) if sa <= sb else (b[0], b[1], info)


ABL = ABL_ALL and not os.environ.get('NOABL')
for B in BUDGETS:
    budget = budget_of(B)
    t1 = time.time()
    pr, pb, info = beacon_joint(budget, taylor, T_kl)
    log(f'B={B} beacon allocation {time.time()-t1:.0f}s picked={info["picked"]} joint={["%.4f" % s for s in info["joint"]["sel_kl"]]} bits={["%.4f" % s for s in info["bitsonly"]["sel_kl"]]}')
    pm = [mask_from_importance(taylor[l], keep_count(base.cout[l], pr[l])) for l in range(L)]
    run('Proposed', B, pb, pm, ft=not os.environ.get('NOFT'), kd=True, extra=dict(ratios=pr, alloc=info))
    if not os.environ.get('NOABL') and (B == 3 or (ABL and B == 2)):
        run('Prop-noKD', B, pb, pm, ft=True, kd=False)
        if info['picked'] == 'bitsonly':
            bb = pb
        else:
            br, bb, _ = beacon(budget, taylor, [t[:1] for t in T_kl], [0.0])
        run('Prop-bitsOnly', B, bb, [None] * L, ft=True, kd=True)
    if not os.environ.get('NOABL') and B == 3:
        lr_, lb, _ = beacon_joint(budget, l1imp, T_kl_l1)
        run('Prop-L1rank', B, lb, [mask_from_importance(l1imp[l], keep_count(base.cout[l], lr_[l])) for l in range(L)], ft=True, kd=True)
log(f'ALL DONE {time.time()-t0:.0f}s')
