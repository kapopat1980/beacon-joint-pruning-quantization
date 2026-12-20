"""Experiment driver.   python -m beacon2.run --task cifar10 --seeds 0 1 2 [--quick] [--synthetic]
Results are written incrementally to OUT/results/<task>_s<seed>.json and completed runs are skipped on restart."""
import os, sys, json, time, math, copy, argparse, random
import numpy as np
import torch
import torch.nn.functional as F
from .net import arch, ProgNet, QNet, model_size_bits, model_macs
from .data import TASKS, Feeder, synthetic
from .alloc import (R_SET, B_SET, keep_count, flip_metric, kl_div, taylor_saliency, l1_saliency, mask_from, Evaluator,
                    damage_tables, hessian_tables, dp_allocate, beacon, select, random_search)

CFG = {   # pre-training and fine-tuning schedules (identical for every compression method of a task)
    'cifar10':   dict(pre_ep=160, pre_lr=0.1, pre_wd=5e-4, opt='sgd', bs=128, ft_ep=10, ft_lr=0.01),
    'cifar100':  dict(pre_ep=120, pre_lr=0.1, pre_wd=4e-5 * 10, opt='sgd', bs=128, ft_ep=10, ft_lr=0.01),
    'speechcmd': dict(pre_ep=30, pre_lr=0.05, pre_wd=5e-4, opt='sgd', bs=256, ft_ep=6, ft_lr=0.005),
    'har':       dict(pre_ep=60, pre_lr=2e-3, pre_wd=1e-4, opt='adamw', bs=128, ft_ep=20, ft_lr=0.005),
}
BUDGETS = [4, 3, 2, 1.5]
ABL_BUDGETS = [3, 2]


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


@torch.no_grad()
def evaluate(model, fd, split, bs=1000):
    model.eval(); preds, ys = [], []
    for x, y in fd.batches(split, bs): preds.append(model(x).argmax(1)); ys.append(y)
    p, y = torch.cat(preds), torch.cat(ys)
    acc = (p == y).float().mean().item()
    f1 = []
    for c in range(int(y.max().item()) + 1):
        tp = ((p == c) & (y == c)).sum().item(); fp = ((p == c) & (y != c)).sum().item(); fn = ((p != c) & (y == c)).sum().item()
        f1.append(0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return acc, float(np.mean(f1))


def pretrain(A, fd, cfg, seed, dev, log):
    set_seed(seed); m = ProgNet(A).to(dev)
    E = cfg['pre_ep']; n = len(fd.D['Xtr']); steps = E * math.ceil(n / cfg['bs'])
    if cfg['opt'] == 'sgd':
        opt = torch.optim.SGD(m.parameters(), lr=cfg['pre_lr'], momentum=0.9, nesterov=True, weight_decay=cfg['pre_wd'])
    else:
        opt = torch.optim.AdamW(m.parameters(), lr=cfg['pre_lr'], weight_decay=cfg['pre_wd'])
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, cfg['pre_lr'], total_steps=max(steps, 50), pct_start=0.1)
    use_amp = dev.type == 'cuda'; scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    best, best_sd = -1, None
    for ep in range(E):
        m.train()
        for x, y in fd.batches('tr', cfg['bs'], train=True):
            with torch.autocast('cuda', dtype=torch.float16, enabled=use_amp):
                loss = F.cross_entropy(m(x), y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
        if ep >= E - 10 or ep % 10 == 0:
            va = evaluate(m, fd, 'va')[0]
            if va >= best: best, best_sd = va, {k: v.detach().clone() for k, v in m.state_dict().items()}
            log(f'  pretrain ep{ep} val={va:.4f}')
    m.load_state_dict(best_sd); m.eval(); return m


def finetune(q, teacher, fd, cfg, seed, kd=True):
    set_seed(seed + 7); q.aq = True; q.train()
    params_w = list(q.W) + list(q.B)
    opt = torch.optim.SGD([{'params': params_w, 'weight_decay': 5e-5}, {'params': list(q.S), 'weight_decay': 0}],
                          lr=cfg['ft_lr'], momentum=0.9, nesterov=True)
    E = cfg['ft_ep']; n = len(fd.D['Xtr']); steps = E * math.ceil(n / cfg['bs'])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps); T = 4.0
    for ep in range(E):
        for x, y in fd.batches('tr', cfg['bs'], train=True):
            out = q(x); loss = F.cross_entropy(out, y)
            if kd:
                with torch.no_grad(): t = teacher(x)
                loss = 0.5 * loss + 0.5 * T * T * F.kl_div(F.log_softmax(out / T, 1), F.log_softmax(t / T, 1), log_target=True, reduction='batchmean')
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(q.parameters(), 5.0); opt.step(); sch.step()
    q.eval(); return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', required=True); ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--out', default=os.environ.get('BEACON_OUT', './out')); ap.add_argument('--quick', action='store_true')
    ap.add_argument('--synthetic', action='store_true'); ap.add_argument('--hours', type=float, default=11.4)
    ap.add_argument('--budgets', type=float, nargs='+', default=None)
    ap.add_argument('--pre_ep', type=int, default=None); ap.add_argument('--ft_ep', type=int, default=None)
    ap.add_argument('--skip', nargs='*', default=[])
    a = ap.parse_args()
    T0 = time.time(); deadline = T0 + a.hours * 3600
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(f'{a.out}/results', exist_ok=True); os.makedirs(f'{a.out}/ckpt', exist_ok=True)
    arch_name, loader = TASKS[a.task]
    D = synthetic(a.task) if a.synthetic else loader()
    fd = Feeder(D, dev); A = arch(arch_name, D['ncls'])
    cfg = dict(CFG[a.task]); budgets = [int(b) if float(b).is_integer() else b for b in (a.budgets or BUDGETS)]
    if a.quick: cfg.update(pre_ep=2, ft_ep=1)
    if a.pre_ep: cfg['pre_ep'] = a.pre_ep
    if a.ft_ep: cfg['ft_ep'] = a.ft_ep
    NC, NT, NS = (512, 1024, 1024) if not a.quick else (64, 96, 96)
    nL = len(A['layers'])

    for seed in a.seeds:
        OUT = f'{a.out}/results/{a.task}_s{seed}.json'
        logf = open(f'{a.out}/results/{a.task}_s{seed}.log', 'a')
        def log(*x):
            s = ' '.join(str(v) for v in x); print(s, flush=True); logf.write(s + '\n'); logf.flush()
        R = json.load(open(OUT)) if os.path.exists(OUT) else dict(task=a.task, arch=arch_name, seed=seed, runs=[], alloc={})
        done = {(r['method'], r['budget']) for r in R['runs']}
        save = lambda: json.dump(R, open(OUT, 'w'))
        ck = f'{a.out}/ckpt/{a.task}_s{seed}.pt'
        if os.path.exists(ck):
            fp = ProgNet(A).to(dev); fp.load_state_dict(torch.load(ck, map_location=dev)); fp.eval()
        else:
            t = time.time(); fp = pretrain(A, fd, cfg, seed, dev, log); torch.save(fp.state_dict(), ck)
            R['pretrain_sec'] = time.time() - t
        for p in fp.parameters(): p.requires_grad_(False)
        R['fp32_acc'], R['fp32_f1'] = evaluate(fp, fd, 'te')
        full = {g: A['gsize'][g] for g in A['groups']}
        R['n_weights'] = int(sum(L['cout'] * (1 if (L['kind'] == 'conv' and L['groups'] > 1) else L['cin']) * (L['k'] ** A['dim'] if L['kind'] == 'conv' else 1) for L in A['layers']))
        R['fp32_bits'] = model_size_bits(A, full, [None] * nL); R['fp32_macs'] = model_macs(A, full)
        log(f'== {a.task} seed {seed}: FP32 test acc {R["fp32_acc"]:.4f}')
        # disjoint subsets of the training split: calibration / damage tables / selection
        set_seed(seed + 100); perm = torch.randperm(len(D['Xtr']), device=dev)
        Xc, yc = fd.take('tr', perm[:NC]); Xt, _ = fd.take('tr', perm[NC:NC + NT]); Xs, _ = fd.take('tr', perm[NC + NT:NC + NT + NS])
        with torch.no_grad(): ref_t, ref_s = fp(Xt), fp(Xs)
        base = QNet(fp).to(dev); base.eval(); base.calibrate(Xc)
        q = copy.deepcopy(base); q.aq = True
        R['a8_acc'] = evaluate(q, fd, 'te')[0]; save()
        tay = taylor_saliency(copy.deepcopy(base), Xc, yc); l1 = l1_saliency(base)
        qa = copy.deepcopy(base); qa.aq = True
        ev_t = Evaluator(qa, tay, Xt, ref_t); ev_s = Evaluator(qa, tay, Xs, ref_s)
        ev_kl = Evaluator(qa, tay, Xt, ref_t, metric=kl_div)
        ev_s_l1 = Evaluator(qa, l1, Xs, ref_s)
        hcache = {}

        def hess(keeps=None, imp=None, tag='dense'):
            if tag not in hcache:
                t = time.time(); hq = copy.deepcopy(base); hcache[tag] = hessian_tables(hq, Xc, yc, keeps=keeps, imp=imp)
                R.setdefault('hess_sec', {})[tag] = time.time() - t
            return hcache[tag]

        def run(name, B, cfgc, imp, kd=True, ft=True, extra=None):
            if (name, B) in done or name in a.skip: return
            if time.time() > deadline: log('time limit reached, skipping', name, B); return
            if cfgc is None: log('no feasible configuration for', name, B); return
            t = time.time(); qq = copy.deepcopy(base)
            for g in A['groups']: qq.set_mask(g, mask_from(imp[g], cfgc['keeps'][g]))
            qq.configure(cfgc['bits']); qq.aq = True
            pre = evaluate(qq, fd, 'te')[0]
            if ft: finetune(qq, fp, fd, cfg, seed, kd=kd)
            acc, f1 = evaluate(qq, fd, 'te'); va = evaluate(qq, fd, 'va')[0]
            size = model_size_bits(A, cfgc['keeps'], cfgc['bits'])
            rec = dict(method=name, budget=B, acc=acc, f1=f1, val=va, pre_ft_acc=pre, bits=cfgc['bits'], keeps=cfgc['keeps'],
                       size_bits=size, budget_bits=budget_of(B), within=bool(size <= budget_of(B)), avg_bits=size / R['n_weights'],
                       cr=R['fp32_bits'] / size, macs=model_macs(A, cfgc['keeps']), secs=time.time() - t)
            if extra: rec.update(extra)
            R['runs'].append(rec); done.add((name, B)); save()
            log(f'B={B} {name:18s} acc={acc:.4f} pre={pre:.4f} size={size/8192:.1f}KB macs={rec["macs"]/1e6:.2f}M ({rec["secs"]:.0f}s)')

        def budget_of(B): return model_size_bits(A, full, [B] * nL)

        for B in budgets:
            M = budget_of(B); al = R['alloc'].setdefault(str(B), {})
            ub = [8] + [int(B)] * (nL - 2) + [8] if B >= 2 else None
            if ub:
                run('PTQ-Uniform', B, dict(keeps=full, bits=ub), tay, ft=False)
                run('QAT-Uniform', B, dict(keeps=full, bits=ub), tay)
                P, Q, _ = hess()
                hs = dp_allocate(A, P, Q, M, R=[0.0])
                run('HAWQ-MP', B, hs, tay)
            # uniform group pruning (L1 group norm, DepGraph-style) + uniform b-bit QAT
            for pb in ([4] if B >= 2 else [4, 2]):
                bb = [8] + [pb] * (nL - 2) + [8]; kb = None
                for k in np.arange(1.0, 0.05, -0.01):
                    ks = {g: max(1, int(round(A['gsize'][g] * k))) for g in A['groups']}
                    if model_size_bits(A, ks, bb) <= M: kb = ks; break
                if kb: run(f'GroupPrune+QAT{pb}', B, dict(keeps=kb, bits=bb), l1)
            # two-stage (conventional recipe): uniform group pruning just enough to fit the budget at >=2 bits
            # (smallest feasible ratio), then Hessian mixed precision on the pruned network
            if ('TwoStage', B) not in done and 'TwoStage' not in a.skip and time.time() < deadline:
                t = time.time(); best = None; rr = None
                for r in R_SET:
                    ks = {g: keep_count(A['gsize'][g], r) for g in A['groups']}
                    if model_size_bits(A, ks, [2] * nL) > M: continue
                    P, Q, _ = hess(ks, l1, tag=f'r{r}')
                    best = dp_allocate(A, P, Q, M, R=[0.0], fixed_keeps=ks); rr = r
                    if best: break
                al['TwoStage'] = dict(ratio=rr, secs=time.time() - t)
                run('TwoStage', B, best, l1)
            # BEACON: joint path and bits-only path, each one-shot + 2 context refinements, measured selection
            if any((m, B) not in done for m in ['BEACON', 'BEACON-oneshot', 'BEACON-bitsOnly', 'BEACON-noKD']) and time.time() < deadline:
                t = time.time(); ev_t.n_eval = 0; ev_s.n_eval = 0
                cj = beacon(ev_t, A, M, R_SET)
                try: cb = beacon(ev_t, A, M, [0.0])
                except Exception: cb = []
                bj, sj = select(ev_s, cj); bb_, sb = select(ev_s, cb) if cb else (None, [])
                best = bj if (not cb or min(sj) <= min(sb)) else bb_
                n_eval = ev_t.n_eval + ev_s.n_eval
                al['BEACON'] = dict(secs=time.time() - t, n_eval=n_eval, joint_scores=sj, bits_scores=sb,
                                    picked='joint' if best is bj else 'bits', thinned=sum(c['thinned'] for c in cj + cb))
                save()
                run('BEACON', B, best, tay, extra=dict(alloc_secs=al['BEACON']['secs'], n_eval=n_eval))
                if B in ABL_BUDGETS:
                    run('BEACON-oneshot', B, cj[0], tay)
                    if cb: run('BEACON-bitsOnly', B, bb_, tay)
                    run('BEACON-noKD', B, best, tay, kd=False)
            if B in ABL_BUDGETS and ('BEACON-KLdamage', B) not in done and time.time() < deadline:
                ck_ = beacon(ev_kl, A, M, R_SET); ev_s_kl = Evaluator(qa, tay, Xs, ref_s, metric=kl_div)
                bk, _ = select(ev_s_kl, ck_); run('BEACON-KLdamage', B, bk, tay)
            # random search with the same number of measured evaluations as BEACON used
            if ('RandomSearch', B) not in done and 'RandomSearch' not in a.skip and time.time() < deadline:
                n = al.get('BEACON', {}).get('n_eval', 500); t = time.time(); ev_s.n_eval = 0
                rb, rd = random_search(ev_s, A, M, n, random.Random(seed * 100 + int(B * 10)))
                al['RandomSearch'] = dict(n=n, secs=time.time() - t, best=rd)
                if rb: run('RandomSearch', B, rb, tay)
        R['total_sec'] = R.get('total_sec', 0) + (time.time() - T0); save()
        log(f'SEED {seed} DONE')
    print('ALL DONE')


if __name__ == '__main__':
    main()
