"""Hardware-aware experiment: compressed models that must satisfy BOTH an exact size budget and a phone-latency target.
Latency is predicted with the per-layer table measured on the phone (latmodel.json, see latency.py).
python -m beacon2.run_hw --task cifar100 --seeds 0 1 2 --latmodel latmodel.json --out ./out
Reuses the pre-trained checkpoints of the main experiment (OUT/ckpt/<task>_s<seed>.pt)."""
import os, json, time, copy, argparse, random
import numpy as np
import torch
from .net import arch, ProgNet, QNet, model_size_bits, model_macs
from .data import TASKS, Feeder
from .alloc import (R_SET, B_SET, keep_count, taylor_saliency, l1_saliency, mask_from, Evaluator, hessian_tables, damage_tables,
                    dp_allocate, select, beacon_hw, random_search_hw)
from .latency import LatencyModel
from .run import CFG, set_seed, evaluate, finetune

BUDGETS = [3, 2]; TARGETS = [0.75, 0.6]           # latency target = fraction of the uncompressed INT8 model's latency


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', default='cifar100'); ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--out', default='./out'); ap.add_argument('--latmodel', required=True)
    ap.add_argument('--hours', type=float, default=11.3); ap.add_argument('--quick', action='store_true')
    a = ap.parse_args(); T0 = time.time(); deadline = T0 + a.hours * 3600
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    arch_name, loader = TASKS[a.task]; D = loader(); fd = Feeder(D, dev); A = arch(arch_name, D['ncls'])
    lm = LatencyModel(a.latmodel, a.task); cfg = dict(CFG[a.task])
    if a.quick: cfg.update(ft_ep=1)
    NC, NT, NS = (512, 1024, 1024) if not a.quick else (64, 96, 96); nL = len(A['layers'])
    full = {g: A['gsize'][g] for g in A['groups']}; dense_us = lm.predict(full)
    for seed in a.seeds:
        OUT = f'{a.out}/results/{a.task}_hw_s{seed}.json'
        logf = open(f'{a.out}/results/{a.task}_hw_s{seed}.log', 'a')
        def log(*x):
            s = ' '.join(str(v) for v in x); print(s, flush=True); logf.write(s + '\n'); logf.flush()
        R = json.load(open(OUT)) if os.path.exists(OUT) else dict(task=a.task, seed=seed, runs=[], alloc={}, dense_us=dense_us)
        done = {(r['method'], r['budget']) for r in R['runs']}; save = lambda: json.dump(R, open(OUT, 'w'))
        ck = f'{a.out}/ckpt/{a.task}_s{seed}.pt'
        if not os.path.exists(ck): log('missing checkpoint', ck, '- attach the main experiment output'); continue
        fp = ProgNet(A).to(dev); fp.load_state_dict(torch.load(ck, map_location=dev)); fp.eval()
        for p in fp.parameters(): p.requires_grad_(False)
        set_seed(seed + 100); perm = torch.randperm(len(D['Xtr']), device=dev)       # identical subsets to run.py
        Xc, yc = fd.take('tr', perm[:NC]); Xt, _ = fd.take('tr', perm[NC:NC + NT]); Xs, _ = fd.take('tr', perm[NC + NT:NC + NT + NS])
        with torch.no_grad(): ref_t, ref_s = fp(Xt), fp(Xs)
        base = QNet(fp).to(dev); base.eval(); base.calibrate(Xc)
        tay = taylor_saliency(copy.deepcopy(base), Xc, yc); l1 = l1_saliency(base)
        qa = copy.deepcopy(base); qa.aq = True
        ev_t = Evaluator(qa, tay, Xt, ref_t); ev_s = Evaluator(qa, tay, Xs, ref_s)
        log(f'== {a.task} seed {seed}: dense INT8 predicted latency {dense_us:.0f} us')
        cache = {}
        def oneshot():
            if 'P0' not in cache:
                t = time.time(); ev_t.n_eval = 0; cache['P0'] = damage_tables(ev_t, R_SET)
                cache['n0'] = ev_t.n_eval; R['oneshot_sec'] = time.time() - t
            return cache['P0']

        def run(name, key, cfgc, imp, extra=None):
            if (name, key) in done: return
            if time.time() > deadline: log('time limit reached, skipping', name, key); return
            if cfgc is None: log('no feasible configuration for', name, key); return
            t = time.time(); qq = copy.deepcopy(base)
            for g in A['groups']: qq.set_mask(g, mask_from(imp[g], cfgc['keeps'][g]))
            qq.configure(cfgc['bits']); qq.aq = True
            pre = evaluate(qq, fd, 'te')[0]; finetune(qq, fp, fd, cfg, seed, kd=True)
            acc, f1 = evaluate(qq, fd, 'te')
            size = model_size_bits(A, cfgc['keeps'], cfgc['bits'])
            rec = dict(method=name, budget=key, acc=acc, f1=f1, pre_ft_acc=pre, bits=cfgc['bits'], keeps=cfgc['keeps'],
                       size_bits=size, lat_pred=lm.predict(cfgc['keeps']), macs=model_macs(A, cfgc['keeps']), secs=time.time() - t)
            if extra: rec.update(extra)
            R['runs'].append(rec); done.add((name, key)); save()
            log(f'{key:8s} {name:16s} acc={acc:.4f} pre={pre:.4f} size={size/8192:.1f}KB lat={rec["lat_pred"]:.0f}us ({rec["secs"]:.0f}s)')

        for B in BUDGETS:
            M = model_size_bits(A, full, [B] * nL)
            for tf in TARGETS:
                T = tf * dense_us; key = f'{B}T{tf}'; al = R['alloc'].setdefault(key, {})
                # BEACON-HW
                if ('BEACON-HW', key) not in done and time.time() < deadline:
                    tabs = oneshot(); t = time.time(); ev_t.n_eval = 0; ev_s.n_eval = 0
                    cands = beacon_hw(ev_t, A, M, T, lm, tables=tabs)
                    best, sc = select(ev_s, cands) if cands else (None, [])
                    n_eval = ev_t.n_eval + ev_s.n_eval + cache['n0']      # one-shot table evaluations counted in full
                    al['BEACON-HW'] = dict(secs=time.time() - t + R['oneshot_sec'], n_eval=n_eval, scores=sc, lam=best['lam'] if best else None); save()
                    run('BEACON-HW', key, best, tay, extra=dict(n_eval=n_eval))
                # uniform group pruning to meet the latency target, then (a) uniform bits, (b) Hessian mixed precision
                kb = None
                for k in np.arange(1.0, 0.04, -0.01):
                    ks = {g: max(1, int(round(A['gsize'][g] * k))) for g in A['groups']}
                    if lm.predict(ks) <= T: kb = ks; break
                if kb is not None:
                    ub = None
                    for b in sorted(B_SET, reverse=True):
                        bb = [8] + [b] * (nL - 2) + [8]
                        if model_size_bits(A, kb, bb) <= M: ub = dict(keeps=kb, bits=bb); break
                    run('GroupPrune-HW', key, ub, l1)
                    if ('TwoStage-HW', key) not in done and time.time() < deadline:
                        if ('h', tf) not in cache: cache[('h', tf)] = hessian_tables(copy.deepcopy(base), Xc, yc, keeps=kb, imp=l1)
                        P, Q, _ = cache[('h', tf)]
                        run('TwoStage-HW', key, dp_allocate(A, P, Q, M, R=[0.0], fixed_keeps=kb), l1)
                # random search under both constraints with BEACON-HW's evaluation count
                if ('RandomSearch-HW', key) not in done and time.time() < deadline:
                    n = al.get('BEACON-HW', {}).get('n_eval', 500); ev_s.n_eval = 0
                    rb, rd = random_search_hw(ev_s, A, M, T, lm, n, random.Random(seed * 1000 + int(B * 10) + int(tf * 100)))
                    al['RandomSearch-HW'] = dict(n=n, best=rd); run('RandomSearch-HW', key, rb, tay)
        log(f'SEED {seed} DONE')
    print('ALL DONE')


if __name__ == '__main__':
    main()
