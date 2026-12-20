"""Damage tables, exact Pareto-frontier dynamic programming over dependency groups, and baseline allocators."""
import math, random
import numpy as np
import torch
import torch.nn.functional as F
from .net import QNet, mse_step, qrange, layer_cost, model_size_bits, group_keep

R_SET = [0.0, 0.25, 0.5, 0.75]
B_SET = [2, 3, 4, 5, 6, 8]


def keep_count(c, r): return max(1, int(round(c * (1 - r))))


def kl_div(p, q):
    lp, lq = F.log_softmax(p, 1), F.log_softmax(q, 1)
    return (lp.exp() * (lp - lq)).sum(1).mean().item()


def flip_metric(p, q, lam=0.05):
    return (p.argmax(1) != q.argmax(1)).float().mean().item() + lam * kl_div(p, q)


# ----------------------------------------------------------------------------- channel saliency
def reg_groups(A):
    m = {}
    for ins in A['prog']:
        if ins[0] == 'conv': m[ins[3]] = A['layers'][ins[1]]['gout']
        elif ins[0] == 'add': m[ins[3]] = m.get(ins[1])
    return m


def taylor_saliency(q: QNet, X, y, bs=256):
    A = q.A; rg = reg_groups(A); imp = {g: torch.zeros(A['gsize'][g], device=X.device) for g in A['groups']}
    q.capture = True
    for i in range(0, len(X), bs):
        q.zero_grad(); out = q(X[i:i + bs]); F.cross_entropy(out, y[i:i + bs], reduction='sum').backward()
        for r, a in q.acts.items():
            g = rg.get(r)
            if g in imp and a.grad is not None:
                red = tuple(range(2, a.dim())); imp[g] += (a * a.grad).sum(dim=red).abs().sum(0).detach()
    q.capture = False; q.zero_grad()
    return imp


def l1_saliency(q: QNet):
    A = q.A; imp = {g: torch.zeros(A['gsize'][g], device=q.W[0].device) for g in A['groups']}
    for lid, L in enumerate(A['layers']):
        if L['gout'] in imp: imp[L['gout']] += q.W[lid].detach().abs().reshape(L['cout'], -1).sum(1)
    return imp


def mask_from(imp, keep):
    m = torch.zeros_like(imp); m[torch.argsort(imp, descending=True)[:keep]] = 1; return m


# ----------------------------------------------------------------------------- configuration evaluator with caching
class Evaluator:
    """Applies (keeps per group, bits per layer) to a copy of the base QNet and measures output damage."""
    def __init__(self, base: QNet, imp, X, ref, metric=flip_metric, bs=512):
        self.A = base.A; self.q = base; self.imp = imp; self.X = X; self.ref = ref; self.metric = metric; self.bs = bs
        self.mcache = {}; self.scache = {}; self.n_eval = 0
        self.full = {g: self.A['gsize'][g] for g in self.A['groups']}

    def mask(self, g, k):
        key = (g, k)
        if key not in self.mcache: self.mcache[key] = mask_from(self.imp[g], k)
        return self.mcache[key]

    def apply(self, keeps, bits):
        q = self.q
        for g in self.A['groups']: q.masks[g] = self.mask(g, keeps.get(g, self.full[g]))
        q.bits = list(bits)
        with torch.no_grad():
            for lid, b in enumerate(bits):
                if b is None: continue
                L = self.A['layers'][lid]
                key = (lid, b, keeps.get(L['gout'], -1), keeps.get(L['gin'], -1))
                if key not in self.scache:
                    w = q.masked_w(lid)
                    if L['gin'] in q.masks and not (L['kind'] == 'conv' and L['groups'] > 1):
                        w = w * q.masks[L['gin']].view((1, -1) + (1,) * (w.dim() - 2))
                    self.scache[key] = mse_step(w, b)
                q.S[lid].data.copy_(self.scache[key])

    @torch.no_grad()
    def logits(self, keeps, bits, X=None):
        self.apply(keeps, bits); X = self.X if X is None else X
        return torch.cat([self.q(X[i:i + self.bs]) for i in range(0, len(X), self.bs)])

    def damage(self, keeps, bits, X=None, ref=None):
        self.n_eval += 1
        return self.metric(self.ref if ref is None else ref, self.logits(keeps, bits, X))


# ----------------------------------------------------------------------------- damage tables
def damage_tables(ev: Evaluator, R, ctx=None):
    """P[g][ri]: damage of keeping (1-R[ri]) of group g;  Q[lid][ri, bi]: extra damage of quantising layer lid at
    B_SET[bi] when its output group has ratio R[ri].  With ctx=(keeps, bits) the tables are measured around that
    configuration (context refinement); otherwise around the unquantised, unpruned network (A8 only)."""
    A = ev.A; nL = len(A['layers'])
    if ctx is None: keeps0, bits0 = {}, [None] * nL
    else: keeps0, bits0 = dict(ctx[0]), list(ctx[1])
    d0 = ev.damage(keeps0, bits0)
    P = {}; Q = {}; dg = {}
    for g in A['groups']:
        P[g] = np.zeros(len(R))
        for ri, r in enumerate(R):
            k = dict(keeps0); k[g] = keep_count(A['gsize'][g], r)
            dg[(g, ri)] = d0 if k.get(g) == keeps0.get(g, A['gsize'][g]) else ev.damage(k, bits0)
            P[g][ri] = dg[(g, ri)] - d0
    for lid, L in enumerate(A['layers']):
        g = L['gout']; Rl = R if g in A['gsize'] else [0.0]
        Q[lid] = np.zeros((len(R), len(B_SET)))
        for ri, r in enumerate(Rl):
            k = dict(keeps0)
            if g in A['gsize']: k[g] = keep_count(A['gsize'][g], r)
            base = dg[(g, ri)] if g in A['gsize'] else d0
            for bi, b in enumerate(B_SET):
                bb = list(bits0); bb[lid] = b
                Q[lid][ri, bi] = ev.damage(k, bb) - base
        if len(Rl) == 1: Q[lid][1:] = Q[lid][0]
    if ctx is None:                       # one-shot tables are clipped at zero (measurement noise)
        for g in P: P[g] = np.maximum(P[g], 0)
        for l in Q: Q[l] = np.maximum(Q[l], 0)
    return P, Q


def hessian_tables(q: QNet, X, y, n_v=32, keeps=None, imp=None):
    """HAWQ-V2/V3-style sensitivity: mean Hessian trace (Hutchinson) x squared quantisation perturbation."""
    A = q.A; q.aq = False; q.bits = [None] * len(A['layers'])
    if keeps is not None:
        for g in A['groups']: q.masks[g] = mask_from(imp[g], keeps[g])
    Q = {}; Ws = [q.W[l] for l in range(len(A['layers']))]; trs = np.zeros(len(Ws))
    for i in range(0, len(X), 128):       # all per-layer traces from shared Hessian-vector products (independent probes per layer)
        loss = F.cross_entropy(q(X[i:i + 128]), y[i:i + 128]) * min(128, len(X) - i) / len(X)
        grs = torch.autograd.grad(loss, Ws, create_graph=True)
        for _ in range(n_v):
            vs = [torch.randint_like(W, 2) * 2 - 1 for W in Ws]
            Hvs = torch.autograd.grad(grs, Ws, vs, retain_graph=True)
            trs += np.array([(Hv * v).sum().item() for Hv, v in zip(Hvs, vs)]) / n_v
    traces = trs.tolist()
    for lid, L in enumerate(A['layers']):
        tr = trs[lid]
        w = q.masked_w(lid).detach(); Qm = np.zeros((len(R_SET), len(B_SET)))
        n = max(1.0, float((w.abs().sum(dim=tuple(range(1, w.dim()))) > 0).sum().item()) * w[0].numel())
        for bi, b in enumerate(B_SET):
            s = mse_step(w, b); Qn, Qp = qrange(b); sh = (-1,) + (1,) * (w.dim() - 1)
            dq = torch.clamp(torch.round(w / s.view(sh)), -Qn, Qp) * s.view(sh) - w
            Qm[:, bi] = max(tr, 0) / n * (dq ** 2).sum().item()
        Q[lid] = Qm
    q.zero_grad()
    for g in A['groups']: q.masks[g] = torch.ones_like(q.masks[g])
    return {g: np.zeros(len(R_SET)) for g in A['groups']}, Q, traces


# ----------------------------------------------------------------------------- exact Pareto-frontier dynamic program
class Front:
    __slots__ = ('c', 'd', 'ref')
    def __init__(self, c, d, ref): self.c = np.asarray(c, np.float64); self.d = np.asarray(d, np.float64); self.ref = ref


def prune(c, d, ref, M, maxp, stats):
    idx = np.nonzero(c <= M)[0]
    if len(idx) == 0: return None
    c, d = c[idx], d[idx]
    o = np.lexsort((d, c)); c, d, idx = c[o], d[o], idx[o]
    prev = np.concatenate([[np.inf], np.minimum.accumulate(d)[:-1]])
    keep = np.nonzero(d < prev - 1e-12)[0]          # Pareto-optimal points (strictly better damage at higher cost)
    if len(keep) > maxp:                  # thinning: keep the best point per cost bin (approximation; counted)
        stats['thinned'] += 1
        bins = np.minimum((c[keep] / M * maxp).astype(int), maxp - 1)
        order = np.lexsort((d[keep], bins)); first = np.ones(len(order), bool); first[1:] = bins[order][1:] != bins[order][:-1]
        sel = set(keep[order[first]].tolist()); sel.add(int(keep[0]))   # always keep the minimum-cost point
        keep = np.array(sorted(sel))
    return Front(c[keep], d[keep], [ref[int(i)] for i in idx[keep]])


def combine(Fa, Fb, M, maxp, stats, tag=None):
    c = (Fa.c[:, None] + Fb.c[None, :]).ravel(); d = (Fa.d[:, None] + Fb.d[None, :]).ravel()
    nb = len(Fb.c)
    ref = _Lazy(Fa.ref, Fb.ref, nb, tag)
    return prune(c, d, ref, M, maxp, stats)


class _Lazy:
    def __init__(self, ra, rb, nb, tag): self.ra, self.rb, self.nb, self.tag = ra, rb, nb, tag
    def __getitem__(self, i): return (self.ra[i // self.nb], self.rb[i % self.nb], self.tag)
    def __len__(self): return len(self.ra) * self.nb


def union(fronts, M, maxp, stats):
    fronts = [f for f in fronts if f is not None]
    if not fronts: return None
    c = np.concatenate([f.c for f in fronts]); d = np.concatenate([f.d for f in fronts]); ref = sum([f.ref for f in fronts], [])
    return prune(c, d, ref, M, maxp, stats)


def flatten(ref, out):
    stack = [ref]
    while stack:
        x = stack.pop()
        if x is None or x == (): continue
        if isinstance(x, tuple) and len(x) == 3 and isinstance(x[0], str) and x[0] in ('b', 'r'):
            out.append(x); continue
        if isinstance(x, tuple):
            for y in x: stack.append(y)
    return out


def dp_allocate(A, P, Q, M, R=R_SET, Bset=B_SET, maxp=20000, fixed_keeps=None, lat=None, lam=0.0):
    """Minimise sum_g P_g(r_g) + sum_l Q_l(b_l | r_gout(l)) subject to exact deployed size <= M.
    The network is processed block by block; the state is the keep-ratio index of the current stream group,
    internal groups of a block are enumerated inside the block, and partial solutions are kept as Pareto
    frontiers of (size, damage).  Exact unless frontier thinning is triggered (reported in stats)."""
    dim = A['dim']; stats = dict(thinned=0)
    gs = A['gsize']
    def kp(g, ri):
        if g == 'in': return A['layers'][0]['cin']
        if g == 'out': return A['layers'][-1]['cout']
        if fixed_keeps is not None: return fixed_keeps[g]
        return keep_count(gs[g], R[ri])
    states = {('in', 0): Front([0.0], [0.0], [()])}
    cur = 'in'
    for bi_, B in enumerate(A['blocks']):
        gin, gout, internal = B['gin'], B['gout'], B['internal']
        new = {}
        rin_list = [k[1] for k in states]
        if gout == gin: rout_opts = None
        elif gout == 'out': rout_opts = [0]
        else: rout_opts = list(range(len(R))) if fixed_keeps is None else [0]
        int_opts = [0] if fixed_keeps is not None else list(range(len(R)))
        for rin in rin_list:
            Fs = states[(gin, rin)]
            for rout in ([rin] if rout_opts is None else rout_opts):
                blk = []
                for rint in (int_opts if internal else [0]):
                    rmap = {gin: rin, gout: rout}
                    for g in internal: rmap[g] = rint
                    fb = Front([0.0], [0.0], [()])
                    const = 0.0
                    for g in internal: const += P[g][rint] if fixed_keeps is None else 0.0
                    if gout not in ('out',) and gout != gin and fixed_keeps is None: const += P[gout][rout]
                    for lid in B['layers']:
                        L = A['layers'][lid]
                        kin, kout = kp(L['gin'], rmap.get(L['gin'], 0)), kp(L['gout'], rmap.get(L['gout'], 0))
                        rq = rmap.get(L['gout'], 0) if L['gout'] in gs else 0
                        cs = [layer_cost(L, kin, kout, b, dim) for b in Bset]
                        xl = lam * lat(lid, kin, kout) if lat is not None else 0.0   # Lagrangian latency term
                        ds = [Q[lid][rq, B_SET.index(b)] + xl for b in Bset]
                        fl = prune(np.array(cs, float), np.array(ds, float), [('b', lid, b) for b in Bset], M, maxp, stats)
                        fb = combine(fb, fl, M, maxp, stats) if fl is not None else None
                        if fb is None: break
                    if fb is None: continue
                    tags = tuple(('r', g, rint) for g in internal)
                    if gout != gin and gout != 'out': tags += (('r', gout, rout),)
                    fb = Front(fb.c, fb.d + const, [(r, tags) for r in fb.ref])
                    blk.append(fb)
                Fb = union(blk, M, maxp, stats)
                if Fb is None: continue
                Fn = combine(Fs, Fb, M, maxp, stats)
                if Fn is None: continue
                key = (gout, rout if gout != 'out' else 0)
                new[key] = union([new.get(key), Fn], M, maxp, stats) if key in new else Fn
        if not new: return None
        states = new
    F_end = list(states.values())[0]
    i = int(np.argmin(F_end.d))
    items = flatten(F_end.ref[i], [])
    ratios = {g: 0.0 for g in A['groups']}; bits = [None] * len(A['layers'])
    for it in items:
        if it[0] == 'b': bits[it[1]] = it[2]
        else: ratios[it[1]] = R[it[2]]
    keeps = fixed_keeps if fixed_keeps is not None else {g: keep_count(gs[g], ratios[g]) for g in A['groups']}
    assert all(b is not None for b in bits)
    size = model_size_bits(A, keeps, bits)
    assert size <= M + 1e-6, (size, M)
    return dict(keeps=keeps, bits=bits, pred=float(F_end.d[i]), size=size, thinned=stats['thinned'])


# ----------------------------------------------------------------------------- BEACON
def beacon(ev, A, M, R=R_SET, rounds=2, log=print):
    """One-shot table -> DP -> `rounds` context refinements; returns candidate list."""
    P, Q = damage_tables(ev, R)
    sol = dp_allocate(A, P, Q, M, R)
    if sol is None: return []
    cands = [sol]
    for t in range(rounds):
        P, Q = damage_tables(ev, R, ctx=(sol['keeps'], sol['bits']))
        nxt = dp_allocate(A, P, Q, M, R)
        if nxt is None or (nxt['keeps'] == sol['keeps'] and nxt['bits'] == sol['bits']): break
        sol = nxt; cands.append(sol)
    return cands


def select(ev_sel, cands):
    sc = [ev_sel.damage(c['keeps'], c['bits']) for c in cands]
    k = int(np.argmin(sc)); return cands[k], sc


def random_search(ev_sel, A, M, n, rng, R=R_SET):
    """Random feasible configurations (repaired to the budget), best by measured damage on the selection set."""
    best, bestd = None, np.inf; gs = A['gsize']; nL = len(A['layers'])
    for t in range(n):
        keeps = {g: keep_count(gs[g], R[rng.randrange(len(R))]) for g in A['groups']}
        bits = [B_SET[rng.randrange(len(B_SET))] for _ in range(nL)]
        it = 0
        while model_size_bits(A, keeps, bits) > M and it < 500:
            it += 1
            # lower the bit-width of the layer contributing most bits, else prune a random group further
            contrib = [(layer_cost(L, group_keep(A, keeps, L['gin']), group_keep(A, keeps, L['gout']), bits[l], A['dim']), l)
                       for l, L in enumerate(A['layers']) if bits[l] > B_SET[0]]
            if contrib and rng.random() < 0.8:
                l = max(contrib)[1]; bits[l] = B_SET[B_SET.index(bits[l]) - 1]
            else:
                g = A['groups'][rng.randrange(len(A['groups']))]
                keeps[g] = max(1, keep_count(gs[g], 0.75), int(keeps[g] * 0.75))
        if model_size_bits(A, keeps, bits) > M: continue
        d = ev_sel.damage(keeps, bits)
        if d < bestd: best, bestd = dict(keeps=keeps, bits=bits, size=model_size_bits(A, keeps, bits)), d
    return best, bestd


# ----------------------------------------------------------------------------- hardware-aware BEACON (latency target)
def dp_latency(A, P, Q, M, T, lm, R=R_SET, iters=24):
    """Lagrangian relaxation of the latency constraint: minimise damage + lam * predicted latency under the exact
    size budget M, with lam found by bisection as the smallest value whose solution meets the latency target T (us)."""
    lat = lambda lid, kin, kout: lm.cal['a'] * lm.layer_us(lid, kin, kout)
    def solve(lam):
        s = dp_allocate(A, P, Q, M, R, lat=lat, lam=lam)
        if s is None: return None, np.inf
        s['lat_pred'] = lm.predict(s['keeps']); s['lam'] = lam; return s, s['lat_pred']
    s0, l0 = solve(0.0)
    if s0 is not None and l0 <= T: return s0
    lo, hi = 0.0, 1e-6; sh, lh = solve(hi)
    while lh > T and hi < 1e3: hi *= 4; sh, lh = solve(hi)
    if lh > T: return None
    for _ in range(iters):
        mid = (lo + hi) / 2; sm, lmid = solve(mid)
        if lmid <= T: hi, sh = mid, sm
        else: lo = mid
    return sh


def beacon_hw(ev, A, M, T, lm, R=R_SET, rounds=2, tables=None):
    P, Q = tables if tables is not None else damage_tables(ev, R)      # one-shot tables can be shared across targets
    sol = dp_latency(A, P, Q, M, T, lm, R)
    if sol is None: return []
    cands = [sol]
    for t in range(rounds):
        P, Q = damage_tables(ev, R, ctx=(sol['keeps'], sol['bits']))
        nxt = dp_latency(A, P, Q, M, T, lm, R)
        if nxt is None or (nxt['keeps'] == sol['keeps'] and nxt['bits'] == sol['bits']): break
        sol = nxt; cands.append(sol)
    return cands


def random_search_hw(ev_sel, A, M, T, lm, n, rng, R=R_SET):
    """Random search under both constraints (size repaired as in random_search, latency repaired by extra pruning)."""
    best, bestd = None, np.inf; gs = A['gsize']; nL = len(A['layers'])
    for t in range(n):
        keeps = {g: keep_count(gs[g], R[rng.randrange(len(R))]) for g in A['groups']}
        bits = [B_SET[rng.randrange(len(B_SET))] for _ in range(nL)]
        it = 0
        while lm.predict(keeps) > T and it < 200:
            it += 1; g = A['groups'][rng.randrange(len(A['groups']))]
            keeps[g] = max(1, int(keeps[g] * 0.8))
        it = 0
        while model_size_bits(A, keeps, bits) > M and it < 500:
            it += 1
            contrib = [(layer_cost(L, group_keep(A, keeps, L['gin']), group_keep(A, keeps, L['gout']), bits[l], A['dim']), l)
                       for l, L in enumerate(A['layers']) if bits[l] > B_SET[0]]
            if contrib: l = max(contrib)[1]; bits[l] = B_SET[B_SET.index(bits[l]) - 1]
            else: break
        if model_size_bits(A, keeps, bits) > M or lm.predict(keeps) > T: continue
        d = ev_sel.damage(keeps, bits)
        if d < bestd: best, bestd = dict(keeps=keeps, bits=bits), d
    return best, bestd
