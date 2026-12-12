"""Aggregate results JSONs into tables (CSV/JSON) and paper figures (PNG, 300 dpi)."""
import json, glob, os, numpy as np
from collections import defaultdict
from scipy import stats
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
R = RES; F = os.path.join(ROOT, 'figures'); os.makedirs(F, exist_ok=True)
DS = ['audio', 'image', 'sensor']
DSN = dict(audio='Audio (FSDD keyword digits)', image='Image (Fashion-MNIST)', sensor='Inertial sensor (UCI-HAR)')
MAIN = ['PTQ-Uniform', 'QAT-Uniform', 'L1Prune+QAT4', 'L1Prune+QAT2', 'HAWQ-MP', 'Proposed']
LBL = {'Proposed': 'BEACON (proposed)', 'PTQ-Uniform': 'PTQ-Uniform', 'QAT-Uniform': 'QAT-Uniform (LSQ)',
       'L1Prune+QAT4': 'L1-Prune + QAT-4b', 'L1Prune+QAT2': 'L1-Prune + QAT-2b', 'HAWQ-MP': 'HAWQ-MP (Hessian)'}
COL = {'Proposed': '#257de0', 'PTQ-Uniform': '#8a8a8a', 'QAT-Uniform': '#f47230', 'L1Prune+QAT4': '#00b894',
       'L1Prune+QAT2': '#008a17', 'HAWQ-MP': '#6a4ce2'}
MK = {'Proposed': 'o', 'PTQ-Uniform': 'x', 'QAT-Uniform': 's', 'L1Prune+QAT4': '^', 'L1Prune+QAT2': 'v', 'HAWQ-MP': 'D'}
LS = {'Proposed': '-', 'PTQ-Uniform': ':', 'QAT-Uniform': '--', 'L1Prune+QAT4': '-.', 'L1Prune+QAT2': '-.', 'HAWQ-MP': '--'}
plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6})

runs = defaultdict(list); meta = defaultdict(list); add = {}; tables = {}
for ds in DS:
    for f in sorted(glob.glob(f'{R}/{ds}_s?.json')):
        J = json.load(open(f))
        f2 = f.replace('.json', '_v2.json')
        if not os.path.exists(f2): continue
        J2 = json.load(open(f2))
        if not any(r['method'] == 'Proposed' and r['budget'] == 1.5 for r in J2['runs']): continue  # incomplete
        if not any(r['method'] == 'Proposed' and r['budget'] == 1.5 for r in J['runs']): continue
        meta[ds].append(J)
        for r in J['runs']:
            m = r['method']
            if m in ('Prop-noKD', 'Prop-bitsOnly', 'Prop-L1rank'): continue      # ablations of the superseded one-shot KL variant
            if m == 'Proposed': m = 'BEACON-KL'
            r = dict(r, method=m); runs[(ds, r['budget'], m)].append(r)
        for r in J2['runs']:
            runs[(ds, r['budget'], r['method'])].append(r)

agg = {}
for (ds, B, m), rs in runs.items():
    a = np.array([r['acc'] for r in rs]) * 100
    agg[(ds, B, m)] = dict(n=len(rs), acc=a.mean(), sd=a.std(ddof=1) if len(a) > 1 else 0.0,
                          pre=np.mean([r['pre_ft_acc'] for r in rs]) * 100, f1=np.mean([r['f1'] for r in rs]) * 100,
                          kb=np.mean([r['size_kb'] for r in rs]), cr=np.mean([r['cr'] for r in rs]),
                          avgb=np.mean([r['avg_bits'] for r in rs]), macs=np.mean([r['macs'] for r in rs]) / 1e6,
                          within=all(r['within_budget'] for r in rs), bits=rs[0]['bits'], keeps=rs[0]['keeps'],
                          accs=list(a))
summary = dict(fp32={ds: dict(acc=np.mean([J['fp32_acc'] for J in meta[ds]]) * 100, sd=np.std([J['fp32_acc'] * 100 for J in meta[ds]], ddof=1),
                              f1=np.mean([J['fp32_f1'] for J in meta[ds]]) * 100,
                              kb=meta[ds][0]['fp32_bits'] / 8 / 1024, macs=meta[ds][0]['fp32_macs'] / 1e6,
                              nw=meta[ds][0]['n_weights'], seeds=len(meta[ds]),
                              a8=np.mean([J['a8_acc'] for J in meta[ds]]) * 100) for ds in DS if meta[ds]},
               agg={f'{k[0]}|{k[1]}|{k[2]}': v for k, v in agg.items()})

# ---------------- statistics: paired (dataset, budget, seed) proposed vs each baseline
st = {}
for base in ['PTQ-Uniform', 'QAT-Uniform', 'L1Prune+QAT4', 'L1Prune+QAT2', 'HAWQ-MP', 'HAWQ-MP+KD', 'BEACON-KL', 'Prop-noKD', 'Prop-bitsOnly', 'Prop-L1rank']:
    d = []
    for ds in DS:
        for B in [4, 3, 2, 1.5]:
            P = {r['seed'] if 'seed' in r else i: r for i, r in enumerate(runs.get((ds, B, 'Proposed'), []))}
            pa = [r['acc'] for r in runs.get((ds, B, 'Proposed'), [])]
            ba = [r['acc'] for r in runs.get((ds, B, base), [])]
            if len(pa) == len(ba) and pa: d += [100 * (x - y) for x, y in zip(pa, ba)]
    if len(d) >= 5:
        w = stats.wilcoxon(d, zero_method='zsplit') if any(abs(x) > 0 for x in d) else None
        st[base] = dict(n=len(d), mean=float(np.mean(d)), wins=int(sum(x > 1e-9 for x in d)), ties=int(sum(abs(x) <= 1e-9 for x in d)),
                        losses=int(sum(x < -1e-9 for x in d)), p=float(w.pvalue) if w else 1.0)
summary['stats'] = st

# proxy correlations (seed-0 models): -spearman(predicted damage, validation accuracy)
ad = {}
for ds in DS:
    fp_ = f'{R}/proxy_{ds}.json'
    if not os.path.exists(fp_): continue
    PJ = json.load(open(fp_)); add[ds] = PJ['pts']; tables[ds] = PJ
    ad[ds] = {}
    for j in [False, True]:
        P = [p for p in PJ['pts'] if p['joint'] == j]
        ad[ds]['joint' if j else 'bits'] = {k: float(-stats.spearmanr([p[k] for p in P], [p['val'] for p in P])[0]) for k in ['flip', 'kl', 'hess']}
summary['proxy'] = ad
json.dump(summary, open(f'{R}/summary.json', 'w'), indent=1, default=float)

# ---------------- Fig 2: accuracy vs budget
fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.0))
for ax, ds in zip(axs, DS):
    if ds not in summary['fp32']: continue
    for m in MAIN:
        xs, ys, es = [], [], []
        for B in [1.5, 2, 3, 4]:
            if (ds, B, m) in agg:
                xs.append(agg[(ds, B, m)]['avgb']); ys.append(agg[(ds, B, m)]['acc']); es.append(agg[(ds, B, m)]['sd'])
        if xs:
            ax.errorbar(xs, ys, yerr=es, color=COL[m], marker=MK[m], ms=5, lw=1.6, ls=LS[m], capsize=2, label=LBL[m])
    fp = summary['fp32'][ds]['acc']; ax.axhline(fp, color='#191919', lw=0.8, ls=(0, (1, 2)))
    ax.text(ax.get_xlim()[0] if False else 1.45, fp + 0.15, 'FP32', fontsize=7, color='#666666')
    ax.set_title(DSN[ds], fontsize=8.5); ax.set_xlabel('Average bits per original weight')
    lo = min(agg[(ds, B, m)]['acc'] for B in [1.5, 2, 3, 4] for m in ['Proposed', 'QAT-Uniform', 'HAWQ-MP', 'L1Prune+QAT4'] if (ds, B, m) in agg)
    ax.set_ylim(lo - 2.5, fp + 1.0)
axs[0].set_ylabel('Test accuracy (%)')
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=3, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.14, 1, 1)); fig.savefig(f'{F}/fig2_accuracy_vs_budget.png', dpi=300); plt.close(fig)

# ---------------- Fig 3: allocations of proposed (bits & keep ratio) per dataset, per budget
fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.2), sharex='col')
for j, ds in enumerate(DS):
    if (ds, 2, 'Proposed') not in agg: continue
    full = None
    for k, B in enumerate([4, 3, 2, 1.5]):
        a = agg[(ds, B, 'Proposed')]; L = len(a['bits'])
        x = np.arange(L) + (k - 1.5) * 0.2
        axs[0, j].bar(x, a['bits'], width=0.18, color=['#9ec5f2', '#5aa0ea', '#257de0', '#0f4f99'][k], label=f'B={B}')
    axs[0, j].set_title(DSN[ds], fontsize=8.5); axs[0, j].set_yticks([2, 3, 4, 5, 6, 8])
    for k, B in enumerate([4, 3, 2, 1.5]):
        a = agg[(ds, B, 'Proposed')]; keeps = a['keeps']
        fullc = agg[(ds, 4, 'PTQ-Uniform')]['keeps'] if (ds, 4, 'PTQ-Uniform') in agg else keeps
        kr = [kk / ff for kk, ff in zip(keeps, fullc)]
        x = np.arange(len(kr)) + (k - 1.5) * 0.2
        axs[1, j].bar(x, kr, width=0.18, color=['#9ec5f2', '#5aa0ea', '#257de0', '#0f4f99'][k])
    L = len(agg[(ds, 4, 'Proposed')]['bits'])
    axs[1, j].set_xticks(range(L)); axs[1, j].set_xticklabels([f'C{i+1}' for i in range(L - 1)] + ['FC'])
    axs[1, j].set_ylim(0, 1.05)
axs[0, 0].set_ylabel('Weight bit-width'); axs[1, 0].set_ylabel('Channel keep ratio')
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=4, fontsize=7, frameon=False, title='Budget B (avg. bits/weight)', title_fontsize=7, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.11, 1, 1)); fig.savefig(f'{F}/fig3_allocations.png', dpi=300); plt.close(fig)

# ---------------- Fig 4: KL sensitivity heatmaps (seed 0) for each dataset
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7))
for ax, ds in zip(axs, DS):
    if ds not in tables: continue
    T = tables[ds]['flip']; Rr = tables[ds]['R']; Bb = tables[ds]['B']
    rows, labels = [], []
    for l, t in enumerate(T):
        t = np.array(t)
        for ri in range(t.shape[0]):
            rows.append(t[ri]); labels.append(('FC' if l == len(T) - 1 else f'C{l+1}') + (f' r={Rr[ri]:.2f}' if l < len(T) - 1 else ''))
    M = np.log10(np.array(rows) + 1e-3)
    im = ax.imshow(M, aspect='auto', cmap='Blues', vmin=-3, vmax=0)
    ax.set_xticks(range(len(Bb))); ax.set_xticklabels([f'{b}b' for b in Bb]); ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=5.2); ax.set_title(DSN[ds], fontsize=8); ax.grid(False)
if tables:
    cb = fig.colorbar(im, ax=axs, fraction=0.025, pad=0.02); cb.set_label('log10(Δ + 0.001)', fontsize=7)
fig.savefig(f'{F}/fig4_sensitivity.png', dpi=300, bbox_inches='tight'); plt.close(fig)

# ---------------- Fig 5: proxy vs validation accuracy (random bits-only configs)
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9))
for ax, ds in zip(axs, DS):
    if ds not in add: continue
    P = [p for p in add[ds] if not p['joint']]
    for k, c, mk, lb in [('flip', '#257de0', 'o', 'Flip+λKL (BEACON)'), ('kl', '#f47230', 's', 'Output KL'), ('hess', '#6a4ce2', 'D', 'Hessian trace (HAWQ)')]:
        x = np.array([p[k] for p in P]); x = (x - x.min()) / (x.max() - x.min() + 1e-12)
        ax.scatter(x, [100 * p['val'] for p in P], s=11, color=c, marker=mk, label=lb, edgecolor='white', lw=0.4)
    r = ad[ds]['bits']
    ax.set_title(f"{DSN[ds]}\nρ: flip {r['flip']:.2f}, KL {r['kl']:.2f}, H {r['hess']:.2f}", fontsize=7.2)
axs[0].set_ylabel('Val. accuracy before FT (%)')
fig.supxlabel('Predicted damage (min–max scaled)', fontsize=8, y=0.1)
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.13, 1, 1)); fig.savefig(f'{F}/fig5_proxy.png', dpi=300); plt.close(fig)

# ---------------- Fig 6: pre-fine-tuning accuracy (allocation quality) at B=2 and 3
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4))
for ax, ds in zip(axs, DS):
    ms = ['PTQ-Uniform', 'L1Prune+QAT4', 'HAWQ-MP', 'Proposed']; x = np.arange(len(ms))
    for k, B in enumerate([3, 2]):
        v = [agg[(ds, B, m)]['pre'] if (ds, B, m) in agg else 0 for m in ms]
        ax.bar(x + (k - 0.5) * 0.38, v, width=0.36, color=['#9ec5f2', '#257de0'][k], label=f'B={B} bits')
    ax.set_xticks(x); ax.set_xticklabels(['Uniform', 'L1-Prune', 'HAWQ', 'BEACON'], fontsize=6); ax.set_title(DSN[ds], fontsize=8); ax.set_ylim(0, 100)
axs[0].set_ylabel('Accuracy before fine-tuning (%)')
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=2, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(f'{F}/fig6_preft.png', dpi=300); plt.close(fig)
print(json.dumps({k: v for k, v in summary.items() if k != 'agg'}, indent=1, default=float))
