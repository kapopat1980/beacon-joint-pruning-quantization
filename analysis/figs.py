import json, csv, re, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
S = json.load(open('results/stats.json')); R = 'results'; F = 'figures'
import os; os.makedirs(F, exist_ok=True)
C = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#8a63d2', '#6b6b6b']
INK, INK2, GRID = '#1f1f1f', '#5c5c5c', '#e3e3e3'
plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.spines.top': False, 'axes.spines.right': False})
TN = dict(cifar10='CIFAR-10 / ResNet-20', cifar100='CIFAR-100 / MobileNetV2-0.5', speechcmd='Speech Commands v2 / KWS-ResNet', har='UCI-HAR / 1D-ResNet')
METH = [('BEACON', 'BEACON (ours)', C[0], 'o'), ('HAWQ-MP', 'HAWQ-MP', C[1], 's'), ('TwoStage', 'Two-stage', C[2], '^'),
        ('RandomSearch', 'Random search', C[3], 'D'), ('GroupPrune+QAT4', 'Group prune + QAT4', C[4], 'v'), ('QAT-Uniform', 'QAT uniform (over budget)', C[7], 'x')]

# ---------------- Fig 2: accuracy vs budget
fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6))
for ax, t in zip(axs.flat, ['cifar100', 'cifar10', 'speechcmd', 'har']):
    T = S['tasks'][t]; cells = T['cells']; xs = [4, 3, 2, 1.5]
    for m, lab, col, mk in METH:
        pts = [(B, cells[f'{B}|{m}']['acc'], cells[f'{B}|{m}']['sd']) for B in xs if f'{B}|{m}' in cells]
        if not pts: continue
        b, a, sd = zip(*pts)
        ax.errorbar(b, a, yerr=sd, color=col, marker=mk, ms=5 if m != 'BEACON' else 6, lw=2 if m == 'BEACON' else 1.3,
                    ls='--' if m == 'QAT-Uniform' else '-', capsize=2, label=lab, zorder=5 if m == 'BEACON' else 3,
                    mec='white', mew=0.8)
    ax.axhline(T['fp32'], color=INK2, lw=0.9, ls=':'); ax.text(3.98, T['fp32'], 'FP32', color=INK2, fontsize=7.5, va='bottom', ha='left')
    ax.set_xlim(4.15, 1.35); ax.set_xticks(xs); ax.set_xticklabels(['4', '3', '2', '1.5'])
    lo = {'cifar100': 40, 'cifar10': 64, 'speechcmd': 92, 'har': 92.5}[t]
    hi = max([T['fp32']] + [c['acc'] + c['sd'] for k, c in cells.items() if k.split('|')[1] in [m[0] for m in METH]])
    ax.set_ylim(lo, hi + (hi - lo) * 0.06)
    ax.set_title(TN[t], fontsize=9, color=INK); ax.set_xlabel('Size budget (bits per weight)'); ax.set_ylabel('Top-1 accuracy (%)')
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(f'{F}/fig2_accuracy_vs_budget.png', dpi=300); plt.close(fig)

# ---------------- Fig 3: CIFAR-100 accuracy vs measured phone latency
L = S['lat']; dense = L['main|cifar100__dense__int8|1']
fig, ax = plt.subplots(figsize=(6.6, 4.2))
pts = {'BEACON': [], 'BEACON-HW': [], 'TwoStage': [], 'TwoStage-HW': [], 'RandomSearch': [], 'RandomSearch-HW': [], 'GroupPrune': [], 'GroupPrune-HW': []}
for k, v in L.items():
    tag, f, th = k.split('|')
    if th != '1' or not f.startswith('cifar100__') or 'dense' in f: continue
    _, m, b, _ = f.split('__'); B = b[1:]
    m = m.replace('PQAT', '+QAT')
    cell = (S['hw'] if 'HW' in m else S['tasks']['cifar100']['cells']).get(f'{B}|{m}')
    if cell is None: continue
    key = m if m in pts else ('GroupPrune-HW' if 'HW' in m else 'GroupPrune')
    pts[key].append((v / 1000, cell['acc']))
sty = {'BEACON': (C[0], 'o', 'BEACON (size budget)'), 'BEACON-HW': (C[0], '*', 'BEACON-HW (size + latency)'),
       'TwoStage': (C[2], '^', 'Two-stage'), 'TwoStage-HW': (C[2], '<', 'Two-stage-HW'),
       'RandomSearch': (C[3], 'D', 'Random search'), 'RandomSearch-HW': (C[3], 'd', 'Random search-HW'),
       'GroupPrune': (C[4], 'v', 'Group prune + QAT'), 'GroupPrune-HW': (C[4], 'p', 'Group prune-HW')}
for k, p in pts.items():
    if not p: continue
    x, y = zip(*p); col, mk, lab = sty[k]
    ax.scatter(x, y, s=70 if k == 'BEACON-HW' else 34, c=col, marker=mk, label=lab, edgecolors='white', linewidths=0.7,
               zorder=5 if 'BEACON' in k else 3, alpha=1 if 'BEACON' in k else 0.9)
ax.scatter([dense / 1000], [S['tasks']['cifar100']['a8']], s=50, c=INK, marker='s', label='Uncompressed INT8', zorder=6)
for tf in (0.75, 0.6): ax.axvline(tf * S['hw_dense_pred'] / 1000, color=INK2, ls=':', lw=0.9); ax.text(tf * S['hw_dense_pred'] / 1000, 2, f' {int(tf*100)}% target', fontsize=7.5, color=INK2, rotation=90, va='bottom')
ax.set_xlabel('Measured single-thread latency on Samsung Galaxy A52s (ms)'); ax.set_ylabel('CIFAR-100 top-1 accuracy (%)')
ax.legend(frameon=False, fontsize=7.5, loc='lower right', ncol=2); ax.set_ylim(0, 75)
fig.tight_layout(); fig.savefig(f'{F}/fig3_accuracy_vs_latency.png', dpi=300); plt.close(fig)

# ---------------- Fig 4: BEACON allocation on MobileNetV2 at B=2 (seed 0) vs HAWQ-MP
import sys; sys.path.insert(0, '.')
from beacon2.net import arch, group_keep
A = arch('mbv2_050', 100); J = json.load(open(f'{R}/cifar100_s0.json'))
get = lambda m, B: [r for r in J['runs'] if r['method'] == m and r['budget'] == B][0]
fig, axs = plt.subplots(2, 1, figsize=(7.2, 4.4), sharex=True)
x = np.arange(len(A['layers']))
for m, col, off, lab in [('BEACON', C[0], -0.2, 'BEACON'), ('HAWQ-MP', C[1], 0.2, 'HAWQ-MP')]:
    r = get(m, 2)
    axs[0].bar(x + off, r['bits'], width=0.4, color=col, label=lab)
    kf = [group_keep(A, r['keeps'], L['gout']) / L['cout'] for L in A['layers']]
    axs[1].bar(x + off, kf, width=0.4, color=col, label=lab)
dw = [i for i, L in enumerate(A['layers']) if L['kind'] == 'conv' and L['groups'] > 1]
for a in axs:
    for i in dw: a.axvspan(i - 0.5, i + 0.5, color='#f3f3f3', zorder=0)
axs[0].set_ylabel('Weight bits'); axs[0].set_yticks([2, 3, 4, 5, 6, 8]); axs[0].set_ylim(0, 9.2); axs[0].legend(frameon=False, ncol=2, fontsize=8, loc='upper right')
axs[1].set_ylabel('Kept output\nchannels (fraction)'); axs[1].set_xlabel('Layer index (shaded: depthwise convolutions)'); axs[1].set_ylim(0, 1.05)
fig.tight_layout(); fig.savefig(f'{F}/fig4_allocation.png', dpi=300); plt.close(fig)

# ---------------- Fig 5: predicted vs measured latency
sys.path.insert(0, '.')
from beacon2.latency import LatencyModel
idx = json.load(open('results/phone_models_index.json'))
fig, ax = plt.subplots(figsize=(4.6, 4.2)); allp = []
for ti, t in enumerate(['cifar100', 'cifar10', 'speechcmd', 'har']):
    lm = LatencyModel(f'{R}/latmodel.json', t); xs, ys = [], []
    for it in idx:
        if it['task'] != t or not it['int8']: continue
        k = f"main|{it['file'].replace('.tflite', '')}|1"
        if k in L: xs.append(lm.predict(it['keeps']) / 1000); ys.append(L[k] / 1000)
    if t == 'cifar100':
        for r in json.load(open(f'{R}/cifar100_hw_s0.json'))['runs']:
            k = f"hw|cifar100__{r['method']}__B{r['budget']}__int8|1"
            if k in L: xs.append(r['lat_pred'] / 1000); ys.append(L[k] / 1000)
    ax.scatter(xs, ys, s=22, c=C[ti], label=TN[t].split(' /')[0], edgecolors='white', linewidths=0.5); allp += list(zip(xs, ys))
mx = max(max(p) for p in allp) * 1.05; ax.plot([0, mx], [0, mx], color=INK2, lw=0.8, ls='--'); ax.set_xlim(0, mx); ax.set_ylim(0, mx)
ax.set_xlabel('Predicted latency (ms)'); ax.set_ylabel('Measured latency (ms)'); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(f'{F}/fig5_latency_model.png', dpi=300); plt.close(fig)

# ---------------- Fig 6: accuracy before fine-tuning (allocation quality) at B=2 and 1.5
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
ms = [('BEACON', 'BEACON', C[0]), ('RandomSearch', 'Random search', C[3]), ('HAWQ-MP', 'HAWQ-MP', C[1]), ('TwoStage', 'Two-stage', C[2]), ('GroupPrune+QAT4', 'Group prune', C[4])]
for ax, B in zip(axs, [2, 1.5]):
    for j, (m, lab, col) in enumerate(ms):
        vals = [S['tasks'][t]['cells'].get(f'{B}|{m}', {}).get('pre', np.nan) for t in ['cifar100', 'cifar10', 'speechcmd', 'har']]
        ax.bar(np.arange(4) + (j - 2) * 0.16, vals, width=0.16, color=col, label=lab)
    ax.set_xticks(np.arange(4)); ax.set_xticklabels(['CIFAR-100', 'CIFAR-10', 'Speech', 'HAR'])
    ax.set_title(f'{B} bits per weight', fontsize=9); ax.grid(axis='x', visible=False)
axs[0].set_ylabel('Accuracy before fine-tuning (%)')
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=5, frameon=False, fontsize=7.5)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(f'{F}/fig6_pre_finetune.png', dpi=300); plt.close(fig)

# ---------------- Fig 1: pipeline
fig, ax = plt.subplots(figsize=(7.4, 3.3)); ax.set_xlim(0, 100); ax.set_ylim(0, 44); ax.axis('off')
def box(x, y, w, h, title, body, col):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.2', fc='white', ec=col, lw=1.4))
    ax.text(x + w / 2, y + h - 2.2, title, ha='center', va='top', fontsize=8.2, weight='bold', color=INK)
    ax.text(x + w / 2, y + h - 6.6, body, ha='center', va='top', fontsize=7, color=INK2, linespacing=1.35)
def arr(x1, y1, x2, y2): ax.annotate('', (x2, y2), (x1, y1), arrowprops=dict(arrowstyle='->', color=INK2, lw=1.1))
box(1, 24, 17, 18, '1  Dependency\ngroups', 'union-find over\nresidual adds and\ndepthwise ties\n(coupled channels)', C[0])
box(21.5, 24, 17, 18, '2  Damage\ntables', 'measured flip-rate\n+ 0.05 KL per group\nkeep-ratio and per\nlayer bit-width', C[0])
box(42, 24, 18, 18, '3  Exact Pareto\nDP over blocks', 'state = kept channels\nof the residual stream;\nsize counted exactly\n(weights+bias+scales)', C[0])
box(63.5, 24, 16, 18, '4  Context\nrefinement', 'tables re-measured\naround the incumbent\n(2 rounds), measured\nselection', C[0])
box(83, 24, 16, 18, '5  KD-QAT\nrecovery', 'LSQ steps, T = 4\ndistillation, INT8\nactivations', C[0])
box(42, 1.5, 18, 17, 'Latency extension', 'Lagrangian term\nλ·t(layer, c_in, c_out)\nbisection on λ to meet\nthe phone target', C[1])
box(63.5, 1.5, 16, 17, 'Phone latency\ntable', '811 single-layer INT8\nmodels timed on the\nGalaxy A52s; linear\ncalibration', C[1])
box(83, 1.5, 16, 17, 'Deploy', 'packed sub-byte\nweights; unpacked\nonce to INT8 at load\n(TFLite / XNNPACK)', C[2])
for a, b in [(18.4, 39.4), (38.9, 60.4), (60.4, 80.0)]: pass
arr(18.6, 33, 21.1, 33); arr(39.1, 33, 41.6, 33); arr(60.6, 33, 63.1, 33); arr(80.1, 33, 82.6, 33)
arr(63.1, 10, 60.6, 10); arr(51, 18.9, 51, 23.6); arr(91, 23.6, 91, 18.9)
fig.tight_layout(); fig.savefig(f'{F}/fig1_pipeline.png', dpi=300); plt.close(fig)
print('figures written')
