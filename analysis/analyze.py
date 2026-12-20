"""Aggregates every result file into stats.json (all manuscript numbers come from here)."""
import json, csv, collections, numpy as np
from scipy.stats import wilcoxon
R = 'results'
TASKS = ['cifar10', 'cifar100', 'speechcmd', 'har']; BUD = [4, 3, 2, 1.5]
out = dict(tasks={}, wins={}, wilcoxon={}, hw={}, recal={}, lat={}, latmodel={}, pack={}, alloc={})


def load(t, s, kind=''):
    return json.load(open(f'{R}/{t}{kind}_s{s}.json'))


for t in TASKS:
    runs = collections.defaultdict(list); fp = []; a8 = []; meta = {}
    for s in range(3):
        J = load(t, s); fp.append(J['fp32_acc']); a8.append(J['a8_acc']); meta = dict(n_weights=J['n_weights'], fp32_bits=J['fp32_bits'], fp32_macs=J['fp32_macs'], arch=J['arch'])
        for r in J['runs']: runs[(r['budget'], r['method'])].append(r)
        for B, al in J['alloc'].items():
            for m, x in al.items():
                out['alloc'].setdefault(f'{t}|{B}|{m}', []).append(dict(secs=x.get('secs'), n=x.get('n_eval', x.get('n'))))
    cells = {}
    for (B, m), v in runs.items():
        a = np.array([x['acc'] for x in v]) * 100
        cells[f'{B}|{m}'] = dict(acc=float(a.mean()), sd=float(a.std(ddof=0)), n=len(v), f1=float(np.mean([x['f1'] for x in v]) * 100),
                                 pre=float(np.mean([x['pre_ft_acc'] for x in v]) * 100), kb=float(np.mean([x['size_bits'] for x in v]) / 8192),
                                 within=bool(all(x['within'] for x in v)), mmac=float(np.mean([x['macs'] for x in v]) / 1e6),
                                 cr=float(np.mean([x['cr'] for x in v])), avgbits=float(np.mean([x['avg_bits'] for x in v])),
                                 accs=[float(x) for x in a])
    out['tasks'][t] = dict(fp32=float(np.mean(fp) * 100), fp32_sd=float(np.std(fp) * 100), a8=float(np.mean(a8) * 100), cells=cells, **meta,
                           fp32_kb=meta['fp32_bits'] / 8192)

# wins and paired tests (budget-respecting baselines only)
BASES = ['PTQ-Uniform', 'QAT-Uniform', 'HAWQ-MP', 'GroupPrune+QAT4', 'GroupPrune+QAT2', 'TwoStage', 'RandomSearch']
pairs = collections.defaultdict(list); wins = 0; total = 0; ties = 0
for t in TASKS:
    C = out['tasks'][t]['cells']
    for B in BUD:
        if f'{B}|BEACON' not in C: continue
        feas = [(C[f'{B}|{m}']['acc'], m) for m in BASES if f'{B}|{m}' in C and C[f'{B}|{m}']['within']]
        total += 1; best = max(feas) if feas else (-1, None)
        if C[f'{B}|BEACON']['acc'] >= best[0] - 1e-9: wins += 1
        elif C[f'{B}|BEACON']['acc'] >= best[0] - (C[f'{B}|BEACON']['sd'] + C[f'{B}|{best[1]}']['sd']): ties += 1
        for m in BASES:
            k = f'{B}|{m}'
            if k in C and C[k]['within']:
                for s in range(3): pairs[m].append((C[f'{B}|BEACON']['accs'][s], C[k]['accs'][s], t, B))
out['wins'] = dict(wins=wins, total=total, within_noise=ties)
for m, v in pairs.items():
    d = np.array([a - b for a, b, *_ in v])
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    out['wilcoxon'][m] = dict(n=len(d), mean_diff=float(d.mean()), median_diff=float(np.median(d)), p=float(p), beacon_better=int((d > 0).sum()))
# tight-budget subset (B <= 2)
for m, v in pairs.items():
    d = np.array([a - b for a, b, t, B in v if B <= 2])
    if len(d) > 5: out['wilcoxon'][m + '|tight'] = dict(n=len(d), mean_diff=float(d.mean()), p=float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0)

# hardware-aware and recalibration
for kind, key in [('_hw', 'hw'), ('_recal', 'recal')]:
    runs = collections.defaultdict(list)
    for s in range(3):
        for r in load('cifar100', s, kind)['runs']: runs[(str(r['budget']), r['method'])].append(r)
    for (B, m), v in runs.items():
        a = np.array([x['acc'] for x in v]) * 100
        d = dict(acc=float(a.mean()), sd=float(a.std()), n=len(v), accs=[float(x) for x in a])
        if key == 'hw':
            d.update(lat_pred=float(np.mean([x['lat_pred'] for x in v])), kb=float(np.mean([x['size_bits'] for x in v]) / 8192),
                     mmac=float(np.mean([x['macs'] for x in v]) / 1e6), pre=float(np.mean([x['pre_ft_acc'] for x in v]) * 100))
        else:
            o = np.array([x['acc_orig'] for x in v]) * 100; d.update(orig=float(o.mean()), orig_sd=float(o.std()))
        out[key][f'{B}|{m}'] = d
for s in range(3):
    J = load('cifar100', s, '_hw')
    for B, al in J['alloc'].items():
        for m, x in al.items(): out['alloc'].setdefault(f'cifar100|{B}|{m}', []).append(dict(secs=x.get('secs'), n=x.get('n_eval', x.get('n'))))
out['hw_dense_pred'] = load('cifar100', 0, '_hw')['dense_us']

# phone latency (main kit and hardware-aware kit)
for f, tag in [('latency_results.csv', 'main'), ('latency_hw_results.csv', 'hw')]:
    for r in csv.DictReader(open(f'{R}/{f}')):
        out['lat'][f"{tag}|{r['file'].replace('.tflite', '')}|{r['threads']}"] = float(r['avg_us'])
LM = json.load(open(f'{R}/latmodel.json')); out['latmodel'] = LM['calib']; out['lut_n'] = len(LM['lut'])
for r in csv.DictReader(open(f'{R}/pack_results.csv')):
    if r['name'] != 'device': out['pack'][r['name']] = dict(packed_kb=float(r['packed_kb']), int8_kb=float(r['int8_kb']), us=float(r['unpack_us_median']))
json.dump(out, open('results/stats.json', 'w'), indent=1)
print('wins', out['wins']); print(json.dumps(out['wilcoxon'], indent=0)[:1500])
