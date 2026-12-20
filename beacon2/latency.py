"""On-device latency model for hardware-aware BEACON.

1. make_lut_kit(): builds one single-layer INT8 TFLite model for every (layer, kept-input, kept-output) combination on the
   keep-ratio grid and zips them with bench_lut.sh (run once on the phone; ~10-20 min).
2. LatencyModel: loads the phone's per-layer measurements, interpolates any (kin, kout) bilinearly on the measured grid,
   and maps the layer sum to end-to-end latency with a linear calibration fitted on whole-model phone measurements.
usage: python -m beacon2.latency kit --out ./lutkit          (needs tensorflow)
       python -m beacon2.latency fit --lut lut_results.csv --e2e latency_results.csv --index index_all.json --out latmodel.json
"""
import os, sys, json, glob, argparse, zipfile, itertools
import numpy as np
from .net import arch
from .alloc import R_SET, keep_count

ARCHS = dict(cifar10=('resnet20', 10, (32, 32, 3)), cifar100=('mbv2_050', 100, (32, 32, 3)),
             speechcmd=('kwsres', 35, (40, 101, 1)), har=('har1d', 6, (128, 9)))


def in_sizes(A, inshape):
    """Spatial input size of every layer (follows the register program)."""
    sz = {'r0': list(inshape[:-1])}; out = {}
    for ins in A['prog']:
        if ins[0] == 'conv':
            _, lid, s, d = ins; out[lid] = sz[s]; sz[d] = A['layers'][lid]['osize']
        elif ins[0] == 'add':
            sz[ins[3]] = sz[ins[1]]
        else:
            out[ins[2]] = sz[ins[1]]
    return out


def grid(A, g, cfix):
    if g in ('in', 'out'): return [cfix]
    return sorted({keep_count(A['gsize'][g], r) for r in R_SET})


def layer_key(A, lid, L, isz, kin, kout):
    dw = L['kind'] == 'conv' and L['groups'] > 1
    if dw: kin = kout
    return f"{A['dim']}d_{L['kind']}_k{L['k']}_s{L['stride']}_{'dw' if dw else 'std'}_{'x'.join(map(str, isz))}_ci{kin}_co{kout}_{L['act']}"


def layer_grid(A, inshape):
    isz = in_sizes(A, inshape); items = []
    for lid, L in enumerate(A['layers']):
        gi = grid(A, L['gin'], L['cin']); go = grid(A, L['gout'], L['cout'])
        dw = L['kind'] == 'conv' and L['groups'] > 1
        for kin, kout in ([(c, c) for c in go] if dw else itertools.product(gi, go)):
            items.append((lid, kin, kout, layer_key(A, lid, L, isz[lid], kin, kout)))
    return items, isz


def single_layer_model(A, L, isz, kin, kout):
    import tensorflow as tf
    Ls = tf.keras.layers; dw = L['kind'] == 'conv' and L['groups'] > 1
    if L['kind'] == 'fc':
        inp = Ls.Input(shape=tuple(isz) + (kin,))
        z = (Ls.GlobalAveragePooling2D() if A['dim'] == 2 else Ls.GlobalAveragePooling1D())(inp)
        return tf.keras.Model(inp, Ls.Dense(kout)(z)), tuple(isz) + (kin,)
    shape = tuple(isz) + ((kout if dw else kin),)
    inp = Ls.Input(shape=shape)
    if dw: y = Ls.DepthwiseConv2D(L['k'], L['stride'], padding='same')(inp)
    elif A['dim'] == 2: y = Ls.Conv2D(kout, L['k'], L['stride'], padding='same')(inp)
    else: y = Ls.Conv1D(kout, L['k'], L['stride'], padding='same')(inp)
    if L['act'] == 'relu': y = Ls.ReLU()(y)
    return tf.keras.Model(inp, y), shape


def make_lut_kit(out):
    from .export_tflite import to_tflite
    md = f'{out}/lut_kit/models'; os.makedirs(md, exist_ok=True); index = {}
    for task, (an, nc, shp) in ARCHS.items():
        A = arch(an, nc); items, isz = layer_grid(A, shp)
        for lid, kin, kout, key in items:
            fn = f'{key}.tflite'
            if key not in index:
                if not os.path.exists(f'{md}/{fn}'):
                    m, s = single_layer_model(A, A['layers'][lid], isz[lid], kin, kout)
                    open(f'{md}/{fn}', 'wb').write(to_tflite(m, s, True))
                index[key] = fn
        print(task, len(items), 'layer configs; unique so far', len(index), flush=True)
    json.dump(index, open(f'{out}/lut_kit/lut_index.json', 'w'))
    here = os.path.dirname(os.path.abspath(__file__))
    with zipfile.ZipFile(f'{out}/BEACON_lut_kit.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for p in glob.glob(f'{md}/*.tflite'): z.write(p, f'lut_kit/models/{os.path.basename(p)}')
        z.write(f'{out}/lut_kit/lut_index.json', 'lut_kit/lut_index.json')
        for f in ['bench_lut.sh', 'pack_bench.c', 'pack_specs.txt']:
            if os.path.exists(f'{here}/{f}'): z.write(f'{here}/{f}', f'lut_kit/{f}')
            elif os.path.exists(f'{out}/{f}'): z.write(f'{out}/{f}', f'lut_kit/{f}')
    print('kit ->', f'{out}/BEACON_lut_kit.zip', len(index), 'models')


class LatencyModel:
    """Predicts single-thread latency (microseconds) of a compressed configuration on the measured phone."""
    def __init__(self, path, task):
        J = json.load(open(path)); self.lut = J['lut']; self.cal = J['calib'][task]
        an, nc, shp = ARCHS[task]; self.A = arch(an, nc); self.isz = in_sizes(self.A, shp)
        self._grids = {}

    def layer_us(self, lid, kin, kout):
        A, L = self.A, self.A['layers'][lid]
        dw = L['kind'] == 'conv' and L['groups'] > 1
        gi = grid(A, L['gin'], L['cin']); go = grid(A, L['gout'], L['cout'])
        f = lambda a, b: self.lut[layer_key(A, lid, L, self.isz[lid], a, b)]
        if dw:
            return float(np.interp(kout, go, [f(c, c) for c in go]))
        # bilinear interpolation on the measured (kin, kout) grid
        Z = np.array([[f(a, b) for b in go] for a in gi])
        zi = np.array([np.interp(kout, go, Z[i]) for i in range(len(gi))])
        return float(np.interp(kin, gi, zi))

    def raw(self, keeps):
        from .net import group_keep
        A = self.A; t = 0.0
        for lid, L in enumerate(A['layers']):
            t += self.layer_us(lid, group_keep(A, keeps, L['gin']), group_keep(A, keeps, L['gout']))
        return t

    def predict(self, keeps):
        return self.cal['a'] * self.raw(keeps) + self.cal['b']


def fit(lut_csv, e2e_csv, index_json, out):
    import csv
    lut = {}
    for r in csv.DictReader(open(lut_csv)):
        if r['avg_us']: lut[r['file'].replace('.tflite', '')] = float(r['avg_us'])
    e2e = {r['file']: float(r['avg_us']) for r in csv.DictReader(open(e2e_csv)) if r['threads'] == '1' and r['avg_us']}
    idx = json.load(open(index_json)); J = dict(lut=lut, calib={})
    tmp = f'{out}.tmp'; json.dump(dict(lut=lut, calib={t: dict(a=1, b=0) for t in ARCHS}), open(tmp, 'w'))
    for task in ARCHS:
        lm = LatencyModel(tmp, task); xs, ys = [], []
        for it in idx:
            if it['task'] != task or not it['int8'] or it['file'] not in e2e: continue
            xs.append(lm.raw(it['keeps'])); ys.append(e2e[it['file']])
        xs, ys = np.array(xs), np.array(ys); a, b = np.polyfit(xs, ys, 1); pred = a * xs + b
        r2 = 1 - ((ys - pred) ** 2).sum() / ((ys - ys.mean()) ** 2).sum()
        mape = float(np.mean(np.abs(pred - ys) / ys) * 100)
        J['calib'][task] = dict(a=float(a), b=float(b), r2=float(r2), mape=mape, n=int(len(xs)))
        print(task, J['calib'][task])
    os.remove(tmp); json.dump(J, open(out, 'w'))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('--out', default='./lutkit')
    ap.add_argument('--lut'); ap.add_argument('--e2e'); ap.add_argument('--index'); a = ap.parse_args()
    if a.cmd == 'kit': make_lut_kit(a.out)
    else: fit(a.lut, a.e2e, a.index, a.out)
