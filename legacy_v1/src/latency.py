"""Measured CPU latency (batch 1, single thread) of deployable compact models.
FP32 (PyTorch eager) and INT8 (PyTorch quantized engine 'qnnpack' = ARM-mobile kernel library, run here on x86)."""
import warnings; warnings.filterwarnings('ignore')
import sys, os, json, time, io, statistics, glob
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(__file__))
from common import SPECS, ROOT
RES = os.path.join(ROOT, 'results')
torch.set_num_threads(1)
torch.backends.quantized.engine = 'qnnpack'


class Compact(nn.Module):
    def __init__(self, spec, keeps):
        super().__init__()
        Conv = nn.Conv2d if spec['dim'] == 2 else nn.Conv1d
        Pool = nn.MaxPool2d if spec['dim'] == 2 else nn.MaxPool1d
        GAP = nn.AdaptiveAvgPool2d(1) if spec['dim'] == 2 else nn.AdaptiveAvgPool1d(1)
        layers = []; cin = spec['layers'][0][0]
        for (ci, co, k, p), kc in zip(spec['layers'], keeps):
            layers += [Conv(cin, kc, k, padding=k // 2), nn.ReLU()]
            if p > 1: layers.append(Pool(p))
            cin = kc
        self.features = nn.Sequential(*layers); self.gap = GAP
        self.fc = nn.Linear(cin, spec['ncls'])
        self.q = torch.ao.quantization.QuantStub(); self.dq = torch.ao.quantization.DeQuantStub()

    def forward(self, x):
        x = self.q(x); x = self.features(x); x = self.gap(x).flatten(1); x = self.fc(x); return self.dq(x)


def to_int8(m, shape, engine='qnnpack'):
    torch.backends.quantized.engine = engine
    m.eval()
    names = [n for n, _ in m.features.named_children()]
    fuse = [[names[i], names[i + 1]] for i in range(len(names) - 1)
            if isinstance(m.features[i], (nn.Conv2d, nn.Conv1d)) and isinstance(m.features[i + 1], nn.ReLU)]
    torch.ao.quantization.fuse_modules(m.features, fuse, inplace=True)
    m.qconfig = torch.ao.quantization.get_default_qconfig(engine)
    torch.ao.quantization.prepare(m, inplace=True)
    with torch.no_grad():
        for _ in range(4): m(torch.randn(8, *shape))
    torch.ao.quantization.convert(m, inplace=True)
    return m


def bench(m, shape, n=400, warm=50):
    x = torch.randn(1, *shape); ts = []
    with torch.inference_mode():
        for _ in range(warm): m(x)
        for _ in range(n):
            t = time.perf_counter(); m(x); ts.append((time.perf_counter() - t) * 1e3)
    return statistics.median(ts), float(np.percentile(ts, 90))


def file_kb(m):
    b = io.BytesIO(); torch.save(m.state_dict(), b); return len(b.getvalue()) / 1024


SHAPES = dict(audio=(1, 40, 63), image=(1, 28, 28), sensor=(9, 128))
out = {}
for ds in ['audio', 'image', 'sensor']:
    fs = sorted(glob.glob(f'{RES}/{ds}_s0.json'))
    if not fs: continue
    R = json.load(open(fs[0]))
    spec = SPECS[ds]; shape = SHAPES[ds]; full = [l[1] for l in spec['layers']]
    cfgs = {'dense': full}
    R2 = json.load(open(fs[0].replace('.json', '_v2.json')))
    for r in [x for x in R['runs'] if x['method'] != 'Proposed'] + R2['runs']:
        if r['method'] in ('Proposed', 'L1Prune+QAT4', 'L1Prune+QAT2'):
            cfgs[f"{r['method']}@{r['budget']}"] = r['keeps']
    res = {}
    for name, keeps in cfgs.items():
        torch.manual_seed(0)
        m32 = Compact(spec, keeps).eval()
        f32, f32p = bench(m32, shape)
        m8 = to_int8(Compact(spec, keeps), shape, 'x86')
        i8, i8p = bench(m8, shape)
        mq = to_int8(Compact(spec, keeps), shape, 'qnnpack')
        iq, iqp = bench(mq, shape)
        res[name] = dict(keeps=keeps, fp32_ms=f32, fp32_p90=f32p, int8_ms=i8, int8_p90=i8p, qnn_ms=iq, qnn_p90=iqp,
                         int8_file_kb=file_kb(m8), fp32_file_kb=file_kb(m32))
        print(ds, name, keeps, f'fp32 {f32:.3f}ms  int8(x86) {i8:.3f}ms  int8(qnnpack) {iq:.3f}ms  file {res[name]["int8_file_kb"]:.1f}KB', flush=True)
    out[ds] = res
json.dump(out, open(RES + '/latency.json', 'w'), indent=1)
