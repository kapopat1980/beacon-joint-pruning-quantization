"""Robustness check: re-fine-tune every stored configuration (same channels, same bit-widths, same training) with ONE
protocol change -- activation quantisation ranges are re-calibrated on the masked network before fine-tuning, so that
structurally pruned networks do not start from ranges measured on the unpruned network.
python -m beacon2.refit --task cifar100 --seeds 0 --cfgdir ./cfg --out ./out"""
import os, json, time, copy, argparse
import torch
from .net import arch, ProgNet, QNet, model_size_bits
from .data import TASKS, Feeder
from .alloc import taylor_saliency, l1_saliency, mask_from
from .run import CFG, set_seed, evaluate, finetune

L1_METHODS = ('GroupPrune', 'TwoStage')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', default='cifar100'); ap.add_argument('--seeds', type=int, nargs='+', default=[0])
    ap.add_argument('--cfgdir', required=True); ap.add_argument('--out', default='./out')
    ap.add_argument('--hours', type=float, default=11.3); a = ap.parse_args()
    deadline = time.time() + a.hours * 3600; dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(f'{a.out}/results', exist_ok=True)
    arch_name, loader = TASKS[a.task]; D = loader(); fd = Feeder(D, dev); A = arch(arch_name, D['ncls']); cfg = dict(CFG[a.task])
    for seed in a.seeds:
        OUT = f'{a.out}/results/{a.task}_recal_s{seed}.json'
        R = json.load(open(OUT)) if os.path.exists(OUT) else dict(task=a.task, seed=seed, protocol='recalibrate-after-masking', runs=[])
        done = {(r['method'], str(r['budget'])) for r in R['runs']}
        todo = []
        for f in [f'{a.cfgdir}/{a.task}_s{seed}.json', f'{a.cfgdir}/{a.task}_hw_s{seed}.json']:
            if os.path.exists(f): todo += [r for r in json.load(open(f))['runs']]
        pri = lambda r: (0 if 'T' in str(r['budget']) else 1, float(str(r['budget']).split('T')[0]))
        todo.sort(key=pri)                                   # tightest settings first
        fp = ProgNet(A).to(dev); fp.load_state_dict(torch.load(f'{a.out}/ckpt/{a.task}_s{seed}.pt', map_location=dev)); fp.eval()
        for p in fp.parameters(): p.requires_grad_(False)
        NC = 512; set_seed(seed + 100); perm = torch.randperm(len(D['Xtr']), device=dev)
        Xc, yc = fd.take('tr', perm[:NC])
        base = QNet(fp).to(dev); base.eval(); base.calibrate(Xc)
        tay = taylor_saliency(copy.deepcopy(base), Xc, yc); l1 = l1_saliency(base)
        print(f'== {a.task} seed {seed}: {len(todo)} stored configurations', flush=True)
        for r in todo:
            key = (r['method'], str(r['budget']))
            if key in done: continue
            if time.time() > deadline: print('time limit reached'); break
            t = time.time(); imp = l1 if r['method'].startswith(L1_METHODS) else tay
            qq = copy.deepcopy(base)
            for g in A['groups']: qq.set_mask(g, mask_from(imp[g], r['keeps'][g]))
            qq.configure(r['bits']); qq.aq = False; qq.calibrate(Xc)          # <- the only change: re-calibrate after masking
            qq.aq = True; pre = evaluate(qq, fd, 'te')[0]
            if r['method'] != 'PTQ-Uniform': finetune(qq, fp, fd, cfg, seed, kd=(r['method'] != 'BEACON-noKD'))
            acc, f1 = evaluate(qq, fd, 'te')
            rec = dict(method=r['method'], budget=r['budget'], acc=acc, f1=f1, pre_ft_acc=pre, acc_orig=r['acc'],
                       size_bits=model_size_bits(A, r['keeps'], r['bits']), secs=time.time() - t)
            R['runs'].append(rec); done.add(key); json.dump(R, open(OUT, 'w'))
            print(f"{str(r['budget']):8s} {r['method']:18s} acc={acc:.4f} (orig {r['acc']:.4f}) pre={pre:.4f} ({rec['secs']:.0f}s)", flush=True)
        print(f'SEED {seed} DONE', flush=True)
    print('ALL DONE')


if __name__ == '__main__':
    main()
