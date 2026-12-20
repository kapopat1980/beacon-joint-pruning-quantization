"""Export the compact architectures chosen by each method (seed-0 configurations) to TensorFlow Lite for on-phone
latency measurement.  Latency depends only on the architecture (kept channels), not on the weight values, so the
Keras models use random weights; INT8 models are fully integer-quantised with a random representative set.
Sub-8-bit weight storage is not executed natively by mobile INT8 kernels, so all compressed models run as INT8.
usage: python -m beacon2.export_tflite --out ./out"""
import os, json, glob, argparse, zipfile
import numpy as np
from .net import arch
from .data import TASKS

NCLS = dict(cifar10=10, cifar100=100, speechcmd=35, har=6)
SHAPE = dict(cifar10=(32, 32, 3), cifar100=(32, 32, 3), speechcmd=(40, 101, 1), har=(128, 9))
METHODS = ['BEACON', 'GroupPrune+QAT4', 'GroupPrune+QAT2', 'TwoStage', 'RandomSearch',
           'BEACON-HW', 'GroupPrune-HW', 'TwoStage-HW', 'RandomSearch-HW']


def keras_model(A, keeps, shape):
    import tensorflow as tf
    L_ = tf.keras.layers; dim = A['dim']
    def kp(g, L):
        if g == 'in': return L['cin']
        if g == 'out': return L['cout']
        return int(keeps[g])
    inp = L_.Input(shape=shape); R = {'r0': inp}
    for ins in A['prog']:
        if ins[0] == 'conv':
            _, lid, s, d = ins; L = A['layers'][lid]; co = kp(L['gout'], L)
            if L['groups'] > 1:
                y = L_.DepthwiseConv2D(L['k'], L['stride'], padding='same')(R[s])
            elif dim == 2:
                y = L_.Conv2D(co, L['k'], L['stride'], padding='same')(R[s])
            else:
                y = L_.Conv1D(co, L['k'], L['stride'], padding='same')(R[s])
            R[d] = L_.ReLU()(y) if L['act'] == 'relu' else y
        elif ins[0] == 'add':
            _, a, b, d, relu = ins; y = L_.Add()([R[a], R[b]]); R[d] = L_.ReLU()(y) if relu else y
        else:
            _, s, lid = ins
            z = (L_.GlobalAveragePooling2D() if dim == 2 else L_.GlobalAveragePooling1D())(R[s])
            out = L_.Dense(A['layers'][lid]['cout'])(z)
    return tf.keras.Model(inp, out)


def to_tflite(model, shape, int8):
    import tensorflow as tf
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    if int8:
        def rep():
            for _ in range(32): yield [np.random.randn(1, *shape).astype(np.float32)]
        conv.optimizations = [tf.lite.Optimize.DEFAULT]; conv.representative_dataset = rep
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8; conv.inference_output_type = tf.int8
    return conv.convert()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default=os.environ.get('BEACON_OUT', './out'))
    ap.add_argument('--tasks', nargs='*', default=None); a = ap.parse_args()
    md = f'{a.out}/tflite'; os.makedirs(md, exist_ok=True); index = []
    for f in sorted(glob.glob(f'{a.out}/results/*_s0.json')):
        J = json.load(open(f)); task = J['task']
        if a.tasks and task not in a.tasks: continue
        A = arch(TASKS[task][0], NCLS[task]); shape = SHAPE[task]
        cfgs = {'dense': {g: A['gsize'][g] for g in A['groups']}}
        for r in J['runs']:
            if r['method'] in METHODS: cfgs[f"{r['method']}@{r['budget']}"] = r['keeps']
        for name, keeps in cfgs.items():
            m = keras_model(A, keeps, shape)
            for int8 in ([False, True] if name == 'dense' else [True]):
                fn = f"{task}__{name.replace('+', 'P').replace('@', '__B')}__{'int8' if int8 else 'fp32'}.tflite"
                open(f'{md}/{fn}', 'wb').write(to_tflite(m, shape, int8))
                index.append(dict(file=fn, task=task, config=name, int8=int8, keeps=keeps, kb=os.path.getsize(f'{md}/{fn}') / 1024))
                print('exported', fn, f"{index[-1]['kb']:.1f} KB", flush=True)
    json.dump(index, open(f'{md}/index.json', 'w'), indent=1)
    here = os.path.dirname(os.path.abspath(__file__))
    with zipfile.ZipFile(f'{a.out}/phone_kit.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for p in glob.glob(f'{md}/*'): z.write(p, f'phone_kit/models/{os.path.basename(p)}')
        z.write(f'{here}/bench.sh', 'phone_kit/bench.sh')
    print('phone kit ->', f'{a.out}/phone_kit.zip')


if __name__ == '__main__':
    main()
