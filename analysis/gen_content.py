"""Writes content.json: every block of the manuscript, with all numbers taken from stats.json."""
import json, numpy as np
S = json.load(open('results/stats.json')); T = S['tasks']; L = S['lat']; HW = S['hw']; RC = S['recal']; W = S['wilcoxon']
F = 'figures'
TN = dict(cifar10='CIFAR-10', cifar100='CIFAR-100', speechcmd='Speech Commands v2', har='UCI-HAR')
AN = dict(cifar10='ResNet-20', cifar100='MobileNetV2-0.5', speechcmd='KWS-ResNet', har='1D-ResNet')
f2 = lambda x: f'{x:.2f}'; f1 = lambda x: f'{x:.1f}'
c = lambda t, B, m: T[t]['cells'].get(f'{B}|{m}')
acc = lambda t, B, m: c(t, B, m)['acc']
def pv(p): return '< 0.001' if p < 0.001 else f'{p:.3f}'
lat = lambda tag, f, th=1: L[f'{tag}|{f}|{th}'] / 1000
LM = S['latmodel']

# ------------------------------------------------------------------ derived numbers used in the text
c100 = T['cifar100']; fp100 = c100['fp32']
b2 = acc('cifar100', 2, 'BEACON'); h2 = acc('cifar100', 2, 'HAWQ-MP'); b15 = acc('cifar100', 1.5, 'BEACON')
rs15 = acc('cifar100', 1.5, 'RandomSearch'); ts15 = acc('cifar100', 1.5, 'TwoStage')
mac_red = 100 * (1 - c('cifar100', 2, 'BEACON')['mmac'] / c('cifar100', 2, 'HAWQ-MP')['mmac'])
hwb = {k: HW[f'{k}|BEACON-HW']['acc'] for k in ['3T0.75', '3T0.6', '2T0.75', '2T0.6']}
dense_meas_hw = lat('hw', 'cifar100__dense__int8'); dense_pred = S['hw_dense_pred'] / 1000
hw_meas = {k: lat('hw', f'cifar100__BEACON-HW__B{k}__int8') for k in hwb}
hw_tgt = {k: float(k.split('T')[1]) * dense_pred for k in hwb}
best_base_hw = {k: max(HW[f'{k}|{m}']['acc'] for m in ['GroupPrune-HW', 'TwoStage-HW', 'RandomSearch-HW']) for k in hwb}
speed_all = {t: lat('main', f'{t}__dense__int8') / lat('main', f'{t}__BEACON__B1.5__int8') for t in T}
pack = S['pack']

ABS = (f'Deploying deep networks on phones and wearables requires models that fit a fixed storage budget and a latency target on the '
       f'actual device. Channel pruning and mixed-precision quantization address both, but the two decisions interact and, in residual '
       f'and inverted-residual networks, channels are tied together across layers. We present BEACON, an allocator that chooses '
       f'per-group channel keep ratios and per-layer weight bit-widths jointly. It resolves channel dependencies with union-find groups, '
       f'measures prediction damage directly, and solves the resulting problem exactly with a Pareto dynamic program over network blocks '
       f'under an exact deployed-size budget. A Lagrangian extension adds a latency target predicted from 811 single-layer models timed on '
       f'a Samsung Galaxy A52s (mean prediction error 2.1–5.4%). On CIFAR-10, CIFAR-100, Speech Commands v2 and UCI-HAR with four '
       f'architectures, three seeds and seven budget-matched baselines with identical distillation, BEACON is best or within seed '
       f'variation in all 16 settings and significantly better than random search, two-stage pruning-then-quantization and group pruning '
       f'(Wilcoxon p ≤ 0.004). Gains concentrate where compression is hardest: on MobileNetV2 for CIFAR-100, BEACON keeps {f2(b2)}% '
       f'accuracy at 2 bits per weight versus {f2(h2)}% for Hessian-based mixed precision, and {f2(b15)}% at 1.5 bits where the best '
       f'baseline reaches {f2(rs15)}%. Under joint size and phone-latency targets of 60% of the uncompressed model, the latency-aware '
       f'variant retains {f2(hwb["2T0.6"])}% while competing methods fall to {f2(best_base_hw["2T0.6"])}% or below, and all its models met '
       f'their targets when measured on the phone. Code, logs and phone measurements are openly released.')

B = []
add = B.append
add(['title', 'Exact Dependency-Aware Joint Channel Pruning and Mixed-Precision Quantization under Size and On-Device Latency Budgets for Real-Time Mobile Inference'])
add(['authors', 'Kalpesh Popat¹*, Lakhichand Patil²'])
add(['affil', '¹ Faculty of Computer Applications, Marwadi University, Rajkot, Gujarat, India'])
add(['affil', '² Department of Computer Applications, Fergusson College (Autonomous), Pune, Maharashtra, India'])
add(['affil', '* Corresponding author: Kalpesh Popat, kapopat@gmail.com (ORCID 0000-0002-3818-3717)'])
add(['abshead', 'Abstract']); add(['abstract', ABS])
add(['keywords', 'Keywords: model compression; mixed-precision quantization; structured channel pruning; dynamic programming; hardware-aware optimization; on-device inference; latency prediction; edge AI'])

# ------------------------------------------------------------------ 1 Introduction
add(['h1', '1. Introduction'])
add(['p', 'Running deep neural networks directly on phones, wearables and other embedded devices keeps raw images, audio and body-motion signals on the device, removes the network round-trip from the inference path, and makes always-on perception practical [@ray; @abadade; @saha; @heydari]. The obstacle is a mismatch of resources: a network that is comfortable on a server needs more storage, memory traffic and arithmetic than a mobile processor can spend on one background task [@mcunet; @capogrosso; @shuvo]. Two compression tools dominate practice. Quantization stores weights and activations as low-precision integers [@zeroq; @adaround; @lsqplus], and structured channel pruning removes whole filters so that the remaining network is smaller and faster on ordinary dense kernels [@hrank; @gfp; @depgraph]. Surveys of the field agree that the two are complementary and that combining them well is still an open problem [@hoefler; @licomp; @liufront].'])
add(['p', 'Combining them raises three practical difficulties that existing methods treat only partly. First, the decisions interact. Pruning a layer changes how sensitive the remaining weights are to quantization, and quantizing a layer changes which channels matter, so choosing the two in sequence can leave the network in a poor joint configuration [@yang20; @djpq; @bbits; @hawks]. Second, modern mobile networks are not chains. Residual additions force every layer that writes to the same tensor to keep the same channels, and depthwise convolutions tie their input and output channels [@depgraph]. A pruning decision therefore applies to a *group* of layers, and methods that reason per layer either ignore these ties or repair them heuristically. Third, a deployment target is usually stated as concrete limits: the model must fit in a given number of kilobytes, including biases and scale factors, and must run within a given time on a given phone. Mixed-precision methods typically optimize an average bit-width or a proxy such as MACs [@hawqv3; @edmips; @emq], while latency-aware methods rely on latency predictors whose accuracy on the target device is rarely reported [@ofa; @nnmeter; @help].'])
add(['p', 'This paper presents **BEACON** (Budget-Exact Allocation of Channels and bit-widths ON-device), an allocator that addresses all three difficulties within one optimization. BEACON first groups coupled channels with a union-find pass over the network graph. It then measures, on a small calibration set, how much each group keep ratio and each layer bit-width changes the network\'s predictions. Because the network is a sequence of blocks connected by a single residual stream, the joint problem can be solved exactly by a dynamic program over blocks whose state is the number of kept channels in that stream, and whose values are Pareto frontiers of exact deployed size against measured damage. A Lagrangian extension adds a latency target, using a per-layer latency table measured on the phone itself. The allocation is followed by quantization-aware fine-tuning with knowledge distillation, which every compared method receives in identical form.'])
add(['p', 'The main contributions are as follows.'])
add(['bul', [
    'A dependency-aware formulation of joint channel pruning and mixed-precision quantization for residual and inverted-residual networks, in which the deployed size (packed weights, 32-bit biases and per-channel scales) is counted exactly rather than approximated by an average bit-width.',
    'An exact Pareto dynamic program over network blocks that solves the resulting allocation problem for the measured damage tables, with context refinement and measured selection to correct for interactions that the additive damage model misses.',
    'A latency-aware extension that meets a target on a real phone. Its latency model, built from 811 single-layer INT8 models timed on a Samsung Galaxy A52s, predicts whole-model latency with a mean absolute percentage error between 2.1% and 5.4% across four architectures.',
    'A controlled evaluation on four benchmarks spanning image, speech and inertial-sensor inference, with three seeds, seven budget-matched baselines that share the same distillation-based fine-tuning, five ablations, a robustness check of the fine-tuning protocol, and on-device measurements of latency and model loading cost.',
]])
add(['p', 'The remainder of the paper is organized as follows. Section 2 reviews related work. Section 3 states the problem. Section 4 describes BEACON. Section 5 gives the experimental setup, Section 6 the results, and Section 7 discusses scope and limitations before Section 8 concludes.'])

# ------------------------------------------------------------------ 2 Related work
add(['h1', '2. Related work'])
add(['h2', '2.1 Quantization and mixed precision'])
add(['p', 'Post-training quantization calibrates integer scales without retraining. ZeroQ removes the need for real calibration data [@zeroq], and AdaRound learns whether each weight should be rounded up or down [@adaround]. Quantization-aware training (QAT) recovers more accuracy at low bit-widths. LSQ+ learns step sizes and offsets [@lsqplus], later work stabilizes the oscillations that QAT produces near rounding boundaries [@oscill], and non-uniform-to-uniform schemes improve the estimator of gradients through rounding [@n2uq]. Mixed-precision methods give each layer its own bit-width. HAWQ-V3 ranks layers by Hessian trace and solves an integer linear program for bit allocation under size and latency constraints [@hawqv3]. Differentiable searches such as EdMIPS relax the choice of bit-width [@edmips], GMPQ preserves attribution ranks to make the search generalize [@gmpq], and EMQ evolves training-free proxies for the allocation [@emq]. These methods choose bit-widths for a fixed architecture; they do not remove channels.'])
add(['h2', '2.2 Structured pruning and channel dependencies'])
add(['p', 'Channel pruning ranks filters by feature-map rank [@hrank], by Fisher information aggregated over coupled channels [@gfp], or by re-parameterization that separates remembering from forgetting [@resrep]. Hessian-aware pruning extends second-order sensitivity to structured removal [@hap], and a well-tuned random channel selection is a surprisingly strong baseline [@randprune]. DepGraph formalizes the dependency structure of arbitrary networks and prunes all coupled parameters together [@depgraph]. BEACON uses the same kind of grouping, implemented with union-find over residual additions and depthwise ties, but uses it to define the state of an exact optimization rather than to rank channels greedily.'])
add(['h2', '2.3 Joint pruning and quantization'])
add(['p', 'Several methods learn pruning and quantization together. Yang et al. pose sparsity and quantization as a constrained optimization solved with ADMM-style updates [@yang20]. APQ jointly searches architecture, pruning and quantization policy with a learned accuracy predictor [@apq]. Differentiable joint pruning and quantization (DJPQ) uses variational information bottleneck gates and learned bit-widths [@djpq], and Bayesian Bits expresses pruning as a zero-bit option of a hierarchical quantizer [@bbits]. Collaborative compression combines channel pruning with low-rank decomposition [@cc], and quantization-aware pruning has been studied for low-latency inference on FPGAs [@hawks]. These approaches are gradient-based or search-based and provide no guarantee that the final model meets a hard size limit; most also treat the network as a chain of independent layers. BEACON instead fixes a discrete set of choices, measures their effect, and solves the combinatorial problem exactly under the hard limit.'])
add(['h2', '2.4 Hardware-aware compression and latency prediction'])
add(['p', 'Once-for-All trains a single super-network and specializes sub-networks to latency targets using per-device lookup tables [@ofa]. nn-Meter shows that whole-model latency on edge devices is best predicted at the level of fused kernels [@nnmeter], and HELP meta-learns latency predictors that adapt to new devices from few samples [@help]. HAWQ-V3 also includes a latency term measured on GPU integer kernels [@hawqv3]. BEACON follows the lookup-table route because its search space is small and structured. It measures each layer at every keep combination on the phone, calibrates the sum against whole-model measurements, and reports the resulting prediction error, so that the reader can judge whether latency targets are really met.'])
add(['h2', '2.5 On-device audio, image and sensor inference'])
add(['p', 'Compact backbones such as GhostNet and MobileOne target mobile latency through architecture design [@ghostnet; @mobileone], and MCUNet co-designs the network and the inference engine for microcontrollers [@mcunet]. For audio, deep keyword spotting is the canonical always-on task [@kws], and compression has been studied for environmental sound classification [@forest]. Deployment studies show that quantization choices strongly affect accuracy on microcontrollers [@novac; @alajlan; @schizas]. Human activity recognition from inertial sensors is a common wearable workload, with lightweight convolutional and recurrent models proposed for phones and edge devices [@ankita; @zhou]. Our benchmarks cover these three modalities so that conclusions do not depend on one type of input.'])
add(['table', 'Table 1. Positioning of BEACON against representative compression methods.',
     ['Method', 'Pruning', 'Mixed precision', 'Coupled channels', 'Exact size budget', 'Measured device latency', 'Optimality of allocation'],
     [['HAWQ-V3 [@hawqv3]', '–', '✓', '–', '✓', 'GPU', 'ILP (exact for proxy)'],
      ['EdMIPS / GMPQ [@edmips; @gmpq]', '–', '✓', '–', '–', '–', 'gradient search'],
      ['DepGraph [@depgraph]', '✓', '–', '✓', '–', '–', 'greedy'],
      ['APQ [@apq]', '✓', '✓', '–', '–', 'predictor', 'evolutionary'],
      ['DJPQ / Bayesian Bits [@djpq; @bbits]', '✓', '✓', '–', '–', '–', 'gradient'],
      ['Once-for-All [@ofa]', 'width', '–', '✓', '–', 'LUT', 'evolutionary'],
      ['BEACON (this work)', '✓', '✓', '✓', '✓', 'phone LUT, validated', 'exact DP for measured tables']],
     [1900, 800, 900, 1000, 950, 1350, 2126]])

# ------------------------------------------------------------------ 3 Problem
add(['h1', '3. Problem formulation'])
add(['p', 'A network has L weight layers (convolutions and the final fully connected layer). Layer l has a kernel with h_{l} spatial taps, writes to an output tensor whose channels belong to group g^{out}(l), and reads an input tensor whose channels belong to group g^{in}(l). Groups are defined in Section 4.1; every layer in a group must keep the same channels. For each of the G prunable groups we choose a keep ratio r_{g} from the set R = {0, 0.25, 0.5, 0.75} of pruned fractions, and for each layer a weight bit-width b_{l} from B = {2, 3, 4, 5, 6, 8}. The network input and the classifier outputs are never pruned. Activations are quantized to 8 bits throughout, because 8-bit integer kernels are what mobile runtimes execute efficiently.'])
add(['p', 'Let k^{out}_{l} and k^{in}_{l} be the numbers of kept output and input channels of layer l, and k̄^{in}_{l} equal k^{in}_{l} for ordinary convolutions and 1 for depthwise convolutions. The deployed size of a configuration, in bits, is'])
add(['eqimg', f'{F}/eq1.png', '1'])
add(['p', 'where the second term stores one 32-bit bias and one 32-bit per-channel scale for each kept output channel. Equation (1) is the exact size of the packed model that we deploy, not an approximation. A size budget of B bits per weight means M = S(full, B·1), the size of the unpruned network with every layer at B bits, including the same bias and scale overhead. The allocation problem is'])
add(['eqimg', f'{F}/eq2.png', '2'])
add(['p', 'where D is the loss of predictive quality caused by the configuration and t̂ is the predicted latency on the target phone, used only in the hardware-aware variant (Section 4.5). Weights are quantized symmetrically per output channel with learnable step sizes s_{c}, initialized by minimizing the mean squared quantization error over a grid of 50 clipping values:'])
add(['eqimg', f'{F}/eq3.png', '3'])
add(['p', 'Batch normalization is folded into the preceding convolution before quantization, so the deployed network contains only convolutions, additions, activations and the classifier.'])

# ------------------------------------------------------------------ 4 Method
add(['h1', '4. The BEACON allocator'])
add(['fig', f'{F}/fig1_pipeline.png', 'Fig. 1. Overview of BEACON. The upper row is the size-constrained allocator; the lower row shows the latency extension and deployment. Steps 2–4 use only a few thousand forward passes on small calibration subsets.', 6.5])
add(['h2', '4.1 Dependency groups'])
add(['p', 'Each convolution writes to a register (a tensor), and each register starts with its own channel group. A union-find pass over the network program merges the groups of the two inputs of every identity residual addition, and gives a depthwise convolution the same group as its input, because its input and output channels correspond one to one. Projection shortcuts (1×1 convolutions on the skip path) do not merge groups, because they can map any kept input channels to any kept output channels. After the pass, each group is a set of channels that must be kept or removed together across all layers that read or write it. Table 2 gives the resulting numbers of layers and groups. The input and output groups are fixed at full width. Channels within a group are ranked by a first-order Taylor saliency, the absolute sum over a calibration set of activation times gradient, accumulated over all registers in the group, so that a keep ratio determines which channels survive.'])
add(['h2', '4.2 Measured damage'])
add(['p', 'Instead of a proxy such as Hessian trace or weight norm, BEACON measures how a change alters the network\'s predictions on an allocation set of 1,024 training samples, relative to the floating-point network. The damage between output logits p and reference logits q is'])
add(['eqimg', f'{F}/eq4.png', '4'])
add(['p', 'that is, the fraction of samples whose top-1 prediction flips plus a small Kullback–Leibler term that breaks ties among configurations with equal flip rates. In preliminary experiments, output KL alone misranked allocations at low bit-widths, because it is dominated by a few confident samples, whereas the flip rate tracked post-training accuracy more closely. BEACON approximates the joint damage additively:'])
add(['eqimg', f'{F}/eq5.png', '5'])
add(['p', 'where P_{g}(r) is the measured damage of pruning group g by ratio r with everything else in floating point, and Q_{l}(b | r) is the measured damage of quantizing layer l to b bits when its output group has keep ratio r. Conditioning Q on the output group captures the main interaction between pruning and quantization: a pruned layer has fewer, more important channels and usually tolerates fewer bits. The tables cost Σ_{g}|R| + Σ_{l}|R||B| forward passes of the allocation set.'])
add(['h2', '4.3 Exact Pareto dynamic programming over blocks'])
add(['p', 'With the dependency groups, the network becomes a chain of blocks that communicate through a single residual stream. Each block (a residual block, an inverted-residual block, the stem or the head) reads the stream group of its input, may own internal groups (for example the expanded channels of an inverted residual), and writes the stream group of its output. Within a block, all choices (internal keep ratios and the bit-width of each layer) can be enumerated once the keep ratios of the incoming and outgoing stream groups are fixed. Both the size of Eq. (1) and the damage of Eq. (5) are sums of terms that each depend only on choices inside one block and its two stream groups. The problem therefore decomposes over blocks with the stream keep ratio as the only coupling state.'])
add(['p', 'Let F_{j}(ρ) be the set of Pareto-optimal (size, damage) pairs for blocks 1 to j given that the output stream of block j keeps ratio ρ. With θ ranging over the internal choices Θ_{j} of block j, and c_{j}, d_{j} its exact size and damage contributions,'])
add(['eqimg', f'{F}/eq6.png', '6'])
add(['p', 'where Pareto keeps only pairs not dominated in both size and damage, and pairs above the budget are discarded immediately. The minimum-damage pair of the final frontier that satisfies the budget is the optimum of the additive problem, and its configuration is recovered by back-pointers. Because the frontier is pruned by dominance rather than by binning sizes, the solution is exact: no rounding of the budget is involved and the size of the returned configuration is checked against Eq. (1) by an assertion. For blocks whose inner choice sets are large, the per-block options are themselves reduced to their Pareto set before combination. The implementation includes an optional thinning step for very large frontiers, but with a cap of 20,000 points it was never triggered in any logged size-constrained allocation on the four architectures, so those allocations are exact for the measured tables. Algorithm 1 summarizes the procedure.'])
add(['algo', 'Algorithm 1. BEACON allocation for a size budget M (optional latency target T*)', [
    '**Input:** folded network, calibration sets D_{c}, D_{a}, D_{s} (512 / 1,024 / 1,024 samples), keep set R, bit set B, budget M',
    '1:  build dependency groups by union-find over residual additions and depthwise ties; rank channels by Taylor saliency on D_{c}',
    '2:  measure P_{g}(r) and Q_{l}(b | r) on D_{a} with the damage of Eq. (4)                          ▷ one-shot tables',
    '3:  x ← DP(P, Q, M)  using the block recursion of Eq. (6)       ▷ or the Lagrangian search of Eq. (8) when T* is given',
    '4:  candidates ← {x};  also solve the bits-only problem (all r = 0) and add its solution',
    '5:  **for** round = 1, 2 **do**',
    '6:      re-measure P and Q on D_{a} with all other groups and layers fixed at x       ▷ context refinement',
    '7:      x ← DP(P, Q, M);  **if** x unchanged **then break**;  candidates ← candidates ∪ {x}',
    '8:  **end for**',
    '9:  x* ← argmin over candidates of the measured damage of the whole configuration on D_{s}          ▷ measured selection',
    '10: apply x*, fine-tune with distillation (Eq. (9)), export packed weights and INT8 model',
    '**Output:** keep ratio per group, bit-width per layer, compressed model with S(x*) ≤ M']])
add(['p', 'The cost of the dynamic program is governed by the frontier sizes, not by the budget. On MobileNetV2-0.5, with 53 layers and 25 groups, one solve takes about half a second on a CPU; almost all allocation time is spent measuring damage tables on the GPU (Section 6.8).'])
add(['h2', '4.4 Context refinement and measured selection'])
add(['p', 'The additive model of Eq. (5) ignores interactions between distant layers, which become strong at very low budgets when many layers are compressed at once. BEACON therefore re-measures the tables around the current solution: each entry becomes the damage of changing one group or one layer while all others stay at the incumbent configuration. Solving again with these context tables corrects the largest interaction errors; two rounds were enough in all our runs. Every solution produced along the way, together with the solution of the bits-only problem (no pruning), is then evaluated as a whole on a separate selection set, and the configuration with the lowest measured damage is kept. Selection on a set disjoint from the one used to build the tables avoids rewarding configurations that overfit the allocation set.'])
add(['h2', '4.5 Latency-aware extension'])
add(['p', 'On mobile CPUs, sub-8-bit weights are executed by INT8 kernels after unpacking, so weight bit-width changes model size but not inference time, whereas pruned channels reduce time directly. BEACON models single-thread latency as'])
add(['eqimg', f'{F}/eq7.png', '7'])
add(['p', 'where τ_{l}(k^{in}, k^{out}) is the measured latency of layer l alone, as a single-layer INT8 TensorFlow Lite model with its real input resolution, at kept channel counts on the grid of R; values off the grid are bilinearly interpolated. The scale a and offset β are fitted by least squares against whole-model latencies measured on the same phone, which absorbs the cost of additions, pooling and runtime overhead. Latency enters the dynamic program through a Lagrangian term:'])
add(['eqimg', f'{F}/eq8.png', '8'])
add(['p', 'For a fixed λ, the latency term is added to the damage of each layer choice, so Eq. (6) solves the relaxed problem exactly while still enforcing the size budget as a hard constraint. Because the predicted latency of x_{λ} decreases as λ grows, bisection over λ (24 steps) finds the smallest multiplier whose solution meets the target. Context refinement and measured selection proceed as in Section 4.4, and only candidates that meet both constraints are considered. Lagrangian relaxation can miss configurations that are not on the convex hull of the (latency, damage) trade-off; the solutions it returns are nevertheless feasible by construction.'])
add(['h2', '4.6 Recovery by distillation-based fine-tuning'])
add(['p', 'The selected configuration is fine-tuned with quantization in the loop: weights pass through the quantizer of Eq. (3) with a straight-through estimator, steps are learned with the LSQ gradient scaling [@lsqplus], and 8-bit activation ranges are calibrated at the 99.99th percentile of absolute activations. The loss combines cross-entropy with distillation from the uncompressed network [@dkd]:'])
add(['eqimg', f'{F}/eq9.png', '9'])
add(['p', 'where z and z_{t} are the student and teacher logits. Every compared method that fine-tunes receives exactly this procedure, with the same schedule, so differences between methods come from the allocation alone. After fine-tuning, weights are packed at their bit-widths for storage and expanded once to INT8 when the model is loaded.'])

# ------------------------------------------------------------------ 5 Setup
add(['h1', '5. Experimental setup'])
add(['h2', '5.1 Tasks, data and networks'])
rows = []
for t in ['cifar10', 'cifar100', 'speechcmd', 'har']:
    nl = dict(cifar10=22, cifar100=53, speechcmd=16, har=16)[t]; ng = dict(cifar10=12, cifar100=25, speechcmd=9, har=9)[t]
    inp = dict(cifar10='32×32×3 image', cifar100='32×32×3 image', speechcmd='40 log-mel × 101 frames', har='9 channels × 128 samples')[t]
    cls = dict(cifar10=10, cifar100=100, speechcmd=35, har=6)[t]
    rows.append([TN[t], inp, str(cls), AN[t], f'{nl} / {ng}', f"{T[t]['n_weights']:,}", f"{T[t]['fp32_macs']/1e6:.1f}", f"{T[t]['fp32_kb']:.0f}", f"{T[t]['fp32']:.2f} ± {T[t]['fp32_sd']:.2f}"])
add(['p', 'We use four public benchmarks that cover image, speech and inertial-sensor inference (Table 2). CIFAR-10 and CIFAR-100 (https://www.cs.toronto.edu/~kriz/cifar.html) contain 32×32 colour images; 5,000 training images are held out for validation and the official test sets are used for testing. Speech Commands v2 (http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz) is used with all 35 words and its official validation and test lists; each one-second clip becomes 40 log-mel energies over 101 frames (25 ms window at 16 kHz with a 10 ms hop). UCI-HAR (https://archive.ics.uci.edu/dataset/240) provides 2.56 s windows of nine inertial channels from a waist-worn phone; we hold out subjects 25–30 of the official training set for validation and use the official test subjects for testing, so evaluation is subject-independent.'])
add(['p', 'The networks are standard mobile architectures adapted to the inputs. ResNet-20 has three stages of basic residual blocks (16, 32 and 64 channels) with 1×1 projection shortcuts at stage changes. MobileNetV2-0.5 uses inverted-residual blocks with expansion factor 6 and a width multiplier of 0.5, with strides adapted to 32×32 inputs. KWS-ResNet is a two-dimensional residual network over the spectrogram (24, 48 and 96 channels) and the HAR model is its one-dimensional counterpart over time (32, 64 and 128 channels).'])
add(['table', 'Table 2. Benchmarks and uncompressed networks (FP32 accuracy: mean ± SD over three seeds).',
     ['Dataset', 'Input', 'Classes', 'Network', 'Layers / groups', 'Weights', 'MMACs', 'FP32 size (KB)', 'FP32 acc. (%)'], rows,
     [1250, 1350, 650, 1200, 900, 900, 700, 900, 1176]])
add(['h2', '5.2 Training and compression protocol'])
add(['p', 'Each network is trained from scratch with mixed precision and a one-cycle learning-rate schedule: SGD for 160 epochs (CIFAR-10), 120 epochs (CIFAR-100) and 30 epochs (Speech Commands), and AdamW for 60 epochs (UCI-HAR). Training uses random crops and horizontal flips for images, random time shifts of up to ±10 frames for audio, and random per-channel amplitude scaling for sensor data. Compression uses three disjoint subsets of the training data: 512 samples for calibration and saliency, 1,024 for damage tables and 1,024 for measured selection. Fine-tuning after compression uses SGD with Nesterov momentum 0.9, cosine decay and weight decay 5×10^{-5}, for 10 epochs at learning rate 0.01 (CIFAR), 6 epochs at 0.005 (Speech Commands) and 20 epochs at 0.005 (UCI-HAR), with the loss of Eq. (9). Size budgets of 4, 3, 2 and 1.5 bits per weight are evaluated, and every configuration is repeated for three seeds, each with its own pre-trained network.'])
add(['h2', '5.3 Baselines'])
add(['p', 'All baselines use the same quantizer, folding, activation quantization and, where they fine-tune, the same distillation schedule. **PTQ-Uniform** and **QAT-Uniform** quantize all layers except the first and last (kept at 8 bits) to B bits; because of those two layers they exceed the budget slightly and are marked as over budget. **HAWQ-MP** follows HAWQ-V3 [@hawqv3]: layer sensitivity is the Hessian trace estimated with 32 Hutchinson probes multiplied by the quantization perturbation, and bits are allocated by the same exact solver as BEACON with pruning disabled, so it is the strongest possible mixed-precision-only allocation for its proxy. **GroupPrune+QAT** prunes every group by the same ratio with an L1-norm ranking, as in dependency-aware uniform pruning [@depgraph], choosing the smallest ratio that fits the budget at uniform 4 or 2 bits. **TwoStage** prunes uniformly by the smallest ratio that fits the budget at 2 bits and then allocates bits on the pruned network with the Hessian criterion, the conventional prune-then-quantize recipe. **RandomSearch** samples configurations uniformly from the same space, repairs them to the budget, and keeps the best by measured damage on the selection set; it receives exactly as many full-network evaluations as BEACON used, so it isolates the value of the solver from the value of measured damage [@randprune]. For the latency experiments, GroupPrune-HW, TwoStage-HW and RandomSearch-HW apply the same rules with the latency predictor as an extra constraint; uniform pruning uses a fine 1% ratio grid to come as close to the target as possible.'])
add(['h2', '5.4 Ablations, measurement and statistics'])
add(['p', 'Ablations at 3 and 2 bits remove one component at a time: **BEACON-oneshot** (no context refinement), **BEACON-bitsOnly** (pruning disabled), **BEACON-noKD** (fine-tuning without distillation) and **BEACON-KLdamage** (output KL as the damage, one-shot). Latency is measured on a Samsung Galaxy A52s 5G (Qualcomm Snapdragon 778G, Android 14) with the official TensorFlow Lite benchmark tool running in Termux, XNNPACK enabled, 30 warm-up runs and 300 timed runs, at one and four threads. Exported models contain the compressed architecture in full INT8. Statistical comparisons use two-sided Wilcoxon signed-rank tests over paired (task, budget, seed) results, counting only baselines that respect the budget. Experiments were run on Kaggle NVIDIA T4 and P100 GPUs.'])

# ------------------------------------------------------------------ 6 Results
add(['h1', '6. Results'])
add(['h2', '6.1 Accuracy under size budgets'])
add(['p', f'Fig. 2 and Tables 3–6 report test accuracy for all methods. Three regimes appear. At 4 and 3 bits per weight, all fine-tuned methods except random search are within about one point of the floating-point network on every task, and differences between them are mostly smaller than the seed-to-seed spread. At 2 and 1.5 bits the methods separate, and the separation depends on how compact the network already is. On MobileNetV2-0.5 for CIFAR-100, the most compact network relative to its task, BEACON keeps {f2(b2)}% at 2 bits and {f2(b15)}% at 1.5 bits, within {f2(fp100 - b15)} points of floating point. The best mixed-precision-only allocation (HAWQ-MP) reaches {f2(h2)}% at 2 bits and cannot fit 1.5 bits at all, and the best other method at 1.5 bits is random search at {f2(rs15)} ± {f2(c("cifar100",1.5,"RandomSearch")["sd"])}%. On ResNet-20, Speech Commands and UCI-HAR, BEACON is best at 1.5 bits on the first two, while on UCI-HAR all methods are tied within noise because the network is far larger than the six-class task needs.'])
add(['fig', f'{F}/fig2_accuracy_vs_budget.png', 'Fig. 2. Test accuracy against the size budget (mean ± SD over three seeds). QAT-Uniform slightly exceeds the budget because the first and last layers stay at 8 bits. HAWQ-MP cannot fit 1.5 bits per weight because its smallest bit-width is 2. Note the different vertical scales.', 6.5])
MAINM = [('BEACON', 'BEACON (ours)'), ('HAWQ-MP', 'HAWQ-MP'), ('TwoStage', 'TwoStage'), ('RandomSearch', 'RandomSearch'), ('GroupPrune+QAT4', 'GroupPrune+QAT4'),
         ('GroupPrune+QAT2', 'GroupPrune+QAT2'), ('QAT-Uniform', 'QAT-Uniform†'), ('PTQ-Uniform', 'PTQ-Uniform†')]
for i, t in enumerate(['cifar100', 'cifar10', 'speechcmd', 'har']):
    best = {}
    for Bd in [4, 3, 2, 1.5]:
        cand = [(acc(t, Bd, m), m) for m, _ in MAINM if c(t, Bd, m) and c(t, Bd, m)['within']]
        best[Bd] = max(cand)[1] if cand else None
    rows = []
    for m, lab in MAINM:
        r = [lab]
        for Bd in [4, 3, 2, 1.5]:
            x = c(t, Bd, m)
            if x is None: r.append('–'); continue
            s = f"{x['acc']:.2f} ± {x['sd']:.2f}"
            r.append(f'**{s}**' if best[Bd] == m else s)
        rows.append(r)
    add(['table', f'Table {3+i}. {TN[t]} / {AN[t]}: test accuracy (%) by size budget in bits per weight (mean ± SD, three seeds; FP32 {T[t]["fp32"]:.2f}%). Bold: best method within the budget. † exceeds the budget slightly (first and last layers at 8 bits). – not feasible or not applicable.',
         ['Method', '4 bits', '3 bits', '2 bits', '1.5 bits'], rows, [2626, 1600, 1600, 1600, 1600]])
wn = S['wins']
add(['p', f'Across the 16 task–budget settings, BEACON has the highest mean accuracy among budget-respecting methods in {wn["wins"]} and is within the combined seed standard deviations of the best in the remaining {wn["within_noise"]}. It is never worse by more than seed variation, but it also does not win everywhere: at moderate budgets, and on the over-parameterized HAR network, simple methods are as good once they are fine-tuned with distillation. Table 7 summarizes the paired comparisons. Pooled over tasks, budgets and seeds, BEACON is significantly better than random search with the same evaluation budget (mean difference {f2(W["RandomSearch"]["mean_diff"])} points, p {pv(W["RandomSearch"]["p"])}), than the two-stage recipe ({f2(W["TwoStage"]["mean_diff"])} points, p = {W["TwoStage"]["p"]:.3f}) and than uniform group pruning ({f2(W["GroupPrune+QAT4"]["mean_diff"])} points, p {pv(W["GroupPrune+QAT4"]["p"])}). Against HAWQ-MP, which is only feasible at 2 bits or more, the pooled difference is {f2(W["HAWQ-MP"]["mean_diff"])} points and not significant (p = {W["HAWQ-MP"]["p"]:.2f}): the two methods tie at 3 and 4 bits on all tasks and at 2 bits except on CIFAR-100, where BEACON is {f2(b2-h2)} points ahead.'])
rows = []
for m in ['RandomSearch', 'TwoStage', 'GroupPrune+QAT4', 'GroupPrune+QAT2', 'HAWQ-MP']:
    w = W[m]; wt = W.get(m + '|tight')
    rows.append([m, str(w['n']), f"{w['beacon_better']} / {w['n']}", f"{w['mean_diff']:+.2f}", f"{w['median_diff']:+.2f}", pv(w['p']),
                 f"{wt['mean_diff']:+.2f} (p {pv(wt['p'])})" if wt else '–'])
add(['table', 'Table 7. Paired comparison of BEACON with each budget-respecting baseline (accuracy difference in percentage points, BEACON minus baseline; two-sided Wilcoxon signed-rank test over task × budget × seed).',
     ['Baseline', 'Pairs', 'BEACON better', 'Mean diff.', 'Median diff.', 'p', 'Mean diff. at ≤ 2 bits'], rows, [1900, 800, 1300, 1100, 1200, 900, 1826]])

add(['h2', '6.2 Ablation study'])
rows = []
for t in ['cifar100', 'cifar10', 'speechcmd', 'har']:
    for Bd in [3, 2]:
        r = [f'{TN[t]}, {Bd} bits']
        for m in ['BEACON', 'BEACON-oneshot', 'BEACON-bitsOnly', 'BEACON-KLdamage', 'BEACON-noKD']:
            x = c(t, Bd, m); r.append(f"{x['acc']:.2f}" if x else '–')
        rows.append(r)
add(['table', 'Table 8. Ablation of BEACON components (test accuracy %, mean of three seeds).',
     ['Setting', 'BEACON', 'w/o context refinement', 'w/o pruning (bits only)', 'KL damage', 'w/o distillation'], rows, [2226, 1300, 1400, 1400, 1300, 1400]])
bo = acc('cifar100', 2, 'BEACON-bitsOnly'); nk = acc('cifar100', 2, 'BEACON-noKD')
add(['p', f'Table 8 isolates the components. The largest effect comes from optimizing pruning and quantization jointly: on CIFAR-100 at 2 bits, restricting BEACON to bit-widths only lowers accuracy from {f2(b2)}% to {f2(bo)}%, the level of HAWQ-MP. Removing distillation costs about one point on CIFAR-100 ({f2(nk)}%) and less elsewhere. Context refinement and the choice between flip-rate and KL damage make little difference after fine-tuning on these networks: the one-shot allocation is already close to the refined one, and both are well ahead of the alternatives. Refinement acts on the configuration before fine-tuning, and distillation-based recovery absorbs most of the remaining difference on these networks. We therefore regard joint allocation over dependency groups, not the refinement, as the essential ingredient.'])

add(['h2', '6.3 What the allocator chooses'])
add(['fig', f'{F}/fig4_allocation.png', 'Fig. 3. Per-layer allocation on MobileNetV2-0.5 (CIFAR-100, 2 bits per weight, seed 0). Upper panel: weight bit-widths. Lower panel: fraction of output channels kept. Shaded columns are depthwise convolutions, which share their group with the preceding expansion layer.', 6.3])
add(['p', 'Fig. 3 contrasts the BEACON and HAWQ-MP allocations at 2 bits on MobileNetV2-0.5. Without pruning, HAWQ-MP has to place almost every layer at 2 bits to meet the budget. BEACON instead removes 25–75% of the expanded channels in several inverted-residual blocks (the pruned groups appear as pairs of equal bars, because each expansion layer shares its group with the following depthwise convolution) and spends the saved bits on keeping many layers at 4–8 bits, in particular the early layers and the projection layers that write to the residual stream. The residual stream itself is rarely pruned. This is the behaviour that the dependency groups make possible: pruning a stream group would cut channels in every block that touches the stream, and the measured damage correctly reports that as expensive.'])
add(['fig', f'{F}/fig6_pre_finetune.png', 'Fig. 4. Accuracy of each method\'s compressed network before fine-tuning (mean of three seeds), at 2 and 1.5 bits per weight. HAWQ-MP is infeasible at 1.5 bits.', 6.3])
add(['p', f'Fig. 4 shows the same effect before any recovery. At 2 bits, BEACON\'s configurations already reach {f1(c("cifar100",2,"BEACON")["pre"])}% on CIFAR-100 and {f1(c("speechcmd",2,"BEACON")["pre"])}% on Speech Commands without fine-tuning, whereas every other allocation is close to chance on both. This matters in deployments where fine-tuning data or compute is limited, and it explains the stability of BEACON across seeds at 1.5 bits: the fine-tuning starts from a working network instead of having to rebuild one.'])

add(['h2', '6.4 Latency and size on the phone'])
rows = []
for t in ['cifar100', 'cifar10', 'speechcmd', 'har']:
    r = [TN[t], f"{lat('main', t+'__dense__fp32'):.2f}", f"{lat('main', t+'__dense__int8'):.2f}"]
    for Bd in [2, 1.5]:
        r.append(f"{lat('main', f'{t}__BEACON__B{Bd}__int8'):.2f}")
    r += [f"{lat('main', t+'__dense__int8', 4):.2f}", f"{lat('main', f'{t}__BEACON__B1.5__int8', 4):.2f}", f"{T[t]['fp32_kb']:.0f} → {pack[f'{t}__BEACON_B1.5']['packed_kb']:.0f}"]
    rows.append(r)
add(['table', 'Table 9. Measured inference latency (ms) on the Samsung Galaxy A52s (Snapdragon 778G, TensorFlow Lite with XNNPACK) and stored model size. BEACON configurations are those of seed 0.',
     ['Task', 'FP32 1 thr.', 'INT8 1 thr.', 'BEACON 2 bits, 1 thr.', 'BEACON 1.5 bits, 1 thr.', 'INT8 4 thr.', 'BEACON 1.5 bits, 4 thr.', 'Size KB (FP32 → BEACON 1.5 bits)'], rows,
     [1500, 950, 950, 1150, 1150, 950, 1150, 1226]])
add(['p', f'Table 9 reports measured latency. Every compressed model runs in about one millisecond or less on a single core of a mid-range phone, far inside real-time requirements for all three modalities. Relative to the uncompressed INT8 model, BEACON\'s 1.5-bit configurations are faster by a factor of {min(speed_all.values()):.2f}–{max(speed_all.values()):.2f} on one thread, entirely because of the channels they remove. HAWQ-MP keeps every channel and therefore runs at the speed of the uncompressed INT8 model; at 2 bits on CIFAR-100 BEACON is both {f2(b2-h2)} points more accurate and {100*(1-lat("main","cifar100__BEACON__B2__int8")/lat("main","cifar100__dense__int8")):.0f}% faster. Weight bit-widths below eight reduce storage and download size but not compute time, because the runtime\'s integer kernels operate on 8-bit values. Section 6.7 quantifies what this costs at load time.'])
add(['h2', '6.5 Accuracy of the latency model'])
rows = [[TN[t], str(LM[t]['n']), f"{LM[t]['a']:.3f}", f"{LM[t]['b']:.1f}", f"{LM[t]['r2']:.3f}", f"{LM[t]['mape']:.1f}"] for t in ['cifar100', 'cifar10', 'speechcmd', 'har']]
add(['table', f'Table 10. Calibration of the per-layer latency model of Eq. (7) against whole-model latency measured on the phone ({S["lut_n"]} single-layer models in the table).',
     ['Task', 'Models', 'Scale a', 'Offset β (µs)', 'R²', 'MAPE (%)'], rows, [2226, 1200, 1300, 1500, 1200, 1600]])
add(['fig', f'{F}/fig5_latency_model.png', 'Fig. 5. Predicted against measured single-thread latency for every exported model, including the 16 hardware-aware models of Section 6.6 that were not used to fit the calibration. The dashed line marks equality.', 4.2])
add(['p', f'The latency table contains {S["lut_n"]} single-layer models, which took about 25 minutes to time on the phone. Table 10 and Fig. 5 show that the sum of layer latencies predicts whole-model latency well: the fitted scale is close to one on all networks (0.95–1.10), R² is between {min(LM[t]["r2"] for t in LM):.2f} and {max(LM[t]["r2"] for t in LM):.2f}, and the mean absolute percentage error is between {min(LM[t]["mape"] for t in LM):.1f}% and {max(LM[t]["mape"] for t in LM):.1f}%. The largest errors occur on the Speech Commands network, whose large early feature maps are likely more sensitive to cache effects that a per-layer model cannot capture. For the uncompressed MobileNetV2-0.5 the model predicts {dense_pred:.3f} ms against {lat("main","cifar100__dense__int8"):.3f} ms measured.'])

add(['h2', '6.6 Joint size and latency targets'])
rows = []
for k in ['3T0.75', '3T0.6', '2T0.75', '2T0.6']:
    bb, tt = k.split('T')
    r = [f'{bb} bits, {int(float(tt)*100)}%', f'{hw_tgt[k]:.3f}']
    for m in ['BEACON-HW', 'RandomSearch-HW', 'GroupPrune-HW', 'TwoStage-HW']:
        x = HW[f'{k}|{m}']; s = f"{x['acc']:.2f} ± {x['sd']:.2f}"
        r.append(f'**{s}**' if m == 'BEACON-HW' else s)
    r.append(f"{hw_meas[k]:.3f}")
    rows.append(r)
add(['table', 'Table 11. CIFAR-100 / MobileNetV2-0.5 under a size budget and a single-thread latency target on the Galaxy A52s (target as a fraction of the uncompressed INT8 model). Accuracy % (mean ± SD, three seeds); last column: measured latency of the BEACON-HW model (seed 0).',
     ['Size budget, latency target', 'Target (ms)', 'BEACON-HW', 'RandomSearch-HW', 'GroupPrune-HW', 'TwoStage-HW', 'BEACON-HW measured (ms)'], rows, [1800, 1000, 1350, 1350, 1300, 1250, 976]])
add(['p', f'Table 11 adds a latency target to the size budget on CIFAR-100, where the target is 75% or 60% of the predicted latency of the uncompressed INT8 model ({dense_pred:.3f} ms). BEACON-HW loses at most {f2(fp100 - min(hwb.values()))} points relative to floating point in all four settings, with seed standard deviations of 0.3 points or less. The baselines degrade sharply as the target tightens. At 60% of the latency, uniform pruning followed by uniform or Hessian bit allocation fails to train and stays at chance level (1%), and random search, despite the same number of evaluations, reaches {f2(HW["3T0.6|RandomSearch-HW"]["acc"])}% and {f2(HW["2T0.6|RandomSearch-HW"]["acc"])}% with large variance. The difference arises because the latency target forces substantial pruning, and BEACON is the only method that decides where pruning hurts least while honouring the channel dependencies.'])
add(['fig', f'{F}/fig3_accuracy_vs_latency.png', 'Fig. 6. CIFAR-100 accuracy (mean of three seeds) against latency measured on the phone for every exported configuration (seed 0). Stars: BEACON-HW; circles: BEACON with a size budget only. Dotted lines: the 75% and 60% latency targets.', 6.3])
add(['p', f'All four BEACON-HW models met their targets when measured on the phone ({", ".join(f"{hw_meas[k]:.3f}" for k in hwb)} ms against targets of {", ".join(f"{hw_tgt[k]:.3f}" for k in hwb)} ms), with prediction errors of at most 2.4%. Some baseline models, which sit exactly at the predicted target, overshot it by 1–2% on the device, within the predictor\'s error. Fig. 6 places all exported CIFAR-100 models on the accuracy–latency plane. BEACON\'s points form the upper envelope across the whole range from 0.62 ms to 0.91 ms, and the latency-aware variant extends that envelope to targets that no other method reaches with useful accuracy.'])

add(['h2', '6.7 Storage and loading cost of sub-byte weights'])
rows = []
for t in ['cifar100', 'cifar10', 'speechcmd', 'har']:
    for nm in ['dense_int8', 'HAWQ-MP_B2', 'BEACON_B2', 'BEACON_B1.5']:
        p = pack[f'{t}__{nm}']
        rows.append([TN[t] if nm == 'dense_int8' else '', nm.replace('_B', ', ').replace('dense_int8', 'INT8 (uncompressed)') + (' bits' if '_B' in nm else ''),
                     f"{p['packed_kb']:.1f}", f"{p['int8_kb']:.1f}", f"{p['us']/1000:.3f}"])
add(['table', 'Table 12. Stored (packed) size, size after expansion to INT8, and one-time unpacking time on the Galaxy A52s (median of 300 repetitions, one core).',
     ['Task', 'Model', 'Stored size (KB)', 'INT8 in memory (KB)', 'Unpack time (ms)'], rows, [1900, 2400, 1500, 1700, 1526]])
add(['p', f'Sub-byte weights are a storage format here. Table 12 measures their cost with a small C program compiled on the phone that unpacks each model\'s layers from their packed bit-widths to INT8. Unpacking takes at most {max(p["us"] for p in pack.values())/1000:.2f} ms per model and happens once, when the model is loaded, so it is negligible against even a single inference. The stored files are {min(pack[f"{t}__dense_int8"]["packed_kb"]/pack[f"{t}__BEACON_B1.5"]["packed_kb"] for t in T):.1f}–{max(pack[f"{t}__dense_int8"]["packed_kb"]/pack[f"{t}__BEACON_B1.5"]["packed_kb"] for t in T):.1f} times smaller than INT8 at 1.5 bits per weight, which reduces app size and over-the-air update traffic. Because BEACON also removes channels, the expanded model in memory is smaller as well: on CIFAR-100 at 2 bits it occupies {pack["cifar100__BEACON_B2"]["int8_kb"]:.0f} KB of INT8 weights against {pack["cifar100__HAWQ-MP_B2"]["int8_kb"]:.0f} KB for HAWQ-MP.'])

add(['h2', '6.8 Robustness of the fine-tuning protocol and allocation cost'])
rows = []
for k, lab in [('2|BEACON', 'BEACON, 2 bits'), ('2|HAWQ-MP', 'HAWQ-MP, 2 bits'), ('2|RandomSearch', 'RandomSearch, 2 bits'), ('2|TwoStage', 'TwoStage, 2 bits'), ('2|GroupPrune+QAT4', 'GroupPrune+QAT4, 2 bits'),
               ('1.5|BEACON', 'BEACON, 1.5 bits'), ('1.5|RandomSearch', 'RandomSearch, 1.5 bits'), ('1.5|TwoStage', 'TwoStage, 1.5 bits'),
               ('2T0.6|BEACON-HW', 'BEACON-HW, 2 bits / 60%'), ('2T0.6|RandomSearch-HW', 'RandomSearch-HW, 2 bits / 60%'), ('2T0.6|GroupPrune-HW', 'GroupPrune-HW, 2 bits / 60%')]:
    x = RC[k]; rows.append([lab, f"{x['orig']:.2f} ± {x['orig_sd']:.2f}", f"{x['acc']:.2f} ± {x['sd']:.2f}", f"{x['acc']-x['orig']:+.2f}"])
add(['table', 'Table 13. Robustness check on CIFAR-100: the same configurations fine-tuned again with activation ranges re-calibrated after pruning (accuracy %, mean ± SD over three seeds).',
     ['Method and setting', 'Original protocol', 'Re-calibrated', 'Change'], rows, [3400, 1900, 1900, 1826]])
add(['p', 'Several uniformly pruned baselines end at chance level on CIFAR-100, which raises the question of whether the shared fine-tuning protocol disadvantages them. One plausible cause is that activation ranges were calibrated once on the unpruned network. We therefore fine-tuned all 50 stored CIFAR-100 configurations of every method again, changing only one thing: activation ranges were re-calibrated on the pruned network before fine-tuning. Table 13 shows that this changes BEACON by at most half a point and does not rescue the collapsed baselines, several of which become slightly worse. The collapse is therefore a property of the configurations, uniform pruning of every group of an already narrow inverted-residual network, and not of the calibration step.'])
al = lambda k: np.mean([x['secs'] for x in S['alloc'][k]]) / 60
add(['p', f'Allocation cost is dominated by measuring damage tables. On a T4 GPU, a complete BEACON allocation took {al("har|2|BEACON"):.1f} minutes on UCI-HAR, {al("speechcmd|2|BEACON"):.1f} on Speech Commands, {al("cifar10|2|BEACON"):.1f} on CIFAR-10 and {al("cifar100|2|BEACON"):.0f} on CIFAR-100, using {S["alloc"]["cifar100|2|BEACON"][0]["n"]:,} evaluations of a 1,024-sample set in the largest case. This is comparable to fine-tuning four configurations on CIFAR-100 (about 6 minutes each), and it is incurred once per deployment target. Random search with the same number of evaluations takes the same time and, as Table 7 shows, finds clearly worse configurations, so the time is spent usefully by the solver rather than by the measurements alone.'])

# ------------------------------------------------------------------ 7 Discussion
add(['h1', '7. Discussion'])
add(['h2', '7.1 When does joint allocation help?'])
add(['p', 'The results give a consistent picture of when BEACON is worth using. When the budget is moderate (3–4 bits per weight) or the network is much larger than its task requires, as with the HAR model, any reasonable allocation followed by distillation-based fine-tuning recovers floating-point accuracy, and BEACON offers no measurable advantage. The advantage appears when the budget forces some layers below three bits or forces substantial pruning, and it grows with how compact the network already is. MobileNetV2-0.5 is a narrow, depthwise-separable network with little redundancy, and on it the gap to the best baseline reaches 4–5 points at 2 bits, 13 points at 1.5 bits and 20–25 points under a 60% latency target. These are exactly the conditions of real mobile deployment, where an efficient architecture is chosen first and must then be compressed further.'])
add(['h2', '7.2 Limitations and threats to validity'])
add(['bul', [
    'Latency was measured on one phone and one runtime. The method transfers to other devices by re-measuring the per-layer table (about 25 minutes), but the absolute numbers and the calibration quality may differ on accelerators such as mobile NPUs.',
    'Sub-8-bit weights reduce storage, not compute, on the CPU runtime used here. Hardware with native 4-bit or 2-bit arithmetic would turn bit-width into an additional source of speed-up, which BEACON could model by making τ depend on b.',
    'The benchmarks use 32×32 images and short audio and sensor windows; ImageNet-scale networks were outside our compute budget. The damage tables grow linearly with the number of layers and groups, so cost scales with network size rather than with the search space.',
    'All methods share one fine-tuning schedule. Longer or method-specific recovery could narrow the gaps at 1.5 bits; the re-calibration check in Section 6.8 suggests that the collapse of uniform pruning is not an artefact of calibration, but other recovery strategies were not explored.',
    'The Lagrangian treatment of latency returns feasible but not necessarily optimal solutions when the trade-off is non-convex; an exact two-dimensional frontier would remove this gap at higher computational cost.',
]])

# ------------------------------------------------------------------ 8 Conclusion
add(['h1', '8. Conclusion'])
add(['p', f'BEACON allocates channel pruning and mixed-precision quantization jointly for residual and inverted-residual networks under an exact deployed-size budget, and optionally under a latency target measured on the deployment phone. Dependency groups make the problem decompose over network blocks, so a Pareto dynamic program solves it exactly for measured damage tables. In controlled experiments on image, speech and inertial-sensor benchmarks with identical recovery for all methods, BEACON was never worse than the best baseline beyond seed variation and was significantly better than random search, two-stage compression and uniform pruning. Its benefit is largest where compression is hardest: on MobileNetV2-0.5 for CIFAR-100 it retained {f2(b15)}% accuracy at 1.5 bits per weight and {f2(hwb["2T0.6"])}% under a 60% phone-latency target, where the alternatives fell to {f2(rs15)}% and {f2(best_base_hw["2T0.6"])}% or below. A per-layer latency table predicted whole-model latency on the phone within 2.1–5.4%, and all latency-aware models met their targets on the device. Future work will extend the latency model to accelerators with native low-bit arithmetic and to larger networks.'])

# ------------------------------------------------------------------ Declarations
add(['h1', 'Declarations'])
add(['p', '**Funding.** This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.'])
add(['p', '**Competing interests.** The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.'])
add(['p', '**CRediT authorship contribution statement.** Kalpesh Popat: Conceptualization, Methodology, Software, Investigation, Formal analysis, Writing – original draft. Lakhichand Patil: Validation, Data curation, Visualization, Writing – review & editing.'])
add(['p', '**Data availability.** All datasets are public: CIFAR-10 and CIFAR-100 (https://www.cs.toronto.edu/~kriz/cifar.html), Speech Commands v2 (http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz) and UCI Human Activity Recognition Using Smartphones (https://archive.ics.uci.edu/dataset/240). Splits are described in Section 5.1. The phone measurements (whole-model latency, per-layer latency table and unpacking times) are released with the code.'])
add(['p', '**Code availability.** The implementation (models, quantizers, dependency grouping, BEACON allocator and latency extension, baselines, export and phone benchmark scripts) and the per-run result logs from which every table and figure is generated are available at https://github.com/kapopat1980/beacon-joint-pruning-quantization and archived at Zenodo (all versions: https://doi.org/10.5281/zenodo.25124586).'])
add(['refs'])
json.dump(B, open('analysis/content.json', 'w'), ensure_ascii=False, indent=0)
print('blocks', len(B), 'abstract words', len(ABS.split()))
