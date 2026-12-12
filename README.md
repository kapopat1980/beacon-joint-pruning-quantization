# BEACON — Budget-exact joint channel pruning and mixed-precision quantization

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25124587.svg)](https://doi.org/10.5281/zenodo.25124587)

Code, per-run logs and figures for the manuscript

> **Budget-Exact Joint Channel Pruning and Mixed-Precision Quantization for Real-Time Audio, Image and Inertial-Sensor Inference on Mobile Hardware**
> Kalpesh Popat (Marwadi University, Rajkot) and Lakhichand Patil (Fergusson College (Autonomous), Pune)

BEACON (**B**udget-**E**xact **A**llocation of **C**hannels and bit-widths via c**O**upled dy**N**amic programming) chooses, for every layer of a CNN, a channel keep ratio and a weight bit-width so that the *deployed* model (packed weights + biases + per-channel scales) fits an exact memory budget. Because pruning the outputs of layer *l* also removes inputs of layer *l+1*, the storage cost of a layer depends on two consecutive decisions; BEACON solves this chain-coupled multiple-choice knapsack problem exactly by dynamic programming over (layer, previous keep ratio, budget units). Layer damage is measured with forward passes only (top-1 prediction flips w.r.t. the FP32 model + 0.05·KL); two context-refinement rounds and a measured selection step correct for layer interactions, and a short distillation-aware QAT recovers accuracy.

## Repository layout

```
src/common.py    datasets, models, BN folding, quantizers, channel saliency, exact DP allocator
src/run.py       FP32 training + baselines (PTQ, QAT-Uniform/LSQ, L1-prune+QAT, HAWQ-MP, HAWQ-MP+KD) + one-shot BEACON-KL
src/run2.py      final BEACON (flip damage, context refinement, measured selection) + ablations
src/proxy.py     correlation of sensitivity proxies with accuracy (Fig. 5)
src/latency.py   single-thread latency of the compact models, FP32 / INT8 x86 / INT8 QNNPACK (Table 9)
src/analyze.py   aggregates results -> results/summary.json and Figs. 2–6
src/fig1.py      pipeline diagram (Fig. 1)
results/         per-run JSON + logs for every dataset/seed, summary.json, latency.json, proxy_*.json
figures/         all figures of the paper
scripts/         data download and full reproduction scripts
```

## Setup

```bash
pip install -r requirements.txt          # experiments used Python 3.13, PyTorch 2.15 (CPU), NumPy 2.5, SciPy 1.18, Matplotlib 3.11
bash scripts/download_data.sh            # or place the datasets manually, see data/README.md
```

## Reproducing the paper

```bash
bash scripts/run_all.sh                  # all datasets x 3 seeds x 4 budgets (CPU only; several hours on 2 cores)
```

Individual runs: `python3 src/run.py <audio|image|sensor> <seed> [--ablate-all]` followed by `python3 src/run2.py <dataset> <seed> --ablate-all`. Environment variables: `NT` (torch threads), `BUDGETS` (e.g. `BUDGETS=2,1.5` to run/resume selected budgets), `BEACON_DATA` (dataset folder). To regenerate the tables and figures from the included logs without re-running anything: `python3 src/analyze.py`.

## Protocol summary

| | Audio | Image | Sensor |
|---|---|---|---|
| Dataset | Free Spoken Digit Dataset | Fashion-MNIST | UCI-HAR (raw inertial) |
| Split | speaker-independent: test = *theo*, val = *yweweler* | official test, 5k seeded val | official subject-disjoint test, val = subjects 25–30 |
| Input | 40×63 log-mel | 28×28 | 9×128 |
| Model | 5-conv 2-D CNN, 135k weights | 5-conv 2-D CNN, 121k weights | 5-conv 1-D CNN, 123k weights |

Budgets B ∈ {4, 3, 2, 1.5} average bits per original weight; three seeds (0, 1, 2); 8-bit activations for all compressed models.

## Main results (test accuracy %, mean of 3 seeds)

| Task | B | FP32 | BEACON | Best budget-respecting baseline | BEACON size (kB) | BEACON MACs (M) |
|---|---|---|---|---|---|---|
| Audio (FSDD, unseen speaker) | 4 | 94.00 | 93.93 ± 0.23 | 92.60 (HAWQ-MP) | 66.6 | 14.10 |
| Audio (FSDD, unseen speaker) | 3 | 94.00 | 93.00 ± 0.72 | 92.27 (HAWQ-MP) | 50.6 | 13.45 |
| Audio (FSDD, unseen speaker) | 2 | 94.00 | 92.93 ± 1.15 | 88.53 (L1Prune+QAT4) | 34.6 | 12.59 |
| Audio (FSDD, unseen speaker) | 1.5 | 94.00 | 92.13 ± 1.03 | 90.13 (L1Prune+QAT2) | 27.0 | 11.07 |
| Image (Fashion-MNIST) | 4 | 92.37 | 92.37 ± 0.01 | 92.12 (HAWQ-MP) | 60.7 | 8.69 |
| Image (Fashion-MNIST) | 3 | 92.37 | 92.20 ± 0.09 | 92.13 (HAWQ-MP) | 44.1 | 8.69 |
| Image (Fashion-MNIST) | 2 | 92.37 | 91.36 ± 0.15 | 89.64 (HAWQ-MP) | 31.8 | 6.89 |
| Image (Fashion-MNIST) | 1.5 | 92.37 | 90.80 ± 0.66 | 89.12 (L1Prune+QAT2) | 24.2 | 5.72 |
| Sensor (UCI-HAR) | 4 | 94.37 | 94.36 ± 0.54 | 93.80 (HAWQ-MP) | 62.5 | 7.00 |
| Sensor (UCI-HAR) | 3 | 94.37 | 94.29 ± 0.69 | 94.42 (L1Prune+QAT4) | 47.4 | 6.17 |
| Sensor (UCI-HAR) | 2 | 94.37 | 94.25 ± 0.96 | 94.11 (HAWQ-MP) | 33.2 | 4.70 |
| Sensor (UCI-HAR) | 1.5 | 94.37 | 94.57 ± 0.77 | 93.96 (L1Prune+QAT2) | 25.7 | 4.70 |

Full tables, ablations, statistical tests and latency are in the paper and in `results/summary.json`.

## Citation

Software archive: Popat, K., & Patil, L. (2026). *BEACON: Budget-exact joint channel pruning and mixed-precision quantization for real-time audio, image and inertial-sensor inference* (v1.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25124587

See also `CITATION.cff`. Please cite the journal article once published.

## License

MIT (see `LICENSE`). The datasets are not redistributed here and remain under their own licences.
