# BEACON: exact dependency-aware joint channel pruning and mixed-precision quantization

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25124586.svg)](https://doi.org/10.5281/zenodo.25124586)

Code, experiment logs and phone measurements for the manuscript
**"Exact Dependency-Aware Joint Channel Pruning and Mixed-Precision Quantization under Size and On-Device Latency Budgets for Real-Time Mobile Inference"**
(Kalpesh Popat, Lakhichand Patil).

BEACON chooses per-group channel keep ratios and per-layer weight bit-widths jointly for residual and inverted-residual
networks. It groups coupled channels with union-find, measures prediction damage directly, and solves the allocation exactly
with a Pareto dynamic program over network blocks under an exact deployed-size budget. A Lagrangian extension adds a latency
target predicted from a per-layer latency table measured on the phone.

## Repository layout

| Path | Contents |
|---|---|
| `beacon2/` | PyTorch implementation: networks and dependency groups (`net.py`), data (`data.py`), damage tables, Pareto DP, latency-aware DP and baselines (`alloc.py`), main experiment (`run.py`), latency experiment (`run_hw.py`), re-calibration check (`refit.py`), latency model (`latency.py`), TFLite export (`export_tflite.py`) |
| `notebooks/` | The three Kaggle notebooks used for all GPU runs (main, hardware-aware, re-calibration) |
| `phone/` | Termux scripts for the Android measurements: whole-model latency (`bench.sh`), per-layer latency table (`bench_lut.sh`), packed-weight unpacking benchmark (`pack_bench.c`, `pack_specs.txt`) |
| `results/` | Per-run JSON logs and logs for every task and seed, phone CSVs, fitted latency model (`latmodel.json`) and the aggregate `stats.json` |
| `analysis/` | Scripts that regenerate `stats.json`, all figures, equations and the manuscript text from the logs |
| `figures/` | Figures of the manuscript |
| `legacy_v1/` | Version 1.0 code and logs (chain-network version) |

## Reproducing

```bash
pip install -r requirements.txt
# main experiment (one task, three seeds); datasets download automatically
BEACON_DATA=./data python -m beacon2.run --task cifar100 --seeds 0 1 2 --out ./out
# latency-aware experiment (needs out/ckpt from the main run and results/latmodel.json)
python -m beacon2.run_hw --task cifar100 --seeds 0 --latmodel results/latmodel.json --out ./out
# regenerate statistics and figures from the released logs
python analysis/analyze.py && python analysis/figs.py
```

Phone measurements: build the per-layer models with `python -m beacon2.latency kit --out ./lutkit`, copy the zip to an
Android phone and run `phone/bench_lut.sh` in Termux; fit the model with `python -m beacon2.latency fit ...`.

## Main results (test accuracy %, mean of three seeds)

| Task / network | BEACON 2 bits | HAWQ-MP 2 bits | BEACON 1.5 bits | Random search 1.5 bits |
|---|---|---|---|---|
| CIFAR-100 / MobileNetV2-0.5 | 70.87 | 65.80 | 70.64 | 57.74 |
| CIFAR-10 / ResNet-20 | 91.09 | 91.21 | 88.67 | 88.41 |
| Speech Commands v2 / KWS-ResNet | 96.57 | 96.54 | 96.31 | 96.11 |
| UCI-HAR / 1D-ResNet | 93.39 | 93.64 | 93.37 | 93.77 |

Size budget plus latency target on a Samsung Galaxy A52s (CIFAR-100 / MobileNetV2-0.5; target = fraction of the uncompressed INT8 latency):

| Setting | BEACON-HW | Random search-HW | Group prune-HW | Two-stage-HW |
|---|---|---|---|---|
| 3 bits, 0.75x latency | 70.71 | 65.04 | 62.93 | 53.75 |
| 3 bits, 0.6x latency | 70.15 | 45.42 | 1.00 | 1.00 |
| 2 bits, 0.75x latency | 70.83 | 67.07 | 58.52 | 51.26 |
| 2 bits, 0.6x latency | 70.54 | 50.83 | 11.29 | 1.00 |

## Citation

Please cite the software via the Zenodo concept DOI 10.5281/zenodo.25124586 (see `CITATION.cff`).

## License

MIT
