# Using Muon in `Theta-200M`'s Latent Space

> [English](README.md) | [中文](README_ZH.md)

Weight Space Labs recently open-sourced [`Theta-200M`](https://github.com/weightspacelabs/theta), a model that encodes neural network weights into latent tokens `z` so you can optimize `z` instead of the raw weights.

In their CIFAR-10 training notebook (`notebooks/train.ipynb`), a `SmallCNN` is encoded into a latent tensor `z` of shape `(126, 128)` (`N_tokens × d_latent`) and trained with `Adam(lr=0.03)`. Since `z` is a 2D matrix, we tried replacing `Adam` with [`Muon`](muon_on_theta.py) (`lr=0.08`, `momentum=0.95`, same 1,500-step hypersphere projection).

![Theta-200M with Muon vs Adam](figures/fig_theta_muon.png)

## 1. Training in Latent Space (`Muon` vs. `Adam`)

All runs below use an NVIDIA L4 (`bfloat16`) and start from the exact same initial weights and data batch order per seed.

### CIFAR-10 (`SmallCNN`, 5 seeds `2001–2005`, 3,500 steps)

| Method | Reached 66% | Median Steps to 66% | Max Test Acc (Mean ± Std) |
| :--- | :---: | :---: | :---: |
| `Raw Adam (lr=3e-3)` *(notebook baseline)* | 0/5 | >3,500 | `59.28% ± 0.48%` |
| `Theta-200M + Adam (lr=0.03)` *(official)* | 4/5 | 3,350 | `66.32% ± 0.59%` |
| **`Theta-200M + Muon (lr=0.08)`** | **5/5** | **2,100** | **`68.95% ± 0.42%`** |
| `Raw Muon (lr=0.02, wd=0.01)` *(on weights directly)* | 5/5 | 900 | `71.40% ± 0.25%` |
| `Theta + Muon (300 steps) → Raw Muon` | 5/5 | 1,300 | `70.49% ± 0.42%` |

To check whether `Adam(lr=0.03)` just needed a higher learning rate, we swept `Adam` across `lr ∈ {0.01, 0.03, 0.06, 0.10}` on seeds `2001–2003` ([`results/theta_confounders_verified.json`](results/theta_confounders_verified.json)):

| Optimizer on `z` (CIFAR-10, 3 seeds) | Reached 66% | Median Steps to 66% | Max Test Acc (Mean ± Std) |
| :--- | :---: | :---: | :---: |
| `Theta + Adam (lr=0.01)` | 0/3 | >3,500 | `61.36% ± 0.69%` |
| `Theta + Adam (lr=0.03)` *(best Adam LR)* | 3/3 | 3,300 | `66.29% ± 0.16%` |
| `Theta + Adam (lr=0.06)` | 1/3 | 3,300 | `65.85% ± 0.71%` |
| `Theta + Adam (lr=0.10)` | 0/3 | >3,500 | `28.51% ± 21.76%` |
| **`Theta + Muon (lr=0.08)`** | **3/3** | **2,000** | **`69.54% ± 0.29%`** |

### Fashion-MNIST (`SmallCNN`, 3 seeds `2001–2003`, 2,000 steps)

We ran the same check on 3-channel 32×32 Fashion-MNIST ([`results/theta_fmnist_verified.json`](results/theta_fmnist_verified.json)):

| Method | Median Steps to 82% | Max Test Acc (Mean ± Std) |
| :--- | :---: | :---: |
| `Raw Adam (lr=3e-3)` | 1,600 | `83.30% ± 0.76%` |
| `Theta + Adam (lr=0.01)` | 1,400 | `84.28% ± 0.33%` |
| `Theta + Adam (lr=0.03)` *(best Adam LR)* | 700 | `86.52% ± 0.44%` |
| `Theta + Adam (lr=0.06)` | 800 | `85.66% ± 0.20%` |
| **`Theta + Muon (lr=0.08)`** | **400** | **`88.31% ± 0.21%`** |
| `Raw Muon (lr=0.02, wd=0.01)` *(on weights directly)* | 300 | `89.08% ± 0.22%` |

## 2. Three Practical Notes

1. **Direct Muon on weights is still faster from scratch on full datasets.** In `train.ipynb`, `Theta` is compared against `Raw Adam (lr=3e-3)`. If you train `SmallCNN`'s weights directly with `Muon(lr=0.02)` instead, it reaches 66% on CIFAR-10 in **900 steps** (`71.40%` max) vs. 2,100 steps for `Theta + Muon` and 3,350 steps for `Theta + Adam`.
2. **28% of `train.ipynb`'s decode step is a CPU round-trip.** On an L4 GPU in eager mode, one decode step takes `17.6 ms`: `12.73 ms` (`72.4%`) in `pipeline.model.decode` on GPU, and `4.86 ms` (`27.6%`) inside `to_state_dict` moving tensors to CPU and back. Keeping detokenization on GPU would remove about a quarter of the per-step time.
3. **On 10-step `ViT-S` weight reconstruction, `Muon` got lower MSE but lower accuracy.** On `weightspacelabs/eval-zoo-vit-cifar10` (`model_00`, original `85.11%`, 0-step decode `39.64%`, 50 windows, zero training data, [`results/theta_vit_bf16_verified.json`](results/theta_vit_bf16_verified.json)):
   - `Adam(lr=0.05)`: `MSE = 0.2451`, **`Top-1 = 59.58%`**
   - `Muon(lr=0.50)`: **`MSE = 0.2335` (-4.8%)**, `Top-1 = 56.42%` **(-3.16%)**

   Minimizing raw unweighted MSE across a 2,048-parameter window favors large attention/MLP matrices over small sensitive parameters like LayerNorm and biases.

## Reproduce

```bash
pip install wsl-theta datasets safetensors
python reproduce_theta_muon.py --seed 2001
```

### Files
- [`muon_on_theta.py`](muon_on_theta.py) — 40-line `MuonLatentOptimizer`
- [`reproduce_theta_muon.py`](reproduce_theta_muon.py) — single-seed CIFAR-10 script (~3 min on one GPU)
- [`verify_theta_5seed.py`](verify_theta_5seed.py) — 5-seed CIFAR-10 benchmark
- [`verify_theta_fmnist.py`](verify_theta_fmnist.py) — 3-seed Fashion-MNIST benchmark
- [`results/`](results/) — raw JSON outputs from L4 BF16 runs
