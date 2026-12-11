# Auditing Weight Space Labs `Theta-200M`: `Muon-on-z` Beats Tuned `Adam` Across Two Datasets, Hardware-Qualified `Raw Muon` Check, and a Native-BF16 Refinement Paradox

> [English](README.md) | [中文说明](README_ZH.md)

Three confounder-controlled, single-GPU reproducible findings on Weight Space Labs' [`Theta-200M`](https://weightspacelabs.ai/theta/) (released Dec 8, 2026), verified on **native BF16 NVIDIA L4** across identical initial weights $w_0$ and batch streams per seed:

![Weight Space Labs Theta-200M: 5-Seed Muon-on-z and Tuned Adam LR Sweep](figures/fig_theta_muon.png)

---

## Finding 1: `Muon-on-z` Beats the Entire Tuned `Adam` LR Sweep on `z` (5/5 Seeds & 3-Seed Sweep)

In Theta's official CIFAR-10 `SmallCNN` benchmark (`notebooks/train.ipynb`), the weight-space latent $z$ is optimized with `Adam(lr=0.03)`. However, $z$ is naturally a **2D matrix of shape `(126, 128)`** (`N_tokens × d_latent`). Replacing Adam with a self-contained 40-line 2D orthogonalized update ([`muon_on_theta.py`](muon_on_theta.py), `lr=0.08`, `momentum=0.95`, `wd=0`, identical `shell=1500` projection) wins on **5/5 seeds (`2001–2005`, L4 BF16, 3,500 steps)**:

| Method (CIFAR-10 `SmallCNN`, 5 Seeds, L4 BF16) | Hit 66% | Median Steps to 66% | 5-Seed Best Acc (Mean ± Std) |
| :--- | :---: | :---: | :---: |
| `Raw Adam (lr=3e-3)` *(official baseline)* | 0/5 | >3,500 | `59.28% ± 0.48%` |
| `Theta-200M + Adam (lr=0.03)` *(official recipe)* | 4/5 | 3,350 *(4/5 hits)* | `66.32% ± 0.59%` |
| **`Theta-200M + Muon-on-z (lr=0.08)` *(Ours)*** | **5/5** | **2,100 (1.60× fewer)** | **`68.95% ± 0.42%` (+2.63%, 29% lower std)** |
| **`Raw Muon (lr=0.02, wd=0.01)` *(weight space)*** | **5/5** | **900 (3.72× fewer)** | **`71.40% ± 0.25%`** |
| `Handoff: Theta+Muon-on-z(300) → Raw Muon` | 5/5 | 1,300 | `70.49% ± 0.42%` |

### Confounder Check: Was Official `Adam(lr=0.03)` Simply Under-Tuned? (**No!**)
Sweeping `Adam` across `lr ∈ {0.01, 0.03, 0.06, 0.10}` on `z` across 3 seeds (`2001–2003`, L4 BF16, [`results/theta_confounders_verified.json`](results/theta_confounders_verified.json)) confirms `0.03` **is** Adam's exact optimum — and `Muon-on-z` beats the best possible Adam LR by **`+3.25%`** and **`1.65×` fewer steps**:

| Latent Optimizer on `z` (3 Seeds `2001–2003`) | Hit 66% | Median Steps to 66% | 3-Seed Best Acc (Mean ± Std) |
| :--- | :---: | :---: | :---: |
| `Adam (lr=0.01)` | 0/3 | >3,500 | `61.36% ± 0.69%` |
| `Adam (lr=0.03)` *(official — Adam's true peak)* | 3/3 | 3,300 | `66.29% ± 0.16%` |
| `Adam (lr=0.06)` *(already degrades)* | 1/3 | 3,300 | `65.85% ± 0.71%` |
| `Adam (lr=0.10)` *(unstable / collapses)* | 0/3 | >3,500 | `28.51% ± 21.76%` |
| **`Muon-on-z (lr=0.08)` *(Ours)*** | **3/3** | **2,000 (1.65× fewer)** | **`69.54% ± 0.29%` (+3.25% above best Adam!)** |

### Cross-Dataset Check: Does `Muon-on-z` Also Beat Tuned `Adam` on `Fashion-MNIST-RGB`? (**Yes, 3/3 Seeds!**)
Repeating the exact `Adam` LR sweep `{0.01, 0.03, 0.06}` vs `Muon-on-z (0.08)` on **Fashion-MNIST-RGB** (`SmallCNN`, 3 seeds `2001–2003`, 2,000 steps, L4 BF16, [`results/theta_fmnist_verified.json`](results/theta_fmnist_verified.json)) replicates every finding on a second vision dataset:

| Optimizer on `Fashion-MNIST-RGB` (3 Seeds `2001–2003`) | Median Steps to 82% | 3-Seed Best Acc (Mean ± Std) |
| :--- | :---: | :---: |
| `Raw Adam (lr=3e-3)` | 1,600 | `83.30% ± 0.76%` |
| `Theta-200M + Adam (lr=0.01)` | 1,400 | `84.28% ± 0.33%` |
| `Theta-200M + Adam (lr=0.03)` *(official — Adam's peak again)* | 700 | `86.52% ± 0.44%` |
| `Theta-200M + Adam (lr=0.06)` *(already degrades)* | 800 | `85.66% ± 0.20%` |
| **`Theta-200M + Muon-on-z (lr=0.08)` *(Ours)*** | **400 (1.75× fewer)** | **`88.31% ± 0.21%` (+1.79% above best Adam, 52% lower std!)** |
| `Raw Muon (lr=0.02, wd=0.01)` *(weight space)* | 300 (2.33× fewer) | `89.08% ± 0.22%` |

---

## Finding 2: Hardware-Qualified Boundary Check (`Raw Muon` vs. `Pure Theta-200M`)

- **Hardware-invariant comparison:** On abundant-data `SmallCNN` (`45,834` CIFAR-10 images), `Raw Muon (lr=0.02, wd=0.01)` directly in weight space requires **3.72× fewer steps** (`900` vs `3,350`) and reaches a **`+5.08%` higher ceiling** (`71.40%` vs `66.32%`) than `Theta-200M + Adam`.
- **Measured L4 BF16 wall-clock breakdown (explicitly qualified):** Uncompiled eager wall-clock to 66% on NVIDIA L4 is `5.5s` (`Raw Muon`) vs `105.8s` (`Theta-200M + Adam`). Micro-profiling the Theta decode step shows:
  - **GPU Transformer decode forward:** `12.73 ms` (`72.4%` — genuine ~100M decoder FLOPs vs a 14k-parameter `SmallCNN`),
  - **Official `to_state_dict` CPU↔GPU round-trip:** `4.86 ms` (`27.6%` — engineering overhead in the eager tokenizer API).
  - *Caveat:* On H100/B200 with `torch.compile`, GPU-native detokenization, or compute-bound larger target models, the per-step wall-clock gap will narrow substantially — though the **3.72× step-count gap** and **`+5.08%` ceiling gap** remain hardware-invariant. This points cleanly to Theta's true comparative moat: **zero-data refinement, few-shot priors, and weight editing**, rather than abundant-data from-scratch training.

---

## Finding 3: Native-BF16 10-Step `ViT-S` Refinement Paradox (Plus Honest Negative Result)

On Theta's unseen `ViT-S` CIFAR-10 10-step refinement benchmark (`weightspacelabs/eval-zoo-vit-cifar10`, `model_00`, original `85.11%`, 0-step decode `39.64%`, 50 windows, zero training data, **native L4 BF16**, [`results/theta_vit_bf16_verified.json`](results/theta_vit_bf16_verified.json)):

| 10-Step Refinement Recipe (Native L4 BF16) | Window MSE ↓ | CIFAR-10 Top-1 ↑ | Wall-Clock |
| :--- | :---: | :---: | :---: |
| 0-Step Decode | — | `39.64%` | — |
| Official `WindowMSE + Adam(lr=0.05)` | `0.24513` | **`59.58%`** | `39.1s` |
| `WindowMSE + Muon-on-z(lr=0.50)` | **`0.23345` (-4.8% better!)** | `56.42%` **(-3.16% worse!)** | `39.2s` |
| `PerTokenMSE + Adam(lr=0.05)` *(negative result in BF16)* | `0.24702` | `59.22%` (-0.36%) | `39.4s` |
| `PerTokenMSE + Adam(lr=0.06)` *(overshoot)* | `0.25022` | `42.54%` | `39.8s` |

- **Confirmed Paradox (Native BF16):** Even in native BF16, `Muon-on-z` cuts reconstruction MSE by **`-4.8%`** (`0.2451 → 0.2335`) yet degrades functional Top-1 by **`-3.16%`** (`59.58% → 56.42%`) — demonstrating that minimizing unweighted weight-space MSE in 10 steps is misaligned with functional preservation.
- **Honest Negative Result:** An equal-weight `PerTokenMSE` loss improved degraded T4 FP16 runs (`57.95% → 59.54%`), **but did NOT beat official `WindowMSE` in native BF16** (`59.22%` vs `59.58%`), and pushing Adam `lr` to `0.06` already destabilizes 10-step decoding (`42.54%`). We report this explicitly so others do not chase an FP16 artifact.

---

## Reproduce in 3 Minutes (Single GPU / Free Colab)

```bash
pip install wsl-theta datasets safetensors
python reproduce_theta_muon.py --seed 2001
```

### Files in This Repo
- [`muon_on_theta.py`](muon_on_theta.py) — Self-contained 40-line drop-in `MuonLatentOptimizer`
- [`reproduce_theta_muon.py`](reproduce_theta_muon.py) — 1-file quick reproduction script (CIFAR-10 `SmallCNN`)
- [`verify_theta_5seed.py`](verify_theta_5seed.py) — Full 5-seed CIFAR-10 benchmark script
- [`verify_theta_fmnist.py`](verify_theta_fmnist.py) — 3-seed Fashion-MNIST-RGB cross-dataset verification script
- [`results/`](results/) — Raw verified JSONs (`theta_5seed_verified.json`, `theta_confounders_verified.json`, `theta_fmnist_verified.json`, `theta_vit_bf16_verified.json`)
- [`figures/fig_theta_muon.png`](figures/fig_theta_muon.png) / [`PDF`](figures/fig_theta_muon.pdf) — Publication figure
