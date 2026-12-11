# Weight Space Labs `Theta-200M` 实证体检：用 `Muon-on-z` 在双数据集打穿全扫最优 `Adam`，以及 `Raw Muon` 边界与 BF16 精修悖论

> [English](README.md) | [中文说明](README_ZH.md)

Weight Space Labs 刚开源了首个权重空间基础模型 [`Theta-200M`](https://weightspacelabs.ai/theta/)（2026 年 12 月 8 日发布），官方在潜空间优化和 10 步精修里全部使用了 `Adam`。我们在**原生 BF16 NVIDIA L4** 上做了严格控变量的多随机种子实测（同种子完全相同的初始权重 $w_0$ 与批次流），得到三条干净、可直接复现的实证结论（附一条诚实负结果与精确耗时剖分）：

![Weight Space Labs Theta-200M: 5-Seed Muon-on-z 与全扫 Adam LR 对照](figures/fig_theta_muon.png)

---

## 发现一：把 `Muon` 直接用进 Theta 的 2D 潜矩阵 `z`，在双数据集上打穿全扫最优 `Adam`

官方 `notebooks/train.ipynb` 里，`SmallCNN` 编码后的潜变量 `z` 是一个 **`(126, 128)` 的 2D 矩阵**（`N_tokens × d_latent`），官方直接用 `Adam(lr=0.03)` 优化。把它换成 40 行零依赖的 2D 正交化 **Muon** 更新（[`muon_on_theta.py`](muon_on_theta.py)，`lr=0.08`, `momentum=0.95`, `wd=0`，保持完全相同的 `shell=1500` 超球壳投影）：

### 1. CIFAR-10 `SmallCNN` 5 种子实测（`2001–2005`，3,500 步，L4 BF16）
| 方法（同初始权重 & 同数据流） | 达 66% 命中 | 达 66% 中位步数 | 5 种子最高精度（均值 ± 标准差） |
| :--- | :---: | :---: | :---: |
| `Raw Adam (lr=3e-3)` *(官方基线)* | 0/5 | >3,500 | `59.28% ± 0.48%` |
| `Theta-200M + Adam (lr=0.03)` *(官方配方)* | 4/5 | 3,350 *(仅计 4 命中)* | `66.32% ± 0.59%` |
| **`Theta-200M + Muon-on-z (lr=0.08)` *(本文)*** | **5/5** | **2,100（少 1.60× 步）** | **`68.95% ± 0.42%`（+2.63%，方差降 29%）** |
| **`Raw Muon (lr=0.02, wd=0.01)` *(直接权重空间)*** | **5/5** | **900（少 3.72× 步）** | **`71.40% ± 0.25%`** |
| `接力: Theta+Muon-on-z(300) → Raw Muon` | 5/5 | 1,300 | `70.49% ± 0.42%` |

### 2. 排混杂检验：是不是官方 `Adam(0.03)` 没调好？（不是！）
在 3 种子（`2001–2003`）上扫遍 `Adam lr ∈ {0.01, 0.03, 0.06, 0.10}`（[`results/theta_confounders_verified.json`](results/theta_confounders_verified.json)）：
- `Adam(0.01)`：`61.36% ± 0.69%`（0/3 达 66%）
- `Adam(0.03)` *(官方，确实是 Adam 精确峰顶)*：**`66.29% ± 0.16%`**（3/3，中位 3,300 步）
- `Adam(0.06)`：`65.85% ± 0.71%`（开始退化）
- `Adam(0.10)`：`28.51% ± 21.76%`（崩盘）
- **`Muon-on-z(0.08)`**：**`69.54% ± 0.29%`**（3/3，中位 **2,000 步**，**比任意 LR 的 Adam 高 `+3.25%`，少 `1.65×` 步**！）

### 3. 跨数据集复现：`Fashion-MNIST-RGB`（3 种子 `2001–2003`，2,000 步，L4 BF16）
重跑同一套 `Adam` LR 全扫（[`results/theta_fmnist_verified.json`](results/theta_fmnist_verified.json)）：
| 方法（`Fashion-MNIST-RGB`, 3 种子） | 达 82% 中位步数 | 3 种子最高精度（均值 ± 标准差） |
| :--- | :---: | :---: |
| `Raw Adam (lr=3e-3)` | 1,600 | `83.30% ± 0.76%` |
| `Theta-200M + Adam (lr=0.01)` | 1,400 | `84.28% ± 0.33%` |
| `Theta-200M + Adam (lr=0.03)` *(再次是 Adam 精确峰顶)* | 700 | `86.52% ± 0.44%` |
| `Theta-200M + Adam (lr=0.06)` *(开始退化)* | 800 | `85.66% ± 0.20%` |
| **`Theta-200M + Muon-on-z (lr=0.08)` *(本文)*** | **400（少 1.75× 步）** | **`88.31% ± 0.21%`（+1.79%，方差降 52%）** |
| `Raw Muon (lr=0.02, wd=0.01)` *(直接权重空间)* | 300（少 2.33× 步） | `89.08% ± 0.22%` |

---

## 发现二：诚实边界核查与 `to_state_dict` 耗时剖分

- **硬件无关口径**：在数据充足的 CIFAR-10 `SmallCNN` 上，直接在权重空间跑 `Raw Muon` 只需 **3.72× 更少步数**（`900` vs `3,350`）且精度上限高 **`+5.08%`**（`71.40%` vs `66.32%`）；在 `Fashion-MNIST-RGB` 上同样少 `2.33×` 步（`300` vs `700`）且上限更高（`89.08%` vs `86.52%`）。这说明 `Theta` 的真正护城河在于**零数据权重精修、少样本先验与权重编辑**，而非数据充足时的从零训练。
- **工程优化建议（L4 BF16 单步微剖分）**：`train.ipynb` 单步前向中，GPU Transformer 解码占 **`12.73 ms`（72.4%）**，而官方 `to_state_dict` 的 CPU↔GPU 往返竟占 **`4.86 ms`（27.6%）**！把反分词留在 GPU 上并配合 `torch.compile`，能白捡近 28% 提速。

---

## 发现三：原生 BF16 下 10 步 `ViT-S` 精修的「MSE vs Top-1」悖论（附诚实负结果）

在官方未见模型 `weightspacelabs/eval-zoo-vit-cifar10`（`model_00`，原精度 `85.11%`，0 步解码 `39.64%`，50 个窗口，零训练数据，**原生 L4 BF16**，[`results/theta_vit_bf16_verified.json`](results/theta_vit_bf16_verified.json)）：
- 官方 `WindowMSE + Adam(0.05)`：`win_mse = 0.24513`，**`Top-1 = 59.58%`**
- `WindowMSE + Muon-on-z(0.50)`：**`win_mse = 0.23345`（重建 MSE 降 `-4.8%`！）**，但 **`Top-1 = 56.42%`（反而跌 `-3.16%`！）**
- 诚实负结果：等权 `PerTokenMSE + Adam(0.05)` 在早期 T4 FP16 退化环境下看似涨了点，但换回原生 BF16 实测仅 `59.22%`（略低于官方 `59.58%`），特此如实说明，避免社区踩 FP16 假象坑。

---

## 3 分钟单卡一键复现

```bash
pip install wsl-theta datasets safetensors
python reproduce_theta_muon.py --seed 2001
```
