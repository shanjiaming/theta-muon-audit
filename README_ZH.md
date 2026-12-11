# 在 `Theta-200M` 的潜空间里换用 Muon

> [English](README.md) | [中文](README_ZH.md)

Weight Space Labs 前两天开源了 [`Theta-200M`](https://github.com/weightspacelabs/theta)。它把神经网络的权重编码成潜变量 `z`，训练时直接对 `z` 做梯度下降，再每步解码回模型权重。

在官方的 CIFAR-10 示例 `notebooks/train.ipynb` 里，`SmallCNN` 被编码成形状为 `(126, 128)` 的二维张量（`126` 个 token，潜维度 `128`），默认用 `Adam(lr=0.03)` 训练。既然 `z` 本身是个二维矩阵，我们试了一下把 `Adam` 换成 [`Muon`](muon_on_theta.py)（`lr=0.08`, `momentum=0.95`，保留官方前 1,500 步的超球面归一化）。

![Theta-200M 上 Muon 与 Adam 的对比](figures/fig_theta_muon.png)

## 1. 潜空间训练结果（`Muon` vs. `Adam`）

所有实验均在单张 NVIDIA L4（`bfloat16`）上运行，每个随机种子下各方法共用同一套初始权重与数据顺序。

### CIFAR-10（`SmallCNN`，5 个种子 `2001–2005`，3,500 步）

| 方法 | 达到 66% | 达 66% 中位步数 | 最高测试准确率（均值 ± 标准差） |
| :--- | :---: | :---: | :---: |
| `Raw Adam (lr=3e-3)` *(官方对照基线)* | 0/5 | >3,500 | `59.28% ± 0.48%` |
| `Theta-200M + Adam (lr=0.03)` *(官方写法)* | 4/5 | 3,350 | `66.32% ± 0.59%` |
| **`Theta-200M + Muon (lr=0.08)`** | **5/5** | **2,100** | **`68.95% ± 0.42%`** |
| `Raw Muon (lr=0.02, wd=0.01)` *(直接训原权重)* | 5/5 | 900 | `71.40% ± 0.25%` |
| `Theta + Muon (前 300 步) → Raw Muon` | 5/5 | 1,300 | `70.49% ± 0.42%` |

为了确认是不是 `Adam(lr=0.03)` 学习率没调到位，我们在种子 `2001–2003` 上测了 `Adam` 的四档学习率 `{0.01, 0.03, 0.06, 0.10}`（[`results/theta_confounders_verified.json`](results/theta_confounders_verified.json)）：

| `z` 上的优化器（CIFAR-10，3 种子） | 达到 66% | 达 66% 中位步数 | 最高测试准确率（均值 ± 标准差） |
| :--- | :---: | :---: | :---: |
| `Theta + Adam (lr=0.01)` | 0/3 | >3,500 | `61.36% ± 0.69%` |
| `Theta + Adam (lr=0.03)` *(Adam 最优档)* | 3/3 | 3,300 | `66.29% ± 0.16%` |
| `Theta + Adam (lr=0.06)` | 1/3 | 3,300 | `65.85% ± 0.71%` |
| `Theta + Adam (lr=0.10)` | 0/3 | >3,500 | `28.51% ± 21.76%` |
| **`Theta + Muon (lr=0.08)`** | **3/3** | **2,000** | **`69.54% ± 0.29%`** |

`0.03` 确实是 `Adam` 在这个任务上的最佳学习率，调大到 `0.06` 开始掉点，`0.10` 直接发散。换成 `Muon` 后准确率高出约 `3.25` 个百分点，达到 66% 的步数从 3,300 降到 2,000。

### Fashion-MNIST（`SmallCNN`，3 个种子 `2001–2003`，2,000 步）

在转成三通道 32×32 的 Fashion-MNIST 上重跑同样测试（[`results/theta_fmnist_verified.json`](results/theta_fmnist_verified.json)），趋势一致：

| 方法 | 达 82% 中位步数 | 最高测试准确率（均值 ± 标准差） |
| :--- | :---: | :---: |
| `Raw Adam (lr=3e-3)` | 1,600 | `83.30% ± 0.76%` |
| `Theta + Adam (lr=0.01)` | 1,400 | `84.28% ± 0.33%` |
| `Theta + Adam (lr=0.03)` *(Adam 最优档)* | 700 | `86.52% ± 0.44%` |
| `Theta + Adam (lr=0.06)` | 800 | `85.66% ± 0.20%` |
| **`Theta + Muon (lr=0.08)`** | **400** | **`88.31% ± 0.21%`** |
| `Raw Muon (lr=0.02, wd=0.01)` *(直接训原权重)* | 300 | `89.08% ± 0.22%` |

## 2. 顺手测到的三个细节

1. **全量数据从头训小模型，直接用 Muon 训原权重仍然更快。** 官方 notebook 拿 `Theta + Adam` 和 `Raw Adam(3e-3)` 比。如果直接在原权重空间跑 `Muon(lr=0.02)`，CIFAR-10 只要 **900 步**就能到 66%（最高 `71.40%`），比 `Theta + Muon`（2,100 步）和 `Theta + Adam`（3,350 步）都快，而且不需要每步跑一次 200M 解码器。
2. **官方解码循环里有 28% 时间花在 CPU 往返上。** 在 L4 上测单步解码耗时共 `17.6 ms`，其中 `pipeline.model.decode` 在 GPU 上前向占 `12.73 ms`（`72.4%`），而 `to_state_dict` 把张量拷回 CPU 拼字典再拷回 GPU 占了 `4.86 ms`（`27.6%`）。如果把这一步改成留在 GPU 上处理，单步能省掉约四分之一时间。
3. **10 步 `ViT-S` 权重重建任务上，`Muon` 的 MSE 更低但分类准确率反而更差。** 在官方 `eval-zoo-vit-cifar10`（`model_00`，原模型 `85.11%`，0 步直接解码 `39.64%`，不用任何训练图片，只做 10 步权重重建，[`results/theta_vit_bf16_verified.json`](results/theta_vit_bf16_verified.json)）上：
   - `Adam(lr=0.05)`：`MSE = 0.2451`，**`Top-1 = 59.58%`**
   - `Muon(lr=0.50)`：**`MSE = 0.2335`（误差低 4.8%）**，`Top-1 = 56.42%`（**准确率低 3.16%**）

   同一个 2,048 维窗口里既有大矩阵（Attention/MLP），也有 LayerNorm 和 bias 这类数值很小却很敏感的参数，只压整体的无加权 MSE 并不能保证分类精度同步提高。

## 复现命令

```bash
pip install wsl-theta datasets safetensors
python reproduce_theta_muon.py --seed 2001
```

### 文件说明
- [`muon_on_theta.py`](muon_on_theta.py) — 40 行 `MuonLatentOptimizer`
- [`reproduce_theta_muon.py`](reproduce_theta_muon.py) — 单种子 CIFAR-10 快速复现脚本（单卡约 3 分钟）
- [`verify_theta_5seed.py`](verify_theta_5seed.py) — CIFAR-10 五种子完整脚本
- [`verify_theta_fmnist.py`](verify_theta_fmnist.py) — Fashion-MNIST 三种子脚本
- [`results/`](results/) — L4 BF16 原始实验结果 JSON
