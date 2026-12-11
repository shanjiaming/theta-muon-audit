#!/usr/bin/env python3
"""
Standalone 1-File Reproducible Script:
  Muon Inside Weight Space Labs' Theta Latents (Muon-on-z) + Raw Muon Reality Check
Run on any single CUDA GPU (e.g. free Google Colab T4) in ~3 minutes:
  pip install wsl-theta datasets safetensors
  python reproduce_theta_muon.py --seed 2001
"""

import argparse
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call
from datasets import load_dataset
from theta import WeightSpacePipeline
from theta.windowing import Window, to_state_dict


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2), nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding="same"), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding="same"), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(32, 10),
        )

    def forward(self, x):
        return self.fc(x)


def zeropower_ns5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16() if torch.cuda.is_bf16_supported() else G.half()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / X.float().norm().clamp_min(1e-7).to(X.dtype)
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * (A @ A)) @ X
    return (X.T if transposed else X).to(G.dtype)


class Muon2D:
    """Drop-in Muon for 2D matrices (weights OR Theta's (N_tokens, d_latent) latent matrix z)."""
    def __init__(self, params, lr=0.08, wd=0.0, aux_lr=3e-3, momentum=0.95):
        self.params = list(params)
        self.lr, self.wd, self.aux_lr, self.momentum = lr, wd, aux_lr, momentum
        self.state = {}

    @torch.no_grad()
    def step(self):
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad
            st = self.state.setdefault(i, {"step": 0})
            st["step"] += 1
            if p.ndim >= 2:
                g2 = g.reshape(g.size(0), -1)
                buf = st.setdefault("buf", torch.zeros_like(g2))
                buf.mul_(self.momentum).add_(g2)
                u = zeropower_ns5(g2.add(buf, alpha=self.momentum), steps=5)
                sc = max(1.0, g2.size(0) / g2.size(1)) ** 0.5
                if self.wd > 0:
                    p.mul_(1.0 - self.lr * self.wd)
                p.sub_(u.reshape_as(p), alpha=self.lr * sc)
            else:
                m = st.setdefault("m", torch.zeros_like(p))
                v = st.setdefault("v", torch.zeros_like(p))
                m.mul_(0.9).add_(g, alpha=0.1)
                v.mul_(0.999).addcmul_(g, g, value=0.001)
                bc1, bc2 = 1.0 - 0.9 ** st["step"], 1.0 - 0.999 ** st["step"]
                p.sub_((m / bc1) / (v.sqrt() / math.sqrt(bc2) + 1e-8), alpha=self.aux_lr)

    def zero_grad(self):
        for p in self.params:
            p.grad = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2001)
    ap.add_argument("--steps", type=int, default=3500)
    ap.add_argument("--backbone", type=str, default="weightspacelabs/theta-200M")
    args = ap.parse_args()

    device = "cuda"
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    ds = load_dataset("uoft-cs/cifar10")
    mean = torch.tensor((0.4914, 0.4822, 0.4465)).view(1, 3, 1, 1)
    std = torch.tensor((0.2470, 0.2435, 0.2616)).view(1, 3, 1, 1)

    def prep(split):
        imgs = np.stack([np.array(x["img"]) for x in ds[split]], axis=0)
        lbls = [int(x["label"]) for x in ds[split]]
        x = torch.as_tensor(imgs).float().div(255).permute(0, 3, 1, 2)
        return ((x - mean) / std).to(device), torch.as_tensor(lbls, dtype=torch.long, device=device)

    x_tr, y_tr = prep("train")
    x_tr, y_tr = x_tr[: -len(y_tr) // 12], y_tr[: -len(y_tr) // 12]
    x_te, y_te = prep("test")

    @torch.no_grad()
    def acc(fwd):
        c = sum((fwd(x_te[i : i + 2000]).argmax(-1) == y_te[i : i + 2000]).sum().item() for i in range(0, len(y_te), 2000))
        return 100.0 * c / len(y_te)

    def stream():
        gen = torch.Generator(device=device).manual_seed(args.seed)
        order, used = torch.empty(0, dtype=torch.long, device=device), 0
        while True:
            if used + 128 > len(order):
                order, used = torch.randperm(len(y_tr), generator=gen, device=device), 0
            idx = order[used : used + 128]
            used += 128
            yield x_tr[idx], y_tr[idx]

    torch.manual_seed(args.seed)
    base_net = SmallCNN().to(device)
    w0 = {k: v.detach().clone() for k, v in base_net.named_parameters()}
    sd_cpu = {k: v.cpu() for k, v in w0.items()}

    pipeline = WeightSpacePipeline.from_pretrained(args.backbone).to(device)
    pipeline.model.requires_grad_(False)
    win = pipeline.prepare_state(sd_cpu)[0]
    n_tok = int(win.mask.any(dim=-1).sum())
    win = Window(win.tokens[:n_tok], win.mask[:n_tok], win.pos[:n_tok], {k: v[:n_tok] for k, v in win.signals.items()})
    pos, sig = win.pos[None].to(device), {k: v[None].to(device) for k, v in win.signals.items()}
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
        z0 = pipeline.model.encode([win.tokens], [win.pos], signals=[win.signals])[0].float().to(device)
    R = z0.shape[-1] ** 0.5
    shell = lambda z: R * F.normalize(z, dim=-1)

    def dec_diff(z):
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            toks = pipeline.model.decode(z[None], pos, signals=sig)[0]
        w = to_state_dict([Window(toks.float().cpu(), win.mask, win.pos)], sd_cpu, pipeline.tokenizer)
        return {k: v.to(device) for k, v in w.items()}

    with torch.no_grad():
        base_off = {k: w0[k] - v for k, v in dec_diff(shell(z0)).items()}

    # 1) Raw Muon
    net = SmallCNN().to(device)
    net.load_state_dict(w0)
    opt, st, t0, s66, best = Muon2D(net.parameters(), lr=0.02, wd=0.01), stream(), time.time(), None, 0.0
    for s in range(1, args.steps + 1):
        bx, by = next(st)
        opt.zero_grad(); F.cross_entropy(net(bx), by).backward(); opt.step()
        if s % 100 == 0:
            a = acc(net); best = max(best, a)
            if s66 is None and a >= 66.0: s66 = s
    print(f"Raw Muon (lr=0.02)            | 66%={s66} | best={best:.2f}% | wall={time.time()-t0:.1f}s")

    # 2) Pure Theta-200M + Adam vs 3) Theta-200M + Muon-on-z
    for name, otype, lr in [("Theta + Adam (official)", "adam", 0.03), ("Theta + Muon-on-z (ours)", "muon", 0.08)]:
        z = nn.Parameter(shell(z0.clone()))
        opt = torch.optim.Adam([z], lr=lr) if otype == "adam" else Muon2D([z], lr=lr, wd=0.0)
        fwd = lambda x: functional_call(base_net, {k: base_off[k] + v for k, v in dec_diff(shell(z)).items()}, (x,))
        st, t0, s66, best = stream(), time.time(), None, 0.0
        for s in range(1, args.steps + 1):
            bx, by = next(st)
            opt.zero_grad(); F.cross_entropy(fwd(bx), by).backward(); opt.step()
            if s <= 1500:
                with torch.no_grad(): z.copy_(shell(z))
            if s % 100 == 0:
                a = acc(fwd); best = max(best, a)
                if s66 is None and a >= 66.0: s66 = s
        print(f"{name:29s} | 66%={s66} | best={best:.2f}% | wall={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
