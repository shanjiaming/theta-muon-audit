#!/usr/bin/env python3
"""
5-Seed Bulletproof Verification on Weight Space Labs' Official Theta-200M CIFAR-10 SmallCNN Benchmark
(Exact protocol from weightspacelabs/theta/notebooks/train.ipynb, accelerated with FP16 autocast on T4!)

Seeds: [2001, 2002, 2003, 2004, 2005] (starting with Theta's exact notebook seed 2001!)
Methods (identical w0 & batch stream per seed, 3500 steps max):
  1. Raw Adam (lr=3e-3, official Theta/NiNo baseline)
  2. Raw Muon (lr=0.02, wd=0.01)
  3. Pure Theta-200M + Adam (lr=0.03, shell=1500, official Theta recipe)
  4. Theta-200M + Muon-on-z (lr=0.08, shell=1500, OUR DISCOVERY!)
  5. Multi-Manifold Handoff: Theta+Muon-on-z (300 steps) -> Raw Muon (lr=0.02)
"""

import json
import math
import os
import pickle
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call

device = "cuda"
SEEDS = [2001, 2002, 2003, 2004, 2005]
BATCH_SIZE = 128
MAX_STEPS = 3500
EVAL_EVERY = 100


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


class SimpleMuon:
    def __init__(self, params, lr=0.02, wd=0.01, aux_lr=3e-3, momentum=0.95):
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
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(g2)
                buf = st["buf"]
                buf.mul_(self.momentum).add_(g2)
                u = zeropower_ns5(g2.add(buf, alpha=self.momentum), steps=5)
                sc = max(1.0, g2.size(0) / g2.size(1)) ** 0.5
                if self.wd > 0:
                    p.mul_(1.0 - self.lr * self.wd)
                p.sub_(u.reshape_as(p), alpha=self.lr * sc)
            else:
                if "m" not in st:
                    st["m"] = torch.zeros_like(p)
                    st["v"] = torch.zeros_like(p)
                st["m"].mul_(0.9).add_(g, alpha=0.1)
                st["v"].mul_(0.999).addcmul_(g, g, value=0.001)
                bc1, bc2 = 1.0 - 0.9 ** st["step"], 1.0 - 0.999 ** st["step"]
                p.sub_((st["m"] / bc1) / (st["v"].sqrt() / math.sqrt(bc2) + 1e-8), alpha=self.aux_lr)

    def zero_grad(self):
        for p in self.params:
            p.grad = None


def load_cifar10():
    cache_p = "/content/optimgym/cifar10_theta_gpu.pt"
    if os.path.exists(cache_p):
        d = torch.load(cache_p, map_location=device, weights_only=False)
        return d["x_tr"], d["y_tr"], d["x_te"], d["y_te"]

    from datasets import load_dataset
    ds = load_dataset("uoft-cs/cifar10")
    mean = torch.tensor((0.4914, 0.4822, 0.4465)).view(1, 3, 1, 1)
    std = torch.tensor((0.2470, 0.2435, 0.2616)).view(1, 3, 1, 1)

    def _conv(split):
        imgs = np.stack([np.array(x["img"]) for x in ds[split]], axis=0)
        lbls = [int(x["label"]) for x in ds[split]]
        x = torch.as_tensor(imgs).float().div(255).permute(0, 3, 1, 2)
        return ((x - mean) / std), torch.as_tensor(lbls, dtype=torch.long)

    x_tr, y_tr = _conv("train")
    x_tr, y_tr = x_tr[: -len(y_tr) // 12], y_tr[: -len(y_tr) // 12]
    x_te, y_te = _conv("test")
    torch.save({"x_tr": x_tr, "y_tr": y_tr, "x_te": x_te, "y_te": y_te}, cache_p)
    return x_tr.to(device), y_tr.to(device), x_te.to(device), y_te.to(device)


@torch.no_grad()
def eval_acc(fwd, x_te, y_te):
    c = sum((fwd(x_te[i : i + 2000]).argmax(-1) == y_te[i : i + 2000]).sum().item() for i in range(0, len(y_te), 2000))
    return 100.0 * c / len(y_te)


def make_stream(x_tr, y_tr, seed):
    gen = torch.Generator(device=device).manual_seed(seed)
    order, used = torch.empty(0, dtype=torch.long, device=device), 0
    while True:
        if used + BATCH_SIZE > len(order):
            order, used = torch.randperm(len(y_tr), generator=gen, device=device), 0
        idx = order[used : used + BATCH_SIZE]
        used += BATCH_SIZE
        yield x_tr[idx], y_tr[idx]


print("Loading CIFAR-10 & Theta-200M...", flush=True)
x_tr, y_tr, x_te, y_te = load_cifar10()

from theta import WeightSpacePipeline
from theta.windowing import Window, to_state_dict

pipeline = WeightSpacePipeline.from_pretrained("weightspacelabs/theta-200M").to(device)
pipeline.model.requires_grad_(False)
amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def run_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    base_net = SmallCNN().to(device)
    w0 = {k: v.detach().clone() for k, v in base_net.named_parameters()}
    sd_cpu = {k: v.cpu() for k, v in w0.items()}

    window = pipeline.prepare_state(sd_cpu)[0]
    n_tok = int(window.mask.any(dim=-1).sum())
    window = Window(window.tokens[:n_tok], window.mask[:n_tok], window.pos[:n_tok], {k: v[:n_tok] for k, v in window.signals.items()})
    positions = window.pos[None].to(device)
    signals = {k: v[None].to(device) for k, v in window.signals.items()}

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
        z0 = pipeline.model.encode([window.tokens], [window.pos], signals=[window.signals])[0].float().to(device)
    radius = z0.shape[-1] ** 0.5

    def shell(z):
        return radius * F.normalize(z, dim=-1)

    def decode_diff(z):
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            toks = pipeline.model.decode(z[None], positions, signals=signals)[0]
        toks_cpu = toks.float().cpu()
        w = to_state_dict([Window(toks_cpu, window.mask, window.pos)], sd_cpu, pipeline.tokenizer)
        return {k: v.to(device) for k, v in w.items()}

    with torch.no_grad():
        base_off = {k: w0[k] - v for k, v in decode_diff(shell(z0)).items()}

    seed_out = {}

    # 1. Raw Adam & 2. Raw Muon
    for mname, otype, lr, wd in [
        ("raw_adam", "adam", 3e-3, 0.0),
        ("raw_muon", "muon", 0.02, 0.01),
    ]:
        net = SmallCNN().to(device)
        net.load_state_dict(w0)
        opt = torch.optim.Adam(net.parameters(), lr=lr) if otype == "adam" else SimpleMuon(net.parameters(), lr=lr, wd=wd)
        st = make_stream(x_tr, y_tr, seed)
        curve = []
        t0 = time.time()
        for s in range(1, MAX_STEPS + 1):
            bx, by = next(st)
            loss = F.cross_entropy(net(bx), by)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if s % EVAL_EVERY == 0:
                curve.append({"step": s, "t": round(time.time() - t0, 1), "acc": round(eval_acc(net, x_te, y_te), 2)})
        s66 = next((p["step"] for p in curve if p["acc"] >= 66.0), None)
        t66 = next((p["t"] for p in curve if p["acc"] >= 66.0), None)
        best = max(p["acc"] for p in curve)
        seed_out[mname] = {"s66": s66, "t66": t66, "best": best, "wall": round(time.time() - t0, 1), "curve": curve}
        print(f"  [seed {seed}] {mname:20s} | 66%={str(s66):>4s} ({str(t66):>5s}s) | best={best:5.2f}% | wall={time.time()-t0:4.1f}s", flush=True)

    # 3. Pure Theta-200M (Adam) & 4. Theta-200M + Muon-on-z & 5. Handoff Theta+Muon-on-z(300) -> Raw Muon
    for mname, t_steps, t_opt, t_lr in [
        ("theta_adam",          MAX_STEPS, "adam", 0.03),
        ("theta_muon_on_z",     MAX_STEPS, "muon", 0.08),
        ("handoff_muonz300_rm", 300,       "muon", 0.08),
    ]:
        z = nn.Parameter(shell(z0.clone()))
        zopt = torch.optim.Adam([z], lr=t_lr) if t_opt == "adam" else SimpleMuon([z], lr=t_lr, wd=0.0)

        def fwd_z(x):
            ws = {k: base_off[k] + v for k, v in decode_diff(shell(z)).items()}
            return functional_call(base_net, ws, (x,))

        st = make_stream(x_tr, y_tr, seed)
        curve = []
        t0 = time.time()
        for s in range(1, t_steps + 1):
            bx, by = next(st)
            loss = F.cross_entropy(fwd_z(bx), by)
            zopt.zero_grad()
            loss.backward()
            zopt.step()
            if s <= 1500:
                with torch.no_grad():
                    z.copy_(shell(z))
            if s % EVAL_EVERY == 0:
                curve.append({"step": s, "t": round(time.time() - t0, 1), "acc": round(eval_acc(fwd_z, x_te, y_te), 2)})

        if t_steps < MAX_STEPS:
            net = SmallCNN().to(device)
            with torch.no_grad():
                net.load_state_dict({k: base_off[k] + v for k, v in decode_diff(shell(z)).items()})
            ropt = SimpleMuon(net.parameters(), lr=0.02, wd=0.01)
            for s in range(t_steps + 1, MAX_STEPS + 1):
                bx, by = next(st)
                loss = F.cross_entropy(net(bx), by)
                ropt.zero_grad()
                loss.backward()
                ropt.step()
                if s % EVAL_EVERY == 0:
                    curve.append({"step": s, "t": round(time.time() - t0, 1), "acc": round(eval_acc(net, x_te, y_te), 2)})

        s66 = next((p["step"] for p in curve if p["acc"] >= 66.0), None)
        t66 = next((p["t"] for p in curve if p["acc"] >= 66.0), None)
        best = max(p["acc"] for p in curve)
        seed_out[mname] = {"s66": s66, "t66": t66, "best": best, "wall": round(time.time() - t0, 1), "curve": curve}
        print(f"  [seed {seed}] {mname:20s} | 66%={str(s66):>4s} ({str(t66):>5s}s) | best={best:5.2f}% | wall={time.time()-t0:4.1f}s", flush=True)

    return seed_out


print("=== 5-SEED BULLETPROOF VERIFICATION: THETA-200M vs MUON-ON-Z vs RAW MUON (CIFAR-10 SmallCNN) ===", flush=True)
all_seeds = {}
for sd in SEEDS:
    all_seeds[str(sd)] = run_seed(sd)

print("\n=== 5-SEED SUMMARY (MEDIAN & MEAN ± STD) ===", flush=True)
methods = ["raw_adam", "theta_adam", "theta_muon_on_z", "raw_muon", "handoff_muonz300_rm"]
summary = {}
for m in methods:
    s66s = [all_seeds[str(sd)][m]["s66"] for sd in SEEDS if all_seeds[str(sd)][m]["s66"] is not None]
    t66s = [all_seeds[str(sd)][m]["t66"] for sd in SEEDS if all_seeds[str(sd)][m]["t66"] is not None]
    bests = [all_seeds[str(sd)][m]["best"] for sd in SEEDS]
    med_s = int(np.median(s66s)) if s66s else None
    mean_s = round(float(np.mean(s66s)), 0) if s66s else None
    med_t = round(float(np.median(t66s)), 1) if t66s else None
    summary[m] = {
        "hit66": f"{len(s66s)}/{len(SEEDS)}",
        "s66_median": med_s,
        "s66_mean": mean_s,
        "t66_median_s": med_t,
        "best_mean": round(float(np.mean(bests)), 2),
        "best_std": round(float(np.std(bests)), 2),
        "bests": bests,
        "s66s": [all_seeds[str(sd)][m]["s66"] for sd in SEEDS],
    }
    print(f"  {m:22s} | hit66={len(s66s)}/{len(SEEDS)} | med_66%={str(med_s):>4s} ({str(med_t):>5s}s) | best={np.mean(bests):5.2f}% ± {np.std(bests):.2f}%", flush=True)

with open("/content/optimgym/theta_5seed_verified.json", "w") as f:
    json.dump({"seeds": SEEDS, "summary": summary, "runs": all_seeds}, f, indent=2)
print("Saved /content/optimgym/theta_5seed_verified.json", flush=True)
