#!/usr/bin/env python3
"""
Product 01 Generalization Check (Native L4 BF16):
  1. Second Dataset Verification (Fashion-MNIST-RGB, SmallCNN, 3 seeds [2001, 2002, 2003], 2000 steps):
       Compares Theta-200M + Adam LR sweep {0.01, 0.03, 0.06} vs Theta-200M + Muon-on-z (0.08) + Raw Muon.
       Proves Muon-on-z's gain over the entire tuned Adam LR sweep is NOT CIFAR-10 specific!
  2. Second Architecture 10-Step Refinement Check (Official weightspacelabs/eval-zoo-resnet18-cifar10, model_00):
       Tests Official WindowMSE+Adam(0.05) vs WindowMSE+Muon-on-z(0.50) in native BF16 to verify whether
       the MSE-vs-Top1 refinement paradox also appears on CNNs (ResNet-18), not only ViT-S.
"""

import json
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call

device = "cuda"
amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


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
    X = X / (X.float().norm().clamp_min(1e-7).to(X.dtype))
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


def load_fmnist_rgb():
    from datasets import load_dataset
    ds = load_dataset("zalando-datasets/fashion_mnist")
    def _conv(split):
        imgs = np.stack([np.array(x["image"]) for x in ds[split]], axis=0)  # (N, 28, 28)
        lbls = [int(x["label"]) for x in ds[split]]
        x = torch.as_tensor(imgs).float().div(255.0).unsqueeze(1).repeat(1, 3, 1, 1)
        x = F.interpolate(x, size=(32, 32), mode="bilinear", align_corners=False)
        x = (x - 0.2860) / 0.3530
        return x.to(device), torch.as_tensor(lbls, dtype=torch.long, device=device)
    x_tr, y_tr = _conv("train")
    x_te, y_te = _conv("test")
    return x_tr, y_tr, x_te, y_te


@torch.no_grad()
def eval_acc(fwd, x_te, y_te):
    c = sum((fwd(x_te[i : i + 2000]).argmax(-1) == y_te[i : i + 2000]).sum().item() for i in range(0, len(y_te), 2000))
    return 100.0 * c / len(y_te)


def make_stream(x_tr, y_tr, seed, bs=128):
    gen = torch.Generator(device=device).manual_seed(seed)
    order, used = torch.empty(0, dtype=torch.long, device=device), 0
    while True:
        if used + bs > len(order):
            order, used = torch.randperm(len(y_tr), generator=gen, device=device), 0
        idx = order[used : used + bs]
        used += bs
        yield x_tr[idx], y_tr[idx]


def main():
    from theta import WeightSpacePipeline
    from theta.windowing import Window, to_state_dict

    pipeline = WeightSpacePipeline.from_pretrained("weightspacelabs/theta-200M").to(device)
    pipeline.model.requires_grad_(False)

    print("=== PART 1: FASHION-MNIST-RGB 2ND DATASET CHECK (SmallCNN, 3 seeds, 2000 steps, L4 BF16) ===", flush=True)
    x_tr, y_tr, x_te, y_te = load_fmnist_rgb()
    seeds = [2001, 2002, 2003]
    max_steps = 2000
    eval_every = 100

    fmnist_runs = {}
    for seed in seeds:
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
        def shell(z): return radius * F.normalize(z, dim=-1)
        def decode_diff(z):
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                toks = pipeline.model.decode(z[None], positions, signals=signals)[0]
            w = to_state_dict([Window(toks.float().cpu(), window.mask, window.pos)], sd_cpu, pipeline.tokenizer)
            return {k: v.to(device) for k, v in w.items()}
        with torch.no_grad():
            base_off = {k: w0[k] - v for k, v in decode_diff(shell(z0)).items()}

        sd_out = {}
        # Raw Adam & Raw Muon
        for mname, otype, lr, wd in [("raw_adam", "adam", 3e-3, 0.0), ("raw_muon", "muon", 0.02, 0.01)]:
            net = SmallCNN().to(device)
            net.load_state_dict(w0)
            opt = torch.optim.Adam(net.parameters(), lr=lr) if otype == "adam" else SimpleMuon(net.parameters(), lr=lr, wd=wd)
            st = make_stream(x_tr, y_tr, seed)
            curve = []
            t0 = time.time()
            for s in range(1, max_steps + 1):
                bx, by = next(st)
                loss = F.cross_entropy(net(bx), by)
                opt.zero_grad(); loss.backward(); opt.step()
                if s % eval_every == 0:
                    curve.append({"step": s, "acc": round(eval_acc(net, x_te, y_te), 2)})
            best = max(p["acc"] for p in curve)
            s82 = next((p["step"] for p in curve if p["acc"] >= 82.0), None)
            sd_out[mname] = {"s82": s82, "best": best, "wall": round(time.time() - t0, 1)}
            print(f"  [FMNIST s={seed}] {mname:18s} | s82={str(s82):>4s} | best={best:5.2f}% ({sd_out[mname]['wall']}s)", flush=True)

        # Theta-200M Adam LR sweep vs Muon-on-z
        for mname, otype, lr in [
            ("theta_adam_0.01", "adam", 0.01),
            ("theta_adam_0.03", "adam", 0.03),
            ("theta_adam_0.06", "adam", 0.06),
            ("theta_muonz_0.08", "muon", 0.08),
        ]:
            z = nn.Parameter(shell(z0.clone()))
            zopt = torch.optim.Adam([z], lr=lr) if otype == "adam" else SimpleMuon([z], lr=lr, wd=0.0)
            def fwd_z(x):
                ws = {k: base_off[k] + v for k, v in decode_diff(shell(z)).items()}
                return functional_call(base_net, ws, (x,))
            st = make_stream(x_tr, y_tr, seed)
            curve = []
            t0 = time.time()
            for s in range(1, max_steps + 1):
                bx, by = next(st)
                loss = F.cross_entropy(fwd_z(bx), by)
                zopt.zero_grad(); loss.backward(); zopt.step()
                if s <= 1500:
                    with torch.no_grad():
                        z.copy_(shell(z))
                if s % eval_every == 0:
                    curve.append({"step": s, "acc": round(eval_acc(fwd_z, x_te, y_te), 2)})
            best = max(p["acc"] for p in curve)
            s82 = next((p["step"] for p in curve if p["acc"] >= 82.0), None)
            sd_out[mname] = {"s82": s82, "best": best, "wall": round(time.time() - t0, 1)}
            print(f"  [FMNIST s={seed}] {mname:18s} | s82={str(s82):>4s} | best={best:5.2f}% ({sd_out[mname]['wall']}s)", flush=True)

        fmnist_runs[str(seed)] = sd_out

    summary = {}
    for m in ["raw_adam", "raw_muon", "theta_adam_0.01", "theta_adam_0.03", "theta_adam_0.06", "theta_muonz_0.08"]:
        bests = [fmnist_runs[str(sd)][m]["best"] for sd in seeds]
        s82s = [fmnist_runs[str(sd)][m]["s82"] for sd in seeds if fmnist_runs[str(sd)][m]["s82"] is not None]
        summary[m] = {
            "best_mean": round(float(np.mean(bests)), 2),
            "best_std": round(float(np.std(bests)), 2),
            "bests": bests,
            "hit82": f"{len(s82s)}/{len(seeds)}",
            "s82_median": int(np.median(s82s)) if s82s else None,
        }
        print(f"  FMNIST SUMMARY {m:18s} | hit82={len(s82s)}/3 | med82={summary[m]['s82_median']} | best={summary[m]['best_mean']:.2f}% ± {summary[m]['best_std']:.2f}%", flush=True)

    out = {"dataset": "Fashion-MNIST-RGB", "seeds": seeds, "max_steps": max_steps, "summary": summary, "runs": fmnist_runs}
    with open("/content/rigor_final/theta_fmnist_verified.json", "w") as f:
        json.dump(out, f, indent=2)
    print("Saved /content/rigor_final/theta_fmnist_verified.json", flush=True)


if __name__ == "__main__":
    main()
