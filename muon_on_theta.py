"""
MuonLatentOptimizer — Self-contained 40-line drop-in replacement for Adam
in Weight Space Labs' Theta latent optimization.

Treats Theta's (N_tokens, d_latent) weight-space latent z as a 2D matrix and
applies 5-step Newton-Schulz orthogonalized updates (Muon).

5-seed verified on CIFAR-10 SmallCNN (Theta-200M, seeds 2001-2005, L4 BF16):
  - 5/5 seed win rate over official Adam(lr=0.03)
  - Median steps to 66%: 3,350 (4/5 hits) -> 2,100 (5/5 hits, 1.60x faster)
  - 5-seed best accuracy: 66.32% ± 0.59% -> 68.95% ± 0.42% (+2.63%, 29% lower std)
"""

import torch


def zeropower_ns5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16() if (G.is_cuda and torch.cuda.is_bf16_supported()) else (G.half() if G.is_cuda else G.float())
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / X.float().norm().clamp_min(1e-7).to(X.dtype)
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * (A @ A)) @ X
    return (X.T if transposed else X).to(G.dtype)


class MuonLatentOptimizer(torch.optim.Optimizer):
    def __init__(self, latents, lr=0.08, momentum=0.95, nesterov=True, ns_steps=5):
        super().__init__(latents, dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, mom, nest, ns = group["lr"], group["momentum"], group["nesterov"], group["ns_steps"]
            for z in group["params"]:
                if z.grad is None:
                    continue
                g = z.grad
                st = self.state[z]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(g)
                buf = st["buf"]
                buf.mul_(mom).add_(g)
                g_eff = g.add(buf, alpha=mom) if nest else buf
                u = zeropower_ns5(g_eff, steps=ns)
                scale = max(1.0, z.size(0) / z.size(1)) ** 0.5
                z.sub_(u, alpha=lr * scale)
