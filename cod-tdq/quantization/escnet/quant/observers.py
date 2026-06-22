from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class MinMaxObserver:
    """Simple symmetric observer collecting absmax.

    Supports:
      - per_tensor: a single scalar
      - per_channel: over channel axis for 4D (N,C,H,W) or 3D (N,T,C) assuming last dim is C
    """

    mode: str = "per_tensor"  # "per_tensor" | "per_channel"
    ch_axis: int = 1

    running_absmax: Optional[torch.Tensor] = None

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        xf = x.detach().float()
        if self.mode == "per_tensor":
            v = xf.abs().max()
        elif self.mode == "per_channel":
            # reduce all dims except ch_axis
            dims = [d for d in range(xf.dim()) if d != self.ch_axis]
            v = xf.abs().amax(dim=dims)
        else:
            raise ValueError(f"Unknown observer mode: {self.mode}")

        if self.running_absmax is None:
            self.running_absmax = v
        else:
            self.running_absmax = torch.maximum(self.running_absmax.to(v.device), v)

    def get_absmax(self, device: torch.device) -> torch.Tensor:
        if self.running_absmax is None:
            # safe fallback
            return torch.tensor(1.0, device=device)
        return self.running_absmax.to(device)
