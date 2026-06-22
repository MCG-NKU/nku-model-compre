from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn


def _flatten_last_dim(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 1:
        return x.view(1, -1)
    return x.reshape(-1, x.shape[-1])


def _safe_to_cpu_f32(x: torch.Tensor) -> torch.Tensor:
    return x.detach().to(dtype=torch.float32, device="cpu", non_blocking=False).contiguous()


class CalibrationContext:
    """Collect optional per-channel activation statistics for Linear inputs."""

    def __init__(
        self,
        model: nn.Module,
        act_per_channel: bool = False,
        act_sample_size: int = 128,
        collect_linear_io: bool = False,
        linear_io_max_rows: int = 256,
    ):
        self.model = model
        self.act_per_channel = bool(act_per_channel)
        self.act_sample_size = int(act_sample_size)
        self.collect_linear_io = bool(collect_linear_io)
        self.linear_io_max_rows = int(linear_io_max_rows)

        self.act_stats: Dict[str, Dict[str, Any]] = {}
        self.linear_io: Dict[str, Dict[str, torch.Tensor]] = {}

        self._act_count: Dict[str, int] = {}
        self._act_absmax: Dict[str, torch.Tensor] = {}
        self._act_sum_abs: Dict[str, torch.Tensor] = {}
        self._act_sum_sq: Dict[str, torch.Tensor] = {}

        self._handles: List[Any] = []
        self._name_by_module_id: Dict[int, str] = {}
        self._install_hooks()

    def _install_hooks(self) -> None:
        for name, module in self.model.named_modules():
            self._name_by_module_id[id(module)] = name
            if isinstance(module, nn.Linear):
                self._handles.append(module.register_forward_hook(self._linear_hook))

    @torch.no_grad()
    def _linear_hook(
        self,
        module: nn.Module,
        inputs: Tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        name = self._name_by_module_id.get(id(module), "")
        if not name or not inputs:
            return
        x = inputs[0]
        if not torch.is_tensor(x):
            return

        if self.act_per_channel:
            x2 = _flatten_last_dim(x).detach()
            if x2.shape[0] > 4096:
                idx = torch.randperm(x2.shape[0], device=x2.device)[:4096]
                x2 = x2.index_select(0, idx)

            absx = x2.abs()
            absmax = absx.amax(dim=0).to(torch.float32)
            sum_abs = absx.sum(dim=0).to(torch.float32)
            sum_sq = (x2.float() * x2.float()).sum(dim=0)

            if name not in self._act_absmax:
                self._act_absmax[name] = _safe_to_cpu_f32(absmax)
                self._act_sum_abs[name] = _safe_to_cpu_f32(sum_abs)
                self._act_sum_sq[name] = _safe_to_cpu_f32(sum_sq)
                self._act_count[name] = int(x2.shape[0])
            else:
                self._act_absmax[name] = torch.maximum(self._act_absmax[name], _safe_to_cpu_f32(absmax))
                self._act_sum_abs[name] = self._act_sum_abs[name] + _safe_to_cpu_f32(sum_abs)
                self._act_sum_sq[name] = self._act_sum_sq[name] + _safe_to_cpu_f32(sum_sq)
                self._act_count[name] += int(x2.shape[0])

        if self.collect_linear_io and torch.is_tensor(output):
            x2 = _flatten_last_dim(x).detach()
            y2 = _flatten_last_dim(output).detach()
            max_rows = self.linear_io_max_rows
            if x2.shape[0] > max_rows:
                idx = torch.randperm(x2.shape[0], device=x2.device)[:max_rows]
                x2 = x2.index_select(0, idx)
                y2 = y2.index_select(0, idx)
            self.linear_io[name] = {"x": _safe_to_cpu_f32(x2), "y": _safe_to_cpu_f32(y2)}

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []

        if self.act_per_channel:
            for name, count in self._act_count.items():
                if count <= 0:
                    continue
                self.act_stats[name] = {
                    "count": int(count),
                    "absmax": self._act_absmax[name],
                    "mean_abs": self._act_sum_abs[name] / float(count),
                    "rms": torch.sqrt(self._act_sum_sq[name] / float(count) + 1e-12),
                }

    def get_act_stats(self, name: str) -> Optional[Dict[str, Any]]:
        return self.act_stats.get(name)

    def get_linear_io(self, name: str) -> Optional[Dict[str, torch.Tensor]]:
        return self.linear_io.get(name)
