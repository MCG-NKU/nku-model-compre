# quantization/escnet/quant/prepare.py
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

import torch
import torch.nn as nn

from .config import QuantConfig
from .layers import QuantConv2d, QuantLinear, _QuantLayerBase


@dataclass
class WrapReport:
    num_conv: int = 0
    num_linear: int = 0
    skipped: int = 0

    def __str__(self) -> str:
        return f"wrapped conv={self.num_conv}, linear={self.num_linear}, skipped={self.skipped}"


def _should_exclude(full_name: str, qcfg: QuantConfig) -> bool:
    if not qcfg.exclude_name_regex:
        return False
    return re.search(qcfg.exclude_name_regex, full_name) is not None


def wrap_model_inplace(model: nn.Module, qcfg: QuantConfig, prefix: str = "") -> WrapReport:
    """Replace Conv2d/Linear modules in-place with quantized QDQ variants."""
    report = WrapReport()

    for child_name, child in list(model.named_children()):
        full = f"{prefix}.{child_name}" if prefix else child_name

        # skip already-wrapped
        if isinstance(child, _QuantLayerBase):
            report.skipped += 1
            continue

        if _should_exclude(full, qcfg):
            report.skipped += 1
            continue

        if isinstance(child, nn.Conv2d):
            setattr(model, child_name, QuantConv2d(child, qcfg, name=full))
            report.num_conv += 1
            continue

        if isinstance(child, nn.Linear):
            setattr(model, child_name, QuantLinear(child, qcfg, name=full))
            report.num_linear += 1
            continue

        # recurse
        sub = wrap_model_inplace(child, qcfg, prefix=full)
        report.num_conv += sub.num_conv
        report.num_linear += sub.num_linear
        report.skipped += sub.skipped

    return report


@torch.no_grad()
def finalize_act_calibration(model: nn.Module, device: torch.device) -> None:
    """Finalize calibration for static activation quantizers."""
    for m in model.modules():
        if isinstance(m, _QuantLayerBase):
            m.finalize(device=device)
