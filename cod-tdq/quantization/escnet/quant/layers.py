from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import QuantConfig
from .quantizers import make_activation_quantizer, quantize_weight_symmetric, symmetric_qdq


class _QuantLayerBase(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.is_quant_layer = True  # marker

    def observe(self, x: torch.Tensor) -> None:
        aq = getattr(self, "act_quant", None)
        if aq is not None and hasattr(aq, "observe"):
            aq.observe(x)

    def finalize(self, device: torch.device) -> None:
        aq = getattr(self, "act_quant", None)
        if aq is not None and hasattr(aq, "finalize"):
            aq.finalize(device=device)


class QuantConv2d(_QuantLayerBase):
    def __init__(self, conv: nn.Conv2d, qcfg: QuantConfig, name: str = "") -> None:
        super().__init__()
        self.name = name
        self.qcfg = qcfg

        # conv params
        self.in_channels = conv.in_channels
        self.out_channels = conv.out_channels
        self.kernel_size = conv.kernel_size
        self.stride = conv.stride
        self.padding = conv.padding
        self.dilation = conv.dilation
        self.groups = conv.groups

        bias = conv.bias is not None
        self.bias_fp = nn.Parameter(conv.bias.detach().clone(), requires_grad=False) if bias else None

        # quantize weights
        w_int, w_scale = quantize_weight_symmetric(
            conv.weight, bits=qcfg.w_bits, mode=qcfg.w_mode, ch_axis=0
        )
        self.register_buffer("w_int", w_int, persistent=True)  # int8
        self.register_buffer("w_scale", w_scale, persistent=True)  # [out_channels] or scalar

        # activation quantizer
        self.act_quant = make_activation_quantizer(qcfg)

    def _dequant_weight(self, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        wi = self.w_int.to(device=device)
        ws = self.w_scale.to(device=device).float()
        wf = wi.float()
        if ws.dim() == 0:
            w = wf * ws
        else:
            w = wf * ws.view(-1, 1, 1, 1)
        return w.to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # activation QDQ on input
        if hasattr(self.act_quant, "observe"):
            self.act_quant.observe(x)
        xq = self.act_quant(x)

        w = self._dequant_weight(dtype=xq.dtype, device=xq.device)
        b = self.bias_fp
        if b is not None:
            b = b.to(device=xq.device, dtype=xq.dtype)

        y = F.conv2d(
            xq, w, b,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )
        return y

    def extra_repr(self) -> str:
        return f"name={self.name}, w{self.qcfg.w_bits}a{self.qcfg.a_bits}, a_mode={self.qcfg.a_mode}"


class QuantLinear(_QuantLayerBase):
    def __init__(self, fc: nn.Linear, qcfg: QuantConfig, name: str = "") -> None:
        super().__init__()
        self.name = name
        self.qcfg = qcfg

        self.in_features = fc.in_features
        self.out_features = fc.out_features

        bias = fc.bias is not None
        self.bias_fp = nn.Parameter(fc.bias.detach().clone(), requires_grad=False) if bias else None

        w_int, w_scale = quantize_weight_symmetric(
            fc.weight, bits=qcfg.w_bits, mode=qcfg.w_mode, ch_axis=0
        )
        self.register_buffer("w_int", w_int, persistent=True)   # int8
        self.register_buffer("w_scale", w_scale, persistent=True)  # [out_features] or scalar

        self.act_quant = make_activation_quantizer(qcfg, x_example=torch.empty(1, self.in_features))

    def _dequant_weight(self, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        wi = self.w_int.to(device=device)
        ws = self.w_scale.to(device=device).float()
        wf = wi.float()
        if ws.dim() == 0:
            w = wf * ws
        else:
            w = wf * ws.view(-1, 1)
        return w.to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # activation QDQ on input (supports [..., C])
        if hasattr(self.act_quant, "observe"):
            self.act_quant.observe(x)
        xq = self.act_quant(x)

        w = self._dequant_weight(dtype=xq.dtype, device=xq.device)
        b = self.bias_fp
        if b is not None:
            b = b.to(device=xq.device, dtype=xq.dtype)

        if xq.dim() == 2:
            return F.linear(xq, w, b)

        # flatten all leading dims
        orig_shape = xq.shape
        x2 = xq.reshape(-1, orig_shape[-1])
        y2 = F.linear(x2, w, b)
        y = y2.reshape(*orig_shape[:-1], y2.shape[-1])
        return y

    def extra_repr(self) -> str:
        return f"name={self.name}, w{self.qcfg.w_bits}a{self.qcfg.a_bits}, a_mode={self.qcfg.a_mode}"
