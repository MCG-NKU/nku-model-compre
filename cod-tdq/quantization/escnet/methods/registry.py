from __future__ import annotations

from typing import Callable, Dict

import torch.nn as nn

from ..quant.config import QuantConfig
from ..quant.prepare import wrap_model_inplace


def prepare_ptq_qdq(model: nn.Module, qcfg: QuantConfig):
    """COD-TDQ QDQ wrapper for Conv2d/Linear modules."""
    return wrap_model_inplace(model, qcfg)


METHODS: Dict[str, Callable[[nn.Module, QuantConfig], object]] = {
    "ptq_qdq": prepare_ptq_qdq,
}
