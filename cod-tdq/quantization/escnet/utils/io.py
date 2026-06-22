from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import torch

from ..quant.config import QuantConfig


def save_quant_checkpoint(
    path: str,
    model_state: Dict[str, Any],
    qcfg: QuantConfig,
    meta: Dict[str, Any],
    qcfg_override: Dict[str, Any] | None = None,
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model_state,
        "qcfg": qcfg_override if qcfg_override is not None else qcfg.to_dict(),
        "meta": meta,
    }
    torch.save(payload, str(p))


def load_quant_checkpoint(path: str) -> Tuple[Dict[str, Any], QuantConfig, Dict[str, Any]]:
    payload = torch.load(path, map_location="cpu")
    qcfg = QuantConfig.from_dict(payload["qcfg"])
    meta = payload.get("meta", {})
    return payload["model"], qcfg, meta
