from __future__ import annotations

from typing import Iterable, Optional

import torch
import torch.nn as nn


@torch.no_grad()
def run_calibration(
    model: nn.Module,
    data_loader: Iterable,
    *,
    device: torch.device,
    num_batches: int,
) -> None:
    """Run a few batches to collect activation statistics (for static modes).

    For dynamic per-token-group quant, this is effectively a warmup/no-op but kept
    to satisfy the build->prepare->calibrate->export pipeline.
    """
    model.eval()

    it = iter(data_loader)
    for i in range(num_batches):
        try:
            batch = next(it)
        except StopIteration:
            break

        # Supports datasets that return (img, label, ...) like ESCNet's MyData.
        if isinstance(batch, (list, tuple)):
            x = batch[0]
        else:
            x = batch

        x = x.to(device, non_blocking=True)
        _ = model(x)
