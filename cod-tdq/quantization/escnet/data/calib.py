from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import torch
from torch.utils.data import DataLoader, Dataset


class RandomImageDataset(Dataset):
    def __init__(self, num_samples: int, img_size: int, seed: int = 42) -> None:
        super().__init__()
        g = torch.Generator()
        g.manual_seed(seed)
        self.x = torch.rand(num_samples, 3, img_size, img_size, generator=g)

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, idx: int):
        return self.x[idx]


def build_calib_loader(
    *,
    config_obj,
    calib_dir: Optional[str],
    img_size: int,
    batch_size: int,
    num_workers: int,
    num_samples: int,
    seed: int,
) -> DataLoader:
    """Build a calibration loader.

    Priority:
      1) Use ESCNet's `MyData` if available and calib_dir exists.
      2) Fallback to synthetic random images (still runs pipeline end-to-end).
    """
    if calib_dir and os.path.isdir(calib_dir):
        try:
            from model_sources.escnet.ESCNet_model.dataset import MyData
            ds = MyData(config_obj, calib_dir, image_size=img_size, is_train=False)
            return DataLoader(
                ds,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True,
                drop_last=False,
            )
        except Exception:
            # fallthrough to random
            pass

    ds = RandomImageDataset(num_samples=num_samples, img_size=img_size, seed=seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
