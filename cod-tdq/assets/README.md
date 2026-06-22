# Assets

Large files are not committed to GitHub.

Expected local layout:

```text
assets/
├── datasets/cod/
│   ├── TrainValDataset/{Imgs,GT,Edge}
│   └── TestDataset/{CHAMELEON,CAMO,COD10K,NC4K}/{Imgs,GT}
├── model_weights/
│   ├── cfrn/Net_epoch_best.pth
│   └── escnet/epoch_120.pth
└── quantized_models/
    ├── cfrn/our.pth
    └── escnet/our.pt
```

Download links:

- Datasets: [Hugging Face Dataset: cod-tdq/cod](https://huggingface.co/datasets/cod-tdq/cod)
- Model weights: [Hugging Face Model: cod-tdq/cod-tdq](https://huggingface.co/cod-tdq/cod-tdq)

The dataset repository is organized as `Dataset/TrainValDataset` and
`Dataset/TestDataset`. Move or symlink those directories into
`assets/datasets/cod/`.

The model repository contains:

```text
cfrn/fp32/Net_epoch_best.pth
cfrn/cod-tdq/our.pth
escnet/fp32/epoch_120.pth
escnet/cod-tdq/our.pt
ablation/cfrn/cfrn_per_tensor_tuned.pth
ablation/cfrn/cfrn_dstg_only_tuned.pth
ablation/cfrn/cfrn_dcrp_only_tuned.pth
ablation/escnet/escnet_per_tensor_tuned.pt
ablation/escnet/escnet_dstg_only_tuned.pt
ablation/escnet/escnet_dcrp_only_tuned.pt
```

Place them under the expected local layout shown above before running the
quantization or inference scripts.

The files under `ablation/` are optional NC4K ablation checkpoints. They are
provided for reproduction and analysis of per-tensor, DSTG-only and DCRP-only
variants, not as the default COD-TDQ inference checkpoints.
