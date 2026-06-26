# COD-TDQ

Official code for **When W4A4 Breaks Camouflaged Object Detection: Token-Group Dual-Constraint Activation Quantization**.

COD-TDQ is a post-training quantization toolkit for camouflaged object detection (COD). This open-source release keeps the CFRN and ESCNet backbones plus the core Token-Group Dual-Constraint Quantization implementation used for W4A4/W4A8/W8A8 quantization and inference.

## Links

- Project page / UI: [docs/index.html](./docs/index.html)
- arXiv: [arXiv:2604.16855](https://arxiv.org/abs/2604.16855) ([PDF](https://arxiv.org/pdf/2604.16855))
- ECCV official page: [Coming Soon]
- Chinese paper: [Coming Soon]
- Chinese GitHub docs: [docs/zh/README.md](./docs/zh/README.md)
- Datasets: [cod-tdq/cod](https://huggingface.co/datasets/cod-tdq/cod)
- Model weights: [cod-tdq/cod-tdq](https://huggingface.co/cod-tdq/cod-tdq)

## Open-Source Scope

Included:

- CFRN/CFRNet backbone code needed by quantization and inference.
- ESCNet backbone code needed by quantization and inference.
- COD-TDQ core implementation: QDQ layers, DSTG token-group activation quantization, DCRP joint constraints, calibration helpers, quantization export, and inference.
- CFRN real-quantized Triton inference operators for the released W4A4 path.

Not included:

- Comparison-method experiment code.
- Ablation experiment code.
- Parameter-analysis, statistics, visualization, rebuttal, benchmark, and auxiliary scripts.
- ESCNet Triton operators and native int4/CUTLASS prototype experiments.
- Large datasets, FP32 checkpoints, and quantized weights.

## Directory

```text
cod-tdq/
├── assets/                         # README-only placeholder for datasets and weights
├── configs/
│   ├── cfrn/main/
│   └── escnet/main/
├── docs/
│   ├── index.html                  # lightweight project page placeholder
│   └── zh/README.md                # Chinese documentation
├── model_sources/
│   ├── cfrn/                       # CFRN backbone
│   └── escnet/                     # ESCNet backbone
├── quantization/
│   ├── cfrn/                       # CFRN COD-TDQ implementation and tools
│   └── escnet/                     # ESCNet COD-TDQ implementation and tools
├── scripts/
│   ├── run_quant.sh
│   └── run_infer.sh
├── environment.yml
├── requirements.txt
└── setup.py
```

## Installation

```bash
cd cod-tdq
conda env create -f environment.yml
conda activate cod-tdq
python -m pip install -e .
```

If you install PyTorch manually, choose the wheel matching your CUDA driver first, then run:

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Datasets And Weights

Large files are intentionally excluded from Git. Put files under:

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

Recommended hosting:

- Datasets: Hugging Face Dataset, Google Drive, or Baidu Netdisk.
- Model weights: Hugging Face Hub, Google Drive, Baidu Netdisk, or GitHub Release if the files are small enough.

Current links:

| Resource | Link | Notes |
| --- | --- | --- |
| COD datasets | [Hugging Face Dataset: cod-tdq/cod](https://huggingface.co/datasets/cod-tdq/cod) | TrainValDataset plus CHAMELEON, CAMO, COD10K and NC4K test sets. |
| Model weights | [Hugging Face Model: cod-tdq/cod-tdq](https://huggingface.co/cod-tdq/cod-tdq) | CFRN/ESCNet FP32 checkpoints and COD-TDQ quantized checkpoints. |

The model repository separates default release checkpoints from ablation
checkpoints:

```text
cfrn/fp32/Net_epoch_best.pth
cfrn/cod-tdq/our.pth
escnet/fp32/epoch_120.pth
escnet/cod-tdq/our.pt
ablation/
├── cfrn/{cfrn_per_tensor_tuned.pth,cfrn_dstg_only_tuned.pth,cfrn_dcrp_only_tuned.pth}
├── escnet/{escnet_per_tensor_tuned.pt,escnet_dstg_only_tuned.pt,escnet_dcrp_only_tuned.pt}
├── reports/{final_manifest.json,final_results.md}
└── SHA256SUMS
```

The `ablation/` checkpoints are tuned PTQ candidates from the full NC4K
ablation reproduction run. They are provided for analysis and should not replace
the default COD-TDQ checkpoints in normal inference examples.

NC4K ablation summary:

| Model | Variant | Target S | Achieved S | wF | Em | maxF | MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CFRN | Per-tensor | 0.4120 | 0.4065 | 0.0925 | 0.5126 | 0.1847 | 0.2093 |
| CFRN | DSTG only | 0.4580 | 0.4510 | 0.1803 | 0.5322 | 0.2406 | 0.2700 |
| CFRN | DCRP only | 0.4330 | 0.4353 | 0.1737 | 0.5042 | 0.2277 | 0.3065 |
| ESCNet | Per-tensor | 0.5810 | 0.5966 | 0.3775 | 0.5477 | 0.4481 | 0.1110 |
| ESCNet | DSTG only | 0.6080 | 0.6170 | 0.4157 | 0.5790 | 0.4883 | 0.1055 |
| ESCNet | DCRP only | 0.7630 | 0.7708 | 0.6839 | 0.8053 | 0.7436 | 0.0621 |

## CFRN Real-Quantized Triton Operators

The public release includes the CFRN real-quantized Triton inference path only:

- `quantization/cfrn/quantlib/triton_kernels.py`
- `quantization/cfrn/quantlib/triton_qmodules.py`

This path replaces CFRN `QuantLinear` and supported 1x1 `QuantConv2d` modules
with Triton integer GEMM kernels after loading a quantized checkpoint. It keeps
non-supported layers on the existing cached/fallback path and does not publish
ESCNet Triton or native int4 prototype code.

Install Triton separately when using this path:

```bash
python -m pip install triton
```

The recovered CFRN runtime table used for the public operator release is in
[`docs/RECOVERED_CFRN_RUNTIME_TABLE.md`](./docs/RECOVERED_CFRN_RUNTIME_TABLE.md).

## Quantization

CFRN:

```bash
bash scripts/run_quant.sh --backbone cfrn --mode w4a4
```

ESCNet:

```bash
bash scripts/run_quant.sh --backbone escnet --mode w4a4
```

Common overrides:

```bash
CFRN_CKPT=assets/model_weights/cfrn/Net_epoch_best.pth \
COD_TRAIN_ROOT=assets/datasets/cod/TrainValDataset \
bash scripts/run_quant.sh --backbone cfrn --mode w4a4
```

```bash
ESCNET_CKPT=assets/model_weights/escnet/epoch_120.pth \
ESCNET_CALIB_DIR=assets/datasets/cod/TrainValDataset \
bash scripts/run_quant.sh --backbone escnet --mode w4a4
```

## Inference

CFRN:

```bash
bash scripts/run_infer.sh --backbone cfrn
```

ESCNet:

```bash
bash scripts/run_infer.sh --backbone escnet
```

Common overrides:

```bash
CFRN_QUANT_CKPT=assets/quantized_models/cfrn/our.pth \
COD_TEST_ROOT=assets/datasets/cod/TestDataset/CHAMELEON \
PRED_DIR=artifacts/preds/cfrn_codtdq_CHAMELEON \
bash scripts/run_infer.sh --backbone cfrn
```

```bash
ESCNET_QUANT_CKPT=assets/quantized_models/escnet/our.pt \
COD_TEST_ROOT=assets/datasets/cod/TestDataset/CHAMELEON \
PRED_DIR=artifacts/preds/escnet_codtdq_CHAMELEON \
bash scripts/run_infer.sh --backbone escnet
```

## Smoke Test

The release was checked with syntax compilation, Python entrypoint import checks, and dry-run command execution:

```bash
python -m compileall -q model_sources quantization
python -m py_compile quantization/cfrn/quantlib/triton_kernels.py quantization/cfrn/quantlib/triton_qmodules.py
python quantization/cfrn/tools/quantize_cfrn.py --help
python quantization/cfrn/tools/infer_cfrn.py --help
python quantization/escnet/scripts/quantize_escnet.py --help
python quantization/escnet/scripts/infer_quant_escnet.py --help
bash scripts/run_quant.sh --backbone cfrn --mode w4a4 --dry-run
bash scripts/run_quant.sh --backbone escnet --mode w4a4 --dry-run
bash scripts/run_infer.sh --backbone cfrn --dry-run
bash scripts/run_infer.sh --backbone escnet --dry-run
```

Use the non-dry-run commands after datasets and weights are prepared.

## Extension Points

- Add a new COD backbone under `model_sources/<name>/`.
- Add model-specific quantization tools under `quantization/<name>/`.
- Reuse `quantization/escnet/quant/dstg_dcrp.py` and `quantization/cfrn/quantlib/qmodules.py` for token-group activation quantization.
- Keep large files outside Git and document download links in this README.

## Citation

If this project benefits your work, please consider citing the paper:

```bibtex
@inproceedings{li2026codtdq,
  title={When W4A4 Breaks Camouflaged Object Detection: Token-Group Dual-Constraint Activation Quantization},
  author={Li, Tianqi and Fang, Wenyu and He, Xin and Geng, Xue and Cheng, Xu and Liu, Yun},
  booktitle={Proceedings of the European Conference on Computer Vision},
  year={2026}
}
```

## Contact

For COD-TDQ questions, contact [litianqi12](https://github.com/litianqi12) (<3021210579@qq.com>).
