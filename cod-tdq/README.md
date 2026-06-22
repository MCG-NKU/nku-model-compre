# COD-TDQ

Official code for **When W4A4 Breaks Camouflaged Object Detection: Token-Group Dual-Constraint Activation Quantization**.

COD-TDQ is a post-training quantization toolkit for camouflaged object detection (COD). This open-source release keeps the CFRN and ESCNet backbones plus the core Token-Group Dual-Constraint Quantization implementation used for W4A4/W4A8/W8A8 quantization and inference.

## Links

- arXiv: [arXiv:2604.16855](https://arxiv.org/abs/2604.16855) ([PDF](https://arxiv.org/pdf/2604.16855))
- ECCV official page: [Coming Soon]
- Chinese paper: [Coming Soon]
- Chinese GitHub docs: [docs/zh/README.md](./docs/zh/README.md)
- Project page / UI: [docs/index.html](./docs/index.html)
- Datasets: [cod-tdq/cod](https://huggingface.co/datasets/cod-tdq/cod)
- Model weights: [cod-tdq/cod-tdq](https://huggingface.co/cod-tdq/cod-tdq)

## Open-Source Scope

Included:

- CFRN/CFRNet backbone code needed by quantization and inference.
- ESCNet backbone code needed by quantization and inference.
- COD-TDQ core implementation: QDQ layers, DSTG token-group activation quantization, DCRP joint constraints, calibration helpers, quantization export, and inference.

Not included:

- Comparison-method experiment code.
- Ablation experiment code.
- Parameter-analysis, statistics, visualization, rebuttal, benchmark, and auxiliary scripts.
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

Until the ECCV proceedings page is available, please cite the arXiv version:

```bibtex
@article{li2026codtdq,
  title={When W4A4 Breaks Camouflaged Object Detection: Token-Group Dual-Constraint Activation Quantization},
  author={Li, Tianqi and Fang, Wenyu and He, Xin and Geng, Xue and Cheng, Xu and Liu, Yun},
  journal={arXiv preprint arXiv:2604.16855},
  year={2026},
  eprint={2604.16855},
  archivePrefix={arXiv},
  primaryClass={cs.CV}
}
```

## Contact

For COD-TDQ questions, contact [litianqi12](https://github.com/litianqi12) (<3021210579@qq.com>).
