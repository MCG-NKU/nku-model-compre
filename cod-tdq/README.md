# COD-TDQ 🧊

Official code for **When W4A4 Breaks Camouflaged Object Detection: Token-Group Dual-Constraint Activation Quantization**.

COD-TDQ is a post-training quantization toolkit for camouflaged object detection (COD). This repository is the code release for the paper: it keeps the CFRN and ESCNet backbones, quantization/inference scripts, and the core Token-Group Dual-Constraint Quantization implementation used for W4A4/W4A8/W8A8 experiments.

> ### 🌐 [Explore the COD-TDQ Project Page →](https://litianqi12.github.io/cod-tdq/)
>
> Understand the W4A4 accuracy cliff, inspect the failure mechanism, compare DSTG and DCRP, and explore the paper's results visually.

## 🔗 Links

- **Project page: [litianqi12.github.io/cod-tdq →](https://litianqi12.github.io/cod-tdq/)**
- arXiv: [arXiv:2604.16855](https://arxiv.org/abs/2604.16855) ([PDF](https://arxiv.org/pdf/2604.16855))
- ECCV official page: [Coming Soon]
- Chinese paper: [PDF](./docs/zh/COD-TDQ-zh.pdf) / [TeX](./docs/zh/COD-TDQ-zh.tex)
- Chinese GitHub docs: [docs/zh/README.md](./docs/zh/README.md)
- Datasets: [cod-tdq/cod](https://huggingface.co/datasets/cod-tdq/cod)
- Model weights: [cod-tdq/cod-tdq](https://huggingface.co/cod-tdq/cod-tdq)

## ✨ Highlights

<p align="center">
  <img src="./docs/assets/failure_machnism.png" alt="Failure mechanism of naive W4A4 COD quantization" width="88%">
</p>

Naive W4A4 quantization can suppress the weak activation cues that camouflaged object detectors rely on, causing target regions to disappear after quantization.

<p align="center">
  <img src="./docs/assets/framework.png" alt="COD-TDQ framework" width="88%">
</p>

- Token-group activation quantization preserves fine-grained COD responses under low-bit inference.
- Dual constraints jointly control target-sensitive clipping and range calibration.
- The release provides a practical PTQ pipeline for CFRN/ESCNet W4A4 experiments.

## 📦 Repository Scope

This is a code-first repository. Large datasets and model checkpoints are hosted separately, while the GitHub tree focuses on reproducible source code and lightweight documentation.

The release contains:

- CFRN/CFRNet and ESCNet backbone code needed by quantization and inference.
- COD-TDQ QDQ layers, DSTG token-group activation quantization, DCRP joint constraints, calibration helpers, checkpoint export, and inference tools.
- CFRN real-quantized Triton inference operators for the released W4A4 path.
- Small wrappers for common quantization and inference commands.

## 🗂️ Directory

```text
cod-tdq/
├── assets/                         # README-only placeholder for datasets and weights
├── configs/
│   ├── cfrn/main/
│   └── escnet/main/
├── docs/
│   ├── index.html                  # publication project page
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

## ⚙️ Installation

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

## 📁 Datasets And Weights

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

The model repository separates default release checkpoints from ablation checkpoints:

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

Ablation checkpoints are available under `ablation/` in the Hugging Face model repository. Default inference examples use `cfrn/cod-tdq/our.pth` and `escnet/cod-tdq/our.pt`.

## ⚡ CFRN Real-Quantized Triton Operators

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

Enable the Triton path during CFRN quantized inference with:

```bash
CFRN_QUANT_CKPT=assets/quantized_models/cfrn/our.pth \
COD_TEST_ROOT=assets/datasets/cod/TestDataset/CHAMELEON \
PRED_DIR=artifacts/preds/cfrn_codtdq_triton_CHAMELEON \
bash scripts/run_infer.sh --backbone cfrn --triton
```

The `--triton` flag requires a CUDA GPU and a CFRN quantized checkpoint. It is
not used for FP32 inference or ESCNet inference.

## 🚀 Quantization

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

## 🔍 Inference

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

## ✅ Smoke Test

The release was checked with syntax compilation, Python entrypoint import checks, and dry-run command execution:

```bash
python -m compileall -q model_sources quantization
python -m py_compile quantization/cfrn/quantlib/triton_kernels.py quantization/cfrn/quantlib/triton_qmodules.py
python quantization/cfrn/tools/quantize_cfrn.py --help
python quantization/cfrn/tools/infer_cfrn.py --help
bash scripts/run_infer.sh --backbone cfrn --triton --dry-run
python quantization/escnet/scripts/quantize_escnet.py --help
python quantization/escnet/scripts/infer_quant_escnet.py --help
bash scripts/run_quant.sh --backbone cfrn --mode w4a4 --dry-run
bash scripts/run_quant.sh --backbone escnet --mode w4a4 --dry-run
bash scripts/run_infer.sh --backbone cfrn --dry-run
bash scripts/run_infer.sh --backbone escnet --dry-run
```

Use the non-dry-run commands after datasets and weights are prepared.

## 🧩 Extension Points

- Add a new COD backbone under `model_sources/<name>/`.
- Add model-specific quantization tools under `quantization/<name>/`.
- Reuse `quantization/escnet/quant/dstg_dcrp.py` and `quantization/cfrn/quantlib/qmodules.py` for token-group activation quantization.
- Keep large files outside Git and document download links in this README.

## 📚 Citation

If this project benefits your work, please consider citing the paper:

```bibtex
@inproceedings{li2026codtdq,
  title={When W4A4 Breaks Camouflaged Object Detection: Token-Group Dual-Constraint Activation Quantization},
  author={Li, Tianqi and Fang, Wenyu and He, Xin and Geng, Xue and Cheng, Xu and Liu, Yun},
  booktitle={Proceedings of the European Conference on Computer Vision},
  year={2026}
}
```

## 📬 Contact

For COD-TDQ questions, contact [litianqi12](https://github.com/litianqi12) (<3021210579@qq.com>).
