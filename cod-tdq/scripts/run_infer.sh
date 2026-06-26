#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

BACKBONE="${BACKBONE:-cfrn}"
DRY_RUN=0
EXTRA_ARGS=()

usage() {
  cat <<'USAGE'
Usage:
  bash scripts/run_infer.sh --backbone cfrn [--dry-run] [extra args]
  bash scripts/run_infer.sh --backbone cfrn --triton [--dry-run] [extra args]
  bash scripts/run_infer.sh --backbone escnet [--dry-run] [extra args]

Common environment overrides:
  CFRN_QUANT_CKPT, CFRN_CFG, COD_TEST_ROOT, PRED_DIR, GPU
  ESCNET_QUANT_CKPT, ESCNET_CONFIG, COD_TEST_ROOT, PRED_DIR, DEVICE
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --backbone)
      BACKBONE="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      EXTRA_ARGS+=("$@")
      break
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

print_or_run() {
  local -a cmd=("$@")
  if [[ "$DRY_RUN" == "1" ]]; then
    printf '[DryRun]'
    printf ' %q' "${cmd[@]}"
    printf '\n'
  else
    "${cmd[@]}"
  fi
}

case "$BACKBONE" in
  cfrn)
    CFRN_QUANT_CKPT="${CFRN_QUANT_CKPT:-assets/quantized_models/cfrn/our.pth}"
    CFRN_CFG="${CFRN_CFG:-configs/cfrn/main/swin_base_patch4_window12_384.yaml}"
    COD_TEST_ROOT="${COD_TEST_ROOT:-assets/datasets/cod/TestDataset/CHAMELEON}"
    PRED_DIR="${PRED_DIR:-artifacts/preds/cfrn_codtdq_CHAMELEON}"
    GPU="${GPU:-0}"
    print_or_run \
      python quantization/cfrn/tools/infer_cfrn.py \
      --quant_ckpt "$CFRN_QUANT_CKPT" \
      --cfg "$CFRN_CFG" \
      --dataset_root "$COD_TEST_ROOT" \
      --save_dir "$PRED_DIR" \
      --gpu "$GPU" \
      "${EXTRA_ARGS[@]}"
    ;;
  escnet)
    ESCNET_QUANT_CKPT="${ESCNET_QUANT_CKPT:-assets/quantized_models/escnet/our.pt}"
    ESCNET_CONFIG="${ESCNET_CONFIG:-configs/escnet/main/config.yaml}"
    COD_TEST_ROOT="${COD_TEST_ROOT:-assets/datasets/cod/TestDataset/CHAMELEON}"
    PRED_DIR="${PRED_DIR:-artifacts/preds/escnet_codtdq_CHAMELEON}"
    DEVICE="${DEVICE:-cuda:0}"
    print_or_run \
      python quantization/escnet/scripts/infer_quant_escnet.py \
      --config "$ESCNET_CONFIG" \
      --quant_ckpt "$ESCNET_QUANT_CKPT" \
      --test_dir "$COD_TEST_ROOT" \
      --pred_root "$PRED_DIR" \
      --device "$DEVICE" \
      "${EXTRA_ARGS[@]}"
    ;;
  *)
    echo "[Error] Unsupported backbone: $BACKBONE" >&2
    exit 2
    ;;
esac
