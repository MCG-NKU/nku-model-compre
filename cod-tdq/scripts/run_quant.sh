#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

BACKBONE="${BACKBONE:-cfrn}"
MODE="${MODE:-w4a4}"
RECIPE="${RECIPE:-legacy_our}"
DRY_RUN=0
EXTRA_ARGS=()

usage() {
  cat <<'USAGE'
Usage:
  bash scripts/run_quant.sh --backbone cfrn --mode w4a4 [--dry-run] [extra args]
  bash scripts/run_quant.sh --backbone escnet --mode w4a4 [--dry-run] [extra args]

Common environment overrides:
  CFRN_CKPT, CFRN_CFG, COD_TRAIN_ROOT, CFRN_OUT
  ESCNET_CKPT, ESCNET_CONFIG, ESCNET_CALIB_DIR, ESCNET_OUT, DEVICE
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --backbone)
      BACKBONE="$2"
      shift 2
      ;;
    --mode)
      MODE="$2"
      shift 2
      ;;
    --recipe)
      RECIPE="$2"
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

case "$MODE" in
  w8a8) W_BITS=8; A_BITS=8 ;;
  w4a8) W_BITS=4; A_BITS=8 ;;
  w4a4) W_BITS=4; A_BITS=4 ;;
  *)
    echo "[Error] Unsupported mode: $MODE" >&2
    exit 2
    ;;
esac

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
    CFRN_CKPT="${CFRN_CKPT:-assets/model_weights/cfrn/Net_epoch_best.pth}"
    CFRN_CFG="${CFRN_CFG:-configs/cfrn/main/swin_base_patch4_window12_384.yaml}"
    COD_TRAIN_ROOT="${COD_TRAIN_ROOT:-assets/datasets/cod/TrainValDataset}"
    CFRN_OUT="${CFRN_OUT:-artifacts/checkpoints/cfrn_${RECIPE}_${MODE}}"
    print_or_run \
      python quantization/cfrn/tools/quantize_cfrn.py \
      --recipe "$RECIPE" \
      --quant_mode "$MODE" \
      --ckpt "$CFRN_CKPT" \
      --cfg "$CFRN_CFG" \
      --dataset_root "$COD_TRAIN_ROOT" \
      --out "$CFRN_OUT" \
      "${EXTRA_ARGS[@]}"
    ;;
  escnet)
    ESCNET_CONFIG="${ESCNET_CONFIG:-configs/escnet/main/config.yaml}"
    ESCNET_CKPT="${ESCNET_CKPT:-assets/model_weights/escnet/epoch_120.pth}"
    ESCNET_CALIB_DIR="${ESCNET_CALIB_DIR:-assets/datasets/cod/TrainValDataset}"
    ESCNET_OUT="${ESCNET_OUT:-artifacts/checkpoints/escnet_${RECIPE}_${MODE}.pt}"
    DEVICE="${DEVICE:-cuda:0}"
    print_or_run \
      python quantization/escnet/scripts/quantize_escnet.py \
      --config "$ESCNET_CONFIG" \
      --ckpt "$ESCNET_CKPT" \
      --out "$ESCNET_OUT" \
      --recipe "$RECIPE" \
      --method ptq_qdq \
      --w_bits "$W_BITS" \
      --a_bits "$A_BITS" \
      --a_mode per_token_group \
      --w_mode per_channel \
      --group_size 32 \
      --dcrp_tau 1.0 \
      --dcrp_zero_ratio 0.02 \
      --calib_dir "$ESCNET_CALIB_DIR" \
      --device "$DEVICE" \
      "${EXTRA_ARGS[@]}"
    ;;
  *)
    echo "[Error] Unsupported backbone: $BACKBONE" >&2
    exit 2
    ;;
esac
