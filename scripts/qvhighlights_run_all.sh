#!/usr/bin/env bash
# End-to-end QVHighlights training/evaluation runner for CD-QALE.
# Typical official-val run:
#   TRAIN_JSONL=/path/highlight_train_release.jsonl \
#   VAL_JSONL=/path/highlight_val_release.jsonl \
#   VIDEO_DIR=/path/videos NUM_VIDEOS=500 VAL_NUM_VIDEOS=-1 \
#   bash scripts/qvhighlights_run_all.sh
set -euo pipefail

NUM_VIDEOS="${NUM_VIDEOS:-100}"
VAL_NUM_VIDEOS="${VAL_NUM_VIDEOS:-${NUM_VIDEOS}}"
TRAIN_JSONL="${TRAIN_JSONL:-${JSONL:-/home/zenghanzhang/cd_qale/dataset_QVHighlights/highlight_train_release.jsonl}}"
VAL_JSONL="${VAL_JSONL:-/home/zenghanzhang/cd_qale/dataset_QVHighlights/highlight_val_release.jsonl}"
VIDEO_DIR="${VIDEO_DIR:-/home/zenghanzhang/cd_qale/dataset_QVHighlights/videos}"
DATA_ROOT="${DATA_ROOT:-/home/zenghanzhang/cd_qale/verify_qvhl_train${NUM_VIDEOS}}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-${DATA_ROOT}/checkpoints}"
DEVICE="${DEVICE:-cuda}"
PRETRAIN_EPOCHS="${PRETRAIN_EPOCHS:-2}"
ROUTER_EPOCHS="${ROUTER_EPOCHS:-5}"
PRETRAIN_BATCH_SIZE="${PRETRAIN_BATCH_SIZE:-128}"
NUM_WORKERS="${NUM_WORKERS:-4}"
TOPK_RATIOS="${TOPK_RATIOS:-0.1,0.2,0.3}"

mkdir -p "${DATA_ROOT}" "${CHECKPOINT_DIR}"

TRAIN_ORACLE="${DATA_ROOT}/train_oracle_labels.json"
VAL_ORACLE="${DATA_ROOT}/val_oracle_labels.json"
EVAL_JSON="${DATA_ROOT}/step6_val_summary.json"
REPORT_SVG="${DATA_ROOT}/qvhighlights_training_report.svg"

echo "[1/5] Extract train GOP features"
python scripts/qvhighlights_extract_features.py \
  --jsonl "${TRAIN_JSONL}" \
  --video-dir "${VIDEO_DIR}" \
  --data-root "${DATA_ROOT}" \
  --max-videos "${NUM_VIDEOS}" \
  >"${DATA_ROOT}/1_extract_feature_train.log" 2>&1

if [[ -n "${VAL_JSONL}" ]]; then
  echo "[1b/5] Extract official-val GOP features"
  python scripts/qvhighlights_extract_features.py \
    --jsonl "${VAL_JSONL}" \
    --video-dir "${VIDEO_DIR}" \
    --data-root "${DATA_ROOT}" \
    --max-videos "${VAL_NUM_VIDEOS}" \
    >"${DATA_ROOT}/1b_extract_feature_val.log" 2>&1
fi

echo "[2/5] Convert train QVHighlights annotations to oracle labels"
python scripts/qvhighlights_to_oracle.py \
  --jsonl "${TRAIN_JSONL}" \
  --data-root "${DATA_ROOT}" \
  --feature-dir "${DATA_ROOT}/features" \
  --output "${TRAIN_ORACLE}" \
  --max-videos "${NUM_VIDEOS}" \
  --shuffle \
  --skip-missing-features \
  >"${DATA_ROOT}/2_convert_oracle_train.log" 2>&1
# Keep the legacy path for scripts/notebooks that still expect oracle_labels.json.
cp "${TRAIN_ORACLE}" "${DATA_ROOT}/oracle_labels.json"

if [[ -n "${VAL_JSONL}" ]]; then
  echo "[2b/5] Convert official-val annotations to oracle labels"
  python scripts/qvhighlights_to_oracle.py \
    --jsonl "${VAL_JSONL}" \
    --data-root "${DATA_ROOT}" \
    --feature-dir "${DATA_ROOT}/features" \
    --output "${VAL_ORACLE}" \
    --max-videos "${VAL_NUM_VIDEOS}" \
    --skip-missing-features \
    >"${DATA_ROOT}/2b_convert_oracle_val.log" 2>&1
else
  VAL_ORACLE="${TRAIN_ORACLE}"
fi

echo "[3/5] Train Network A + Network B"
train_cmd=(
  python scripts/qvhighlights_train_full.py
  --data-root "${DATA_ROOT}"
  --oracle-file "${TRAIN_ORACLE}"
)
if [[ -n "${VAL_JSONL}" ]]; then
  train_cmd+=(--val-oracle-file "${VAL_ORACLE}")
fi
train_cmd+=(
  --checkpoint-dir "${CHECKPOINT_DIR}"
  --device "${DEVICE}"
  --num-workers "${NUM_WORKERS}"
  --pretrain-epochs "${PRETRAIN_EPOCHS}"
  --pretrain-batch-size "${PRETRAIN_BATCH_SIZE}"
  --router-epochs "${ROUTER_EPOCHS}"
)
"${train_cmd[@]}"

echo "[4/5] Official-val Step6 evaluation + positive-GOP stats"
if [[ -n "${VAL_JSONL}" ]]; then
  EVAL_SPLIT="all"
else
  EVAL_SPLIT="val"
fi
python scripts/qvhighlights_eval_val_step6.py \
  --oracle-file "${VAL_ORACLE}" \
  --feature-dir "${DATA_ROOT}/features" \
  --checkpoint "${CHECKPOINT_DIR}/router_best_infer.pt" \
  --split "${EVAL_SPLIT}" \
  --topk-ratios "${TOPK_RATIOS}" \
  --device "${DEVICE}" \
  --output "${EVAL_JSON}" \
  >"${DATA_ROOT}/4_eval_step6.log" 2>&1

echo "[5/5] Plot training/evaluation report"
python scripts/qvhighlights_plot_report.py \
  --checkpoint-dir "${CHECKPOINT_DIR}" \
  --eval-json "${EVAL_JSON}" \
  --output "${REPORT_SVG}"\
  >"${DATA_ROOT}/5_plot_report.log" 2>&1

echo "Done. Outputs are under: ${DATA_ROOT}"
echo "Report figure: ${REPORT_SVG}"