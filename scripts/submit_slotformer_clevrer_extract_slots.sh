#!/usr/bin/env bash
#SBATCH --job-name=sf_clevrer_slots
#SBATCH --output=slotformer_clevrer_slots-%j.log
#SBATCH -p aisc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --chdir=/mnt/rds/VipinRDS/VipinRDS/users/yxs1432/llm-rule-world-model

set -euo pipefail

PROJECT_DIR="/mnt/rds/VipinRDS/VipinRDS/users/yxs1432/llm-rule-world-model"
SLOTFORMER_DIR="${PROJECT_DIR}/external/slotformer/source"
NERV_DIR="${PROJECT_DIR}/external/nerv"
PARAMS="slotformer/base_slots/configs/stosavi_clevrer_local_params.py"
WEIGHT="../pretrained/stosavi_clevrer_params/model_12.pth"
SAVE_PATH="../../../data/raw_clevrer/clevrer_slots.pkl"

source "${PROJECT_DIR}/venv/bin/activate"
cd "${SLOTFORMER_DIR}"

export PYTHONUNBUFFERED=1
export PYTHONPATH="${SLOTFORMER_DIR}:${NERV_DIR}:${PYTHONPATH:-}"

python -u slotformer/base_slots/extract_slots.py \
  --params "${PARAMS}" \
  --weight "${WEIGHT}" \
  --save_path "${SAVE_PATH}"
