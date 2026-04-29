#!/usr/bin/env bash
#SBATCH --job-name=sem_sf_clevrer
#SBATCH --output=semantic_slotformer_clevrer-%j.log
#SBATCH -p aisc
#SBATCH --exclude=aisct01
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --chdir=/mnt/rds/VipinRDS/VipinRDS/users/yxs1432/llm-rule-world-model

set -euo pipefail

PROJECT_DIR="/mnt/rds/VipinRDS/VipinRDS/users/yxs1432/llm-rule-world-model"
SLOTFORMER_DIR="${PROJECT_DIR}/external/slotformer/source"
NERV_DIR="${PROJECT_DIR}/external/nerv"
PARAMS="${SLOTFORMER_DIR}/slotformer/video_prediction/configs/semantic_slotformer_clevrer_params.py"
OFFICIAL_WEIGHT="${PROJECT_DIR}/external/slotformer/pretrained/slotformer_clevrer_params/model_80.pth"
INIT_WEIGHT="${PROJECT_DIR}/checkpoints/slotformer/semantic_slotformer_clevrer_init.pth"
SLOTS_ROOT="${PROJECT_DIR}/data/raw_clevrer/clevrer_slots.pkl"
CKPT_DIR="${PROJECT_DIR}/outputs/slotformer_checkpoints/semantic_slotformer_clevrer_params/models"

source "${PROJECT_DIR}/venv/bin/activate"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${SLOTFORMER_DIR}:${NERV_DIR}:${PYTHONPATH:-}"
export MPLBACKEND=Agg
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl_${SLURM_JOB_ID:-train}"
export XDG_CACHE_HOME="${SLURM_TMPDIR:-/tmp}/xdg_${SLURM_JOB_ID:-train}"
export WANDB_DIR="${SLURM_TMPDIR:-/tmp}/wandb_${SLURM_JOB_ID:-train}"
export TORCH_HOME="${SLURM_TMPDIR:-/tmp}/torch_${SLURM_JOB_ID:-train}"
export SLOTFORMER_CHECKPOINT_ROOT="${PROJECT_DIR}/outputs/slotformer_checkpoints"
mkdir -p "${MPLCONFIGDIR}" "${XDG_CACHE_HOME}" "${WANDB_DIR}" "${TORCH_HOME}" "${SLOTFORMER_CHECKPOINT_ROOT}"

if [[ ! -f "${SLOTS_ROOT}" ]]; then
  echo "Missing ${SLOTS_ROOT}"
  echo "Run scripts/submit_slotformer_clevrer_extract_slots.sh first."
  exit 1
fi

if [[ ! -f "${INIT_WEIGHT}" ]]; then
  python -u "${PROJECT_DIR}/scripts/init_semantic_slotformer_ckpt.py" \
    --source-root "${SLOTFORMER_DIR}" \
    --params "${PARAMS}" \
    --pretrained "${OFFICIAL_WEIGHT}" \
    --out "${INIT_WEIGHT}"
fi

RESUME_WEIGHT="${INIT_WEIGHT}"
shopt -s nullglob
ckpts=( "${CKPT_DIR}"/model_*.pth )
shopt -u nullglob
if ((${#ckpts[@]} > 0)); then
  RESUME_WEIGHT="$(ls -t "${CKPT_DIR}"/model_*.pth | head -n 1)"
fi
echo "[resume] using ${RESUME_WEIGHT}"

cd "${SLOTFORMER_DIR}"

MASTER_PORT=$((10000 + (${SLURM_JOB_ID:-0} % 50000)))
python -u -m torch.distributed.run \
  --standalone \
  --nnodes=1 \
  --nproc_per_node=2 \
  --master_port="${MASTER_PORT}" \
  scripts/train.py \
  --task video_prediction \
  --params "slotformer/video_prediction/configs/semantic_slotformer_clevrer_params.py" \
  --weight "${RESUME_WEIGHT}" \
  --cudnn \
  --ddp
