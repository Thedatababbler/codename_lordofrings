#!/usr/bin/env bash
#SBATCH --job-name=sem_sf_smoke
#SBATCH --output=semantic_slotformer_smoke-%j.log
#SBATCH -p aisc
#SBATCH --exclude=aisct01
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --chdir=/mnt/rds/VipinRDS/VipinRDS/users/yxs1432/llm-rule-world-model

set -euo pipefail

PROJECT_DIR="/mnt/rds/VipinRDS/VipinRDS/users/yxs1432/llm-rule-world-model"
SLOTFORMER_DIR="${PROJECT_DIR}/external/slotformer/source"
NERV_DIR="${PROJECT_DIR}/external/nerv"
CKPT_DIR="${PROJECT_DIR}/outputs/slotformer_checkpoints/semantic_slotformer_clevrer_params/models"
INIT_WEIGHT="${PROJECT_DIR}/checkpoints/slotformer/semantic_slotformer_clevrer_init.pth"
SLOTS_ROOT="${PROJECT_DIR}/data/raw_clevrer/clevrer_slots.pkl"

source "${PROJECT_DIR}/venv/bin/activate"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${SLOTFORMER_DIR}:${NERV_DIR}:${PYTHONPATH:-}"
export MPLBACKEND=Agg
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl_${SLURM_JOB_ID:-smoke}"
export XDG_CACHE_HOME="${SLURM_TMPDIR:-/tmp}/xdg_${SLURM_JOB_ID:-smoke}"
export WANDB_MODE=disabled
export WANDB_DIR="${SLURM_TMPDIR:-/tmp}/wandb_${SLURM_JOB_ID:-smoke}"
export TORCH_HOME="${SLURM_TMPDIR:-/tmp}/torch_${SLURM_JOB_ID:-smoke}"
mkdir -p "${MPLCONFIGDIR}" "${XDG_CACHE_HOME}" "${WANDB_DIR}" "${TORCH_HOME}"

if [[ ! -f "${SLOTS_ROOT}" ]]; then
  echo "Missing ${SLOTS_ROOT}" >&2
  exit 1
fi

RESUME_WEIGHT="${INIT_WEIGHT}"
shopt -s nullglob
ckpts=( "${CKPT_DIR}"/model_*.pth )
shopt -u nullglob
if ((${#ckpts[@]} > 0)); then
  RESUME_WEIGHT="$(ls -t "${CKPT_DIR}"/model_*.pth | head -n 1)"
fi
echo "[smoke] resume weight: ${RESUME_WEIGHT}"

cd "${SLOTFORMER_DIR}"

MASTER_PORT=$((12000 + (${SLURM_JOB_ID:-0} % 40000)))
python -u -m torch.distributed.run \
  --standalone \
  --nnodes=1 \
  --nproc_per_node=2 \
  --master_port="${MASTER_PORT}" \
  scripts/smoke_semantic_slotformer.py \
  --task video_prediction \
  --params "slotformer/video_prediction/configs/semantic_slotformer_clevrer_params.py" \
  --weight "${RESUME_WEIGHT}" \
  --ckp_path "${SLURM_TMPDIR:-/tmp}/semantic_smoke_ckpt_${SLURM_JOB_ID:-local}" \
  --cudnn \
  --ddp \
  --num_workers 0
