#!/bin/bash
#SBATCH -p aisc
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=320G
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:4
#SBATCH --output=m5v2_worker%a-%j.log
#SBATCH --error=m5v2_worker%a-%j.log

# Usage: sbatch submit_m5v2_worker.sh <worker_id> <num_workers> <output_dir>

set -euo pipefail

WORKER_ID="${1:-0}"
NUM_WORKERS="${2:-2}"
OUTPUT_DIR="${3:-outputs/m5v2_full}"

#SBATCH --job-name=m5v2_w${WORKER_ID}

export UV_CACHE_DIR=/mnt/rds/VipinRDS/VipinRDS/users/yxs1432/.cache/.uv_cache
export HF_HOME=/mnt/rds/VipinRDS/VipinRDS/users/yxs1432/.cache/
export TRANSFORMERS_CACHE="${HF_HOME}/hub"
export TORCH_HOME="${HF_HOME}/torch"

module load CUDA/12.1

PROJECT_DIR="/mnt/rds/VipinRDS/VipinRDS/users/yxs1432/llm-rule-world-model"
VENV_DIR="${PROJECT_DIR}/venv"

cd "${PROJECT_DIR}"

if [[ ! -d "${VENV_DIR}" ]]; then
    uv venv "${VENV_DIR}" --python 3.11
fi
source "${VENV_DIR}/bin/activate"

echo "[Worker ${WORKER_ID}/${NUM_WORKERS}]"
echo "[env] python: $(python3 -c 'import sys; print(sys.executable)')"
echo "[env] CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-<unset>}"

echo "[setup] Installing dependencies..."
uv pip install --upgrade pip
uv pip install \
    torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

FLASH_ATTN_WHEEL="/mnt/rds/VipinRDS/VipinRDS/users/yxs1432/.cache/sdists-v9/pypi/flash-attn/2.7.4.post1/gT378P1BgQQnLMfbjxtAj/flash_attn-2.7.4.post1-cp311-cp311-linux_x86_64.whl"
if [[ -f "${FLASH_ATTN_WHEEL}" ]]; then
    uv pip install "${FLASH_ATTN_WHEEL}"
else
    uv pip install flash-attn --no-build-isolation
fi

uv pip install \
    "transformers>=4.48.0" \
    "accelerate>=1.2.0" \
    peft sentencepiece protobuf pillow numpy \
    pyyaml tqdm qwen-vl-utils

echo "[setup] Done."
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
echo ""

python3 -c "
from huggingface_hub import snapshot_download
for m in ['Qwen/Qwen3-VL-32B-Instruct', 'Qwen/Qwen3-32B']:
    try:
        snapshot_download(m, local_files_only=True)
        print(f'  OK {m}')
    except:
        snapshot_download(m)
        print(f'  DL {m}')
"

# VLM → GPU 0-1, LLM → GPU 2-3 (within this job's 4 GPUs)
cat > /tmp/m5v2_full_w${WORKER_ID}.yaml << 'YAML_EOF'
experiment:
  name: "m5v2_full_eval"

vlm:
  mode: "local"
  local:
    model_name: "Qwen/Qwen3-VL-32B-Instruct"
    torch_dtype: "bfloat16"
    device_map: "auto"
    max_memory:
      0: "75GiB"
      1: "75GiB"
    attn_implementation: "flash_attention_2"
    max_new_tokens: 4096
    temperature: 0.1

llm:
  mode: "local"
  local:
    model_name: "Qwen/Qwen3-32B"
    torch_dtype: "bfloat16"
    device_map: "auto"
    max_memory:
      2: "75GiB"
      3: "75GiB"
    attn_implementation: "flash_attention_2"
    max_new_tokens: 4096
    temperature: 0.2
YAML_EOF

echo "=========================================="
echo "M5v2 Full Eval — Worker ${WORKER_ID}/${NUM_WORKERS}"
echo "  10 videos total, split across ${NUM_WORKERS} workers"
echo "  Anchors: 30, 50, 70"
echo "  Steps: 10 (report @5 and @10)"
echo "  Context: 30 frames, 512px"
echo "  Output: ${OUTPUT_DIR}"
echo "=========================================="

python3 scripts/test_m5v2_full.py \
    --config /tmp/m5v2_full_w${WORKER_ID}.yaml \
    --data_root "data/processed/cophy3" \
    --total_samples 10 \
    --num_steps 10 \
    --anchors 30 50 70 \
    --output_dir "${OUTPUT_DIR}" \
    --worker_id ${WORKER_ID} \
    --num_workers ${NUM_WORKERS} \
    --seed 42 \
    --log_level INFO

echo ""
echo "Worker ${WORKER_ID} finished (exit: $?)"
