#!/bin/bash
#SBATCH -p aisc
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=320G
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:4
#SBATCH --job-name=m5v2_multi
#SBATCH --output=m5v2_multi-%j.log
#SBATCH --error=m5v2_multi-%j.log

# ============================================================
# M5v2 Multi-Anchor Test
# 3 videos × 3 anchors (30, 50, 70) × 5 rollout steps
# 30-frame context window, 512px resolution
# GPU 0-1 → VLM, GPU 2-3 → LLM
# ============================================================

set -euo pipefail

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

# Pre-download models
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

# Config: VLM on GPU 0-1, LLM on GPU 2-3
cat > /tmp/m5v2_multi_config.yaml << 'YAML_EOF'
experiment:
  name: "m5v2_multi_anchor_test"
  dataset: "cophy"
  data_root: "data/processed/cophy3"
  scenario: "ballsCF"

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

OUTPUT_DIR="outputs/m5v2_multi_$(date +%Y%m%d_%H%M%S)"

echo "=========================================="
echo "M5v2 Multi-Anchor Test"
echo "  Samples: 3"
echo "  Anchors: 30, 50, 70"
echo "  Steps/anchor: 5 (autoregressive)"
echo "  Context window: 30 frames"
echo "  Resolution: 512px"
echo "  VLM: Qwen3-VL-32B (GPU 0-1)"
echo "  LLM: Qwen3-32B (GPU 2-3)"
echo "  Output: ${OUTPUT_DIR}"
echo "=========================================="

python3 scripts/test_m5v2_multi_anchor.py \
    --config /tmp/m5v2_multi_config.yaml \
    --data_root "data/processed/cophy3" \
    --num_samples 3 \
    --num_steps 5 \
    --anchors 30 50 70 \
    --output_dir "${OUTPUT_DIR}" \
    --seed 42 \
    --log_level INFO

EXIT_CODE=$?

echo ""
echo "=========================================="
echo "M5v2 multi-anchor test finished (exit: ${EXIT_CODE})"
echo "Results: ${OUTPUT_DIR}"
echo "=========================================="

exit ${EXIT_CODE}
