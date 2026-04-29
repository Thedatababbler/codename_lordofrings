#!/bin/bash
#SBATCH -p aisc
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:2
#SBATCH --job-name=m3_test
#SBATCH --output=m3_test-%j.log
#SBATCH --error=m3_test-%j.log

# ============================================================
# M3 Multi-Frame VLM Prediction Accuracy Test
# Only needs VLM (Qwen3-VL-32B) on 2 GPUs — no LLM or SVD.
# Tests 10 samples × 3 window sizes × 5 eval points = 150 VLM calls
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

# Only install VLM-related deps (lighter than full experiment)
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

# Pre-download VLM only
python3 -c "
from huggingface_hub import snapshot_download
m = 'Qwen/Qwen3-VL-32B-Instruct'
try:
    snapshot_download(m, local_files_only=True)
    print(f'  OK {m}')
except:
    snapshot_download(m)
    print(f'  DL {m}')
"

# ===== Create VLM-only config =====
# We override max_memory to use only the 2 allocated GPUs (mapped to 0,1)
cat > /tmp/m3_test_vlm_config.yaml << 'YAML_EOF'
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
YAML_EOF

OUTPUT_DIR="outputs/m3_multiframe_test_$(date +%Y%m%d_%H%M%S)"

echo "=========================================="
echo "M3 Multi-Frame VLM Test"
echo "  Window sizes: 10, 20, 30"
echo "  Samples: 10"
echo "  Eval frames: 30, 50, 75, 100, 120"
echo "  Output: ${OUTPUT_DIR}"
echo "=========================================="

python3 scripts/test_m3_multiframe.py \
    --data_root "data/processed/cophy3" \
    --config /tmp/m3_test_vlm_config.yaml \
    --window_sizes 10 20 30 \
    --num_samples 10 \
    --eval_frames 30 50 75 100 120 \
    --output_dir "${OUTPUT_DIR}" \
    --seed 42 \
    --log_level INFO

EXIT_CODE=$?

echo ""
echo "=========================================="
echo "M3 test finished (exit code: ${EXIT_CODE})"
echo "Results: ${OUTPUT_DIR}"
echo "=========================================="

exit ${EXIT_CODE}
