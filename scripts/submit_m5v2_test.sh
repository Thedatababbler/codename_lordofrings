#!/bin/bash
#SBATCH -p aisc
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=320G
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:4
#SBATCH --job-name=m5v2_test
#SBATCH --output=m5v2_test-%j.log
#SBATCH --error=m5v2_test-%j.log

# ============================================================
# M5v2 Autoregressive LLM Pipeline Test
# Pure LLM prediction quality — no image generation.
#   GPU 0-1 → VLM (Qwen3-VL-32B, M1/M2/M3)
#   GPU 2-3 → LLM (Qwen3-32B, M5v2 autoregressive rollout)
# 5 samples × 10 steps = 50 LLM calls + 5 VLM sessions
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
cat > /tmp/m5v2_test_config.yaml << 'YAML_EOF'
experiment:
  name: "m5v2_autoregressive_test"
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

OUTPUT_DIR="outputs/m5v2_test_$(date +%Y%m%d_%H%M%S)"

echo "=========================================="
echo "M5v2 Autoregressive LLM Pipeline Test"
echo "  Samples: 5"
echo "  Steps/sample: 10 (autoregressive)"
echo "  VLM: Qwen3-VL-32B (GPU 0-1)"
echo "  LLM: Qwen3-32B (GPU 2-3)"
echo "  No image generation"
echo "  Output: ${OUTPUT_DIR}"
echo "=========================================="

python3 scripts/test_m5v2_pipeline.py \
    --config /tmp/m5v2_test_config.yaml \
    --data_root "data/processed/cophy3" \
    --num_samples 5 \
    --num_steps 10 \
    --output_dir "${OUTPUT_DIR}" \
    --seed 42 \
    --log_level INFO

EXIT_CODE=$?

echo ""
echo "=========================================="
echo "M5v2 test finished (exit code: ${EXIT_CODE})"
echo "Results: ${OUTPUT_DIR}"
echo "=========================================="

if [[ -f "${OUTPUT_DIR}/summary.json" ]]; then
    echo ""
    echo "===== Summary ====="
    python3 -c "
import json
with open('${OUTPUT_DIR}/summary.json') as f:
    s = json.load(f)
print(f'Samples: {s[\"num_samples\"]}')
print(f'Overall L2: {s[\"overall_l2_mean\"]:.4f} ± {s[\"overall_l2_std\"]:.4f}')
print(f'Overall Dir Acc: {s[\"overall_dir_acc_mean\"]*100:.1f}%')
print()
print('Per-step L2 progression:')
for k in sorted(s['per_step_l2'].keys(), key=int):
    l2 = s['per_step_l2'][k]
    da = s['per_step_dir_acc'].get(k, 0)
    print(f'  Step {k}: L2={l2:.4f} ({l2*512:.1f}px)  Dir={da*100:.1f}%')
"
fi

exit ${EXIT_CODE}
