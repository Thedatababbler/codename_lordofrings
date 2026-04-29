#!/bin/bash
#SBATCH -p aisc
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=512G
#SBATCH --time=48:00:00
#SBATCH --gres=gpu:8
#SBATCH --job-name=baseline_cophy
#SBATCH --output=baseline_cophy-%j.log
#SBATCH --error=baseline_cophy-%j.log

# ============================================================
# LLM Rule World Model — Baseline Experiment on CoPhy
# Models: Qwen3-VL-32B (VLM) + Qwen3-32B (LLM)
#         + SD 1.5 + ControlNet(canny) for frame generation
# GPUs:   GPU 0-1 = VLM, GPU 2-3 = LLM, GPU 4 = SD+ControlNet
# ============================================================

set -euo pipefail

# ===== Environment =====
export UV_CACHE_DIR=/mnt/rds/VipinRDS/VipinRDS/users/yxs1432/.cache/.uv_cache
export HF_HOME=/mnt/rds/VipinRDS/VipinRDS/users/yxs1432/.cache/
export TRANSFORMERS_CACHE="${HF_HOME}/hub"
export TORCH_HOME="${HF_HOME}/torch"

module load CUDA/12.1

PROJECT_DIR="/mnt/rds/VipinRDS/VipinRDS/users/yxs1432/llm-rule-world-model"
VENV_DIR="${PROJECT_DIR}/venv"

cd "${PROJECT_DIR}"

# ===== Create UV virtual environment (first run) =====
if [[ ! -d "${VENV_DIR}" ]]; then
    echo "[setup] Creating UV virtual environment..."
    uv venv "${VENV_DIR}" --python 3.11
fi
source "${VENV_DIR}/bin/activate"

PYTHON_BIN="$(python3 -c 'import sys; print(sys.executable)')"
echo "[env] python: ${PYTHON_BIN}"
echo "[env] CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-<unset>}"

# ===== Install dependencies =====
echo "[setup] Installing dependencies..."
uv pip install --upgrade pip
uv pip install \
    torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# flash-attn: use pre-compiled local wheel (avoids 10+ min build from source)
FLASH_ATTN_WHEEL="/mnt/rds/VipinRDS/VipinRDS/users/yxs1432/.cache/sdists-v9/pypi/flash-attn/2.7.4.post1/gT378P1BgQQnLMfbjxtAj/flash_attn-2.7.4.post1-cp311-cp311-linux_x86_64.whl"
if [[ -f "${FLASH_ATTN_WHEEL}" ]]; then
    echo "[setup] Installing flash-attn from local wheel..."
    uv pip install "${FLASH_ATTN_WHEEL}"
else
    echo "[setup] Local wheel not found, building flash-attn from source (may take a while)..."
    uv pip install flash-attn --no-build-isolation
fi

uv pip install \
    "transformers>=4.48.0" \
    "accelerate>=1.2.0" \
    "diffusers>=0.31.0" \
    peft \
    sentencepiece \
    protobuf \
    pillow \
    numpy \
    opencv-python-headless \
    pyyaml \
    tqdm \
    torchmetrics \
    scikit-image \
    lpips \
    qwen-vl-utils

echo "[setup] Dependencies installed."

# ===== GPU info =====
echo ""
echo "=========================================="
echo "GPU Information"
echo "=========================================="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
echo ""

# ===== Hyperparameters =====
: "${CONFIG_FILE:=configs/baseline_cophy.yaml}"
: "${NUM_SAMPLES:=50}"
: "${NUM_STEPS:=10}"
: "${OUTPUT_DIR:=outputs/baseline_cophy_$(date +%Y%m%d_%H%M%S)}"

echo "=========================================="
echo "Experiment Configuration"
echo "=========================================="
echo "CONFIG: ${CONFIG_FILE}"
echo "NUM_SAMPLES: ${NUM_SAMPLES}"
echo "NUM_STEPS: ${NUM_STEPS}"
echo "OUTPUT_DIR: ${OUTPUT_DIR}"
echo "HF_HOME: ${HF_HOME}"
echo "=========================================="

# ===== Pre-download models (avoids timeout during experiment) =====
echo ""
echo "[download] Pre-downloading models (if not cached)..."

python3 -c "
from huggingface_hub import snapshot_download
import os, sys

models = [
    'Qwen/Qwen3-VL-32B-Instruct',
    'Qwen/Qwen3-32B',
    'stable-diffusion-v1-5/stable-diffusion-v1-5',
    'lllyasviel/control_v11p_sd15_canny',
]
for m in models:
    try:
        print(f'  Checking {m}...')
        snapshot_download(m, local_files_only=True)
        print(f'  ✓ {m} already cached')
    except Exception:
        print(f'  ↓ Downloading {m}...')
        try:
            snapshot_download(m)
            print(f'  ✓ {m} downloaded')
        except Exception as e:
            print(f'  ✗ {m} failed: {e}', file=sys.stderr)
"

echo "[download] Model check complete."
echo ""

# ===== Run Experiment =====
echo "=========================================="
echo "Starting Baseline Experiment"
echo "=========================================="

python3 scripts/run_baseline_experiment.py \
    --config "${CONFIG_FILE}" \
    --num_samples "${NUM_SAMPLES}" \
    --num_steps "${NUM_STEPS}" \
    --output_dir "${OUTPUT_DIR}" \
    --log_level INFO

EXIT_CODE=$?

echo ""
echo "=========================================="
echo "Experiment finished with exit code: ${EXIT_CODE}"
echo "Results: ${OUTPUT_DIR}"
echo "=========================================="

# ===== Print summary if available =====
if [[ -f "${OUTPUT_DIR}/summary.json" ]]; then
    echo ""
    echo "===== Summary ====="
    python3 -c "
import json
with open('${OUTPUT_DIR}/summary.json') as f:
    s = json.load(f)
print(f'Samples: {s[\"num_samples\"]}')
print(f'Avg violations: {s[\"avg_physics_violations\"]:.1f}')
print(f'Avg time/sample: {s[\"avg_time_per_sample_sec\"]:.1f}s')
for k, v in s.get('metrics', {}).items():
    print(f'  {k}: {v:.4f}')
"
fi

exit ${EXIT_CODE}
