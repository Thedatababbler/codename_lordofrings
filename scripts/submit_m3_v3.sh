#!/bin/bash
#SBATCH -p aisc
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:2
#SBATCH --job-name=m3_v3
#SBATCH --output=m3_v3-%j.log
#SBATCH --error=m3_v3-%j.log

# ============================================================
# M3 V3 Test: Direction from position delta + directional correction
#   - VLM outputs position_norm (last frame) AND position_norm_first (first frame)
#   - Direction computed from position delta (expected 67% → ~98%+)
#   - Position corrected +0.08 along motion direction (expected L2 -14%)
#   - Compare: direction_vlm vs direction_derived, raw L2 vs corrected L2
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

cat > /tmp/m3_v3_vlm_config.yaml << 'YAML_EOF'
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

OUTPUT_DIR="outputs/m3_test_v3_$(date +%Y%m%d_%H%M%S)"

echo "=========================================="
echo "M3 V3 Test — Direction from pos delta + correction"
echo "  Key changes vs V2:"
echo "    1. VLM outputs position_norm + position_norm_first"
echo "    2. Direction computed from delta (not VLM visual guess)"
echo "    3. Position corrected +0.08 along motion direction"
echo "  Resolutions: 512 (best from v2)"
echo "  Window size: 30"
echo "  Samples: 10"
echo "  Eval frames: 30, 50, 75, 100, 120"
echo "  Output: ${OUTPUT_DIR}"
echo "=========================================="

python3 scripts/test_m3_v2.py \
    --data_root "data/processed/cophy3" \
    --config /tmp/m3_v3_vlm_config.yaml \
    --resolutions 512 \
    --window_size 30 \
    --num_samples 10 \
    --eval_frames 30 50 75 100 120 \
    --output_dir "${OUTPUT_DIR}" \
    --seed 42 \
    --log_level INFO

EXIT_CODE=$?

echo ""
echo "=========================================="
echo "M3 V3 test finished (exit code: ${EXIT_CODE})"
echo "Results: ${OUTPUT_DIR}"
echo "=========================================="

if [[ ${EXIT_CODE} -eq 0 && -f "${OUTPUT_DIR}/m3_v2_results.json" ]]; then
    echo ""
    echo "=========================================="
    echo "Quick direction comparison:"
    echo "=========================================="
    python3 -c "
import json, numpy as np

with open('${OUTPUT_DIR}/m3_v2_results.json') as f:
    data = json.load(f)

for res, rdata in data.get('per_resolution', {}).items():
    agg = rdata.get('aggregate', {})
    details = rdata.get('details', [])

    dir_vlm = agg.get('direction_vlm_accuracy_mean_mean', agg.get('direction_vlm_accuracy_mean', 0))
    dir_der = agg.get('direction_derived_accuracy_mean_mean', agg.get('direction_derived_accuracy_mean', 0))
    l2_raw = agg.get('norm_l2_all_mean', 0)
    l2_corr = agg.get('corrected_l2_all_mean', 0)

    print(f'Resolution {res}px:')
    print(f'  Direction (VLM visual):  {dir_vlm*100:.1f}%')
    print(f'  Direction (pos delta):   {dir_der*100:.1f}%')
    print(f'  L2 raw:                  {l2_raw:.4f} ({l2_raw*int(res):.1f}px)')
    print(f'  L2 corrected (+0.08):    {l2_corr:.4f} ({l2_corr*int(res):.1f}px)')
    if l2_raw > 0:
        print(f'  L2 improvement:          {(1-l2_corr/l2_raw)*100:+.1f}%')
    print()
"
fi

exit ${EXIT_CODE}
