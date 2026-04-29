#!/bin/bash
#SBATCH -p aisc
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=512G
#SBATCH --time=6:00:00
#SBATCH --gres=gpu:8
#SBATCH --job-name=quick_test
#SBATCH --output=quick_test-%j.log
#SBATCH --error=quick_test-%j.log

# ============================================================
# Quick test: "plan-then-render" architecture
# M5 plans K-step trajectory → M6 generates frames independently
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

# Dependencies
echo "[setup] Ensuring dependencies..."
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
    "diffusers>=0.31.0" \
    peft sentencepiece protobuf pillow numpy \
    opencv-python-headless pyyaml tqdm torchmetrics \
    scikit-image lpips qwen-vl-utils

echo "[setup] Done."

nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
echo ""

# Pre-download models
python3 -c "
from huggingface_hub import snapshot_download
for m in ['Qwen/Qwen3-VL-32B-Instruct','Qwen/Qwen3-32B','stable-diffusion-v1-5/stable-diffusion-v1-5','lllyasviel/control_v11p_sd15_canny']:
    try:
        snapshot_download(m, local_files_only=True)
        print(f'  OK {m}')
    except:
        snapshot_download(m)
        print(f'  DL {m}')
"

# ===== Quick test: 2 samples, 10 steps =====
OUTPUT_DIR="outputs/quick_test_plan_render_$(date +%Y%m%d_%H%M%S)"

echo "=========================================="
echo "Quick Test — plan-then-render architecture"
echo "  2 samples, 10 steps, K=5"
echo "  M5: multi-step trajectory planning"
echo "  M6: independent ControlNet generation"
echo "  OUTPUT_DIR: ${OUTPUT_DIR}"
echo "=========================================="

python3 scripts/run_baseline_experiment.py \
    --config configs/baseline_cophy.yaml \
    --num_samples 2 \
    --num_steps 10 \
    --output_dir "${OUTPUT_DIR}" \
    --log_level INFO

EXIT_CODE=$?

echo ""
echo "=========================================="
echo "Quick test finished (exit code: ${EXIT_CODE})"
echo "=========================================="

# Show results
if [[ -f "${OUTPUT_DIR}/summary.json" ]]; then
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

# Dump per-sample scene graph trajectory for inspection
echo ""
echo "===== Per-sample trajectory (position progression) ====="
python3 -c "
import json, glob, os
base = '${OUTPUT_DIR}'
for sg_path in sorted(glob.glob(os.path.join(base, '*/scene_graphs.json'))):
    sample = os.path.basename(os.path.dirname(sg_path))
    sgs = json.load(open(sg_path))
    print(f'\n{sample} ({len(sgs)} scene graphs):')
    for i, sg in enumerate(sgs):
        nodes_info = []
        for n in sg.get('nodes', []):
            pos = n.get('position', {})
            nodes_info.append(
                f\"{n['id']}: ({pos.get('x','?')},{pos.get('y','?')}) {n.get('state','?')}\"
            )
        print(f'  SG[{i}] (frame {sg.get(\"frame_id\",\"?\")}): {\" | \".join(nodes_info)}')
"

exit ${EXIT_CODE}
