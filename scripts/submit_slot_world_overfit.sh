#!/bin/bash
#SBATCH -p aisc
#SBATCH --job-name=slot_world_of
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=slot_world_overfit-%j.log
#SBATCH --error=slot_world_overfit-%j.log
#SBATCH --chdir=/mnt/rds/VipinRDS/VipinRDS/users/yxs1432/llm-rule-world-model
#
# 3-video overfit experiment:
# - still stages only 3 videos × 7 frames (not the full dataset)
# - trains longer (2000 steps)
# - saves reconstruction previews + checkpoints to outputs/slot_world_overfit_<jobid>
#
set -euo pipefail
export PYTHONUNBUFFERED=1

PROJECT_DIR="/mnt/rds/VipinRDS/VipinRDS/users/yxs1432/llm-rule-world-model"
cd "${PROJECT_DIR}"

if [[ -f "${PROJECT_DIR}/venv/bin/activate" ]]; then
  # shellcheck source=/dev/null
  source "${PROJECT_DIR}/venv/bin/activate"
fi

module load CUDA/12.1 2>/dev/null || true

TMP="${SLURM_TMPDIR:-/tmp}"
STAGE="${TMP}/slot_wm_overfit_${SLURM_JOB_ID:-$$}"
OUT_DIR="${PROJECT_DIR}/outputs/slot_world_overfit_${SLURM_JOB_ID:-local}"
echo "[stage] STAGE=${STAGE}"
echo "[stage] OUT_DIR=${OUT_DIR}"
mkdir -p "${STAGE}/processed/cophy/ballsCF" "${STAGE}/bundles" "${STAGE}/rule_emb" "${OUT_DIR}"

# Must match scripts/test_slot_world_small.py: 4 observation + 3 rollout frames.
N_FRAMES=7

copy_frames() {
  local vid="$1"
  local src="${PROJECT_DIR}/data/processed/cophy/ballsCF/${vid}/frames"
  local dst="${STAGE}/processed/cophy/ballsCF/${vid}/frames"
  mkdir -p "${dst}"
  shopt -s nullglob
  local files=( "${src}"/*.png )
  shopt -u nullglob
  if ((${#files[@]} == 0)); then
    echo "ERROR: no PNG frames under ${src}" >&2
    exit 1
  fi
  IFS=$'\n' sorted=( $(printf '%s\n' "${files[@]}" | sort -V) )
  local j=0
  for ((j = 0; j < N_FRAMES && j < ${#sorted[@]}; j++)); do
    cp "${sorted[j]}" "${dst}/"
  done
  echo "[stage] ${vid}: copied ${j} frame(s) (cap=${N_FRAMES})"
}

copy_bundle_json() {
  local key="$1"
  local rel="$2"
  local dst="${STAGE}/bundles/${key}"
  mkdir -p "${dst}"
  for fn in attribute_db.json rule_db.json scene_graphs.json; do
    cp "${PROJECT_DIR}/${rel}/${fn}" "${dst}/"
  done
  echo "[stage] bundle ${key}: 3 JSON files"
}

copy_rule_pt() {
  local key="$1"
  local src="${PROJECT_DIR}/outputs/slot_world_cache/rule_emb/${key}.pt"
  if [[ ! -f "${src}" ]]; then
    echo "ERROR: missing rule cache ${src}" >&2
    exit 1
  fi
  cp "${src}" "${STAGE}/rule_emb/"
  echo "[stage] rule_emb ${key}.pt"
}

echo "[stage] copying minimal inputs -> ${STAGE}"
copy_frames "342_72"
copy_frames "342_200"
copy_frames "342_88"
copy_bundle_json "cophy_ballsCF_342_72" "outputs/baseline_cophy_20260414_025859/cophy_ballsCF_342_72"
copy_bundle_json "cophy_ballsCF_342_200" "outputs/baseline_cophy_20260414_025859/cophy_ballsCF_342_200"
copy_bundle_json "cophy_ballsCF_342_88" "outputs/quick_test_plan_render_20260416_102631/cophy_ballsCF_342_88"
copy_rule_pt "cophy_ballsCF_342_72"
copy_rule_pt "cophy_ballsCF_342_200"
copy_rule_pt "cophy_ballsCF_342_88"

export STAGE
python3 - <<'PY'
import json, os
s = os.environ["STAGE"]
keys = ["cophy_ballsCF_342_72", "cophy_ballsCF_342_200", "cophy_ballsCF_342_88"]
vids = ["342_72", "342_200", "342_88"]
manifest = [
    {"video_key": v, "bundle_dir": f"{s}/bundles/{k}", "rule_cache_key": k}
    for v, k in zip(vids, keys)
]
open(f"{s}/manifest.json", "w", encoding="utf-8").write(json.dumps(manifest, indent=2))
print("[stage] wrote manifest.json")
PY

SAVI_LOCAL="${STAGE}/savi_bootstrap.pt"
echo "[run] du -sh ${STAGE} (minimal staging)"
du -sh "${STAGE}"

echo "[run] starting 2000-step overfit"
python3 -u scripts/test_slot_world_small.py \
  --manifest "${STAGE}/manifest.json" \
  --cophy-root "${STAGE}/processed/cophy" \
  --rule-cache-dir "${STAGE}/rule_emb" \
  --savi-ckpt "${SAVI_LOCAL}" \
  --steps 2000 \
  --batch-size 2 \
  --unfreeze-savi-encoder \
  --foreground-weight 8.0 \
  --foreground-threshold 0.10 \
  --foreground-dilate 5 \
  --log-every 50 \
  --save-every 100 \
  --ckpt-every 500 \
  --output-dir "${OUT_DIR}" \
  --device cuda \
  --encode-device cuda

echo "Done overfit job ${SLURM_JOB_ID:-local}"
