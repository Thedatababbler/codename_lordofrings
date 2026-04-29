#!/bin/bash
# ============================================================
# M5v2 Full Evaluation — launches 2 parallel workers
# Worker A (GPU 0-3): videos 0,2,4,6,8
# Worker B (GPU 0-3): videos 1,3,5,7,9
# Each worker gets its own 4-GPU allocation on separate nodes
# ============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_DIR="${PROJECT_DIR}/outputs/m5v2_full_${TIMESTAMP}"
mkdir -p "${OUTPUT_DIR}"

echo "Submitting 2 parallel workers..."
echo "Output: ${OUTPUT_DIR}"

JOB_A=$(sbatch --parsable "${SCRIPT_DIR}/submit_m5v2_worker.sh" 0 2 "${OUTPUT_DIR}")
echo "Worker A: job ${JOB_A}"

JOB_B=$(sbatch --parsable "${SCRIPT_DIR}/submit_m5v2_worker.sh" 1 2 "${OUTPUT_DIR}")
echo "Worker B: job ${JOB_B}"

echo ""
echo "Monitor:"
echo "  tail -f ${PROJECT_DIR}/m5v2_worker0-${JOB_A}.log"
echo "  tail -f ${PROJECT_DIR}/m5v2_worker1-${JOB_B}.log"
echo ""
echo "When both finish, merge results:"
echo "  python3 scripts/merge_m5v2_results.py --output_dir ${OUTPUT_DIR}"
