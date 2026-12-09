#!/usr/bin/env bash
# Evaluate exported policies with soccat_rl/scripts/eval_policy.py on one GPU and write a report.
#
#   cd ~/soccat
#   POLICIES="media/ours.onnx pack:microduck-baseline/velstand.onnx" OUT=eval/ours-vs-velstand \
#     sbatch tools/slurm/eval.sbatch
#   EXTRA="--dr nominal --only tracking,drift" POLICIES=... OUT=... sbatch tools/slurm/eval.sbatch
#
# Paths in POLICIES are relative to the repo root (~/soccat). The batteries take ~1.5 min per policy
# on an A100, so the short gpu partition and the A100 40 GB cards (or MIG halves) are plenty.
# Videos are skipped by default: rendering on the cluster nodes is slow (~0.6 s per frame, ~4 min
# per policy). Render them on a laptop instead, from the same policies:
#   uv run scripts/eval_policy.py run <policies> --only video --device cpu --out <same OUT>
# or set VIDEO=1 to render here anyway.
#SBATCH --job-name=soccat-eval
#SBATCH --partition=gpu
#SBATCH --gpus=a100-40
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/slurm/%x-%j.out
set -euo pipefail

: "${POLICIES:?set POLICIES to one or more policy specs}"
OUT="${OUT:-eval/$(date +%Y%m%d-%H%M%S)}"
EXTRA="${EXTRA:-}"
[[ "${VIDEO:-0}" == 1 || "$EXTRA" == *--only* ]] || EXTRA="--only tracking,drift,stand,push,rise $EXTRA"

export PATH="$HOME/.local/bin:$PATH" MUJOCO_GL=egl WANDB_MODE="${WANDB_MODE:-disabled}"
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
cd "$ROOT"

echo "== node $(hostname) ($(uname -m)), job ${SLURM_JOB_ID:-none}, $(date -Is)"
[[ "$(uname -m)" == x86_64 ]] || { echo "not x86_64: the synced .venv cannot run here"; exit 1; }
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader \
  || { echo "GPU driver not working on $(hostname): resubmit with --exclude=$(hostname)"; exit 1; }

SPECS=()
for p in $POLICIES; do
  case "$p" in pack:*|hf://*|/*) SPECS+=("$p") ;; *) SPECS+=("$ROOT/$p") ;; esac
done
mkdir -p "$OUT"
OUT_ABS="$(cd "$OUT" && pwd)"

cd soccat_rl
uv run --offline scripts/eval_policy.py run "${SPECS[@]}" --out "$OUT_ABS" $EXTRA 2>&1 \
  | grep -E '^\[eval\]|^\||Traceback|Error' | grep -vE '^\|\s+(Index|[0-9]+)\s+\||^\|\s+[A-Z][A-Za-z ]+\s+\|$' || true
test -f "$OUT_ABS/results.json" || { echo "no results written"; exit 1; }
echo "== report: $OUT_ABS/report.html  ($(date -Is))"
