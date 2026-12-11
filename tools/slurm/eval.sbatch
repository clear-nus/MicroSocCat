#!/usr/bin/env bash
# Evaluate exported policies with soccat_rl/scripts/eval_policy.py on one GPU and write a report.
# Run from the repo root after the one-time `uv sync` (docs/setup.md, "4. Evaluate").
#
#   # the team's three-way comparison: ours vs Datawhale's reproduction vs Pollen's velstand
#   POLICIES="pack:microduck-velocity-s42/velocity-s42-5998.onnx \
#             hf://Datawhale/Microduck-RL-4096x6000/export/microduck_policy_5999.onnx \
#             pack:microduck-baseline/velstand.onnx" \
#   OUT=eval/three-way sbatch tools/slurm/eval.sbatch
#
#   EXTRA="--dr nominal --only tracking,drift" POLICIES=... OUT=... sbatch tools/slurm/eval.sbatch
#
# Policy specs: `pack:<name>/<file>` (packs in policies/packs.yaml, fetched by this job), `hf://`,
# or a path relative to the repo root. The batteries take ~1.5 min per policy on an A100, so the
# short gpu partition and the A100 40 GB cards are plenty. Videos are skipped by default:
# rendering on the cluster nodes is slow (~0.6 s per frame, ~4 min per policy). Render them on a
# laptop from the same policies, into the same OUT:
#   uv run scripts/eval_policy.py run <policies> --only video --device cpu --out <same OUT>
# or set VIDEO=1 to render here anyway. Full output: $OUT/eval.log.
#SBATCH --job-name=soccat-eval
#SBATCH --partition=gpu
#SBATCH --gpus=a100-40
#SBATCH --constraint=xgpg|xgph
#SBATCH --exclude=xgph3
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
[[ -f soccat_rl/scripts/eval_policy.py ]] \
  || { echo "soccat_rl has no scripts/eval_policy.py: run 'git submodule update --init' in $ROOT"; exit 1; }
[[ -x soccat_rl/.venv/bin/python ]] \
  || { echo "soccat_rl/.venv missing: run the one-time uv sync first (docs/setup.md, 3. Train, SoC cluster)"; exit 1; }

SPECS=() PACKS=()
for p in $POLICIES; do
  case "$p" in
    pack:*) SPECS+=("$p"); n="${p#pack:}"; PACKS+=("${n%%/*}") ;;
    hf://*|/*) SPECS+=("$p") ;;
    *) SPECS+=("$ROOT/$p") ;;
  esac
done
mkdir -p "$OUT"
OUT_ABS="$(cd "$OUT" && pwd)"

cd soccat_rl
if (( ${#PACKS[@]} )); then
  uv run --offline python ../tools/fetch_pack.py $(printf '%s\n' "${PACKS[@]}" | sort -u) | grep -v '^  have'
fi
uv run --offline scripts/eval_policy.py run "${SPECS[@]}" --out "$OUT_ABS" $EXTRA > "$OUT_ABS/eval.log" 2>&1 \
  || { tail -30 "$OUT_ABS/eval.log"; echo "eval_policy.py failed: full log in $OUT_ABS/eval.log"; exit 1; }
grep -E '^\[eval\]' "$OUT_ABS/eval.log" || true
test -f "$OUT_ABS/results.json" || { echo "no results written: see $OUT_ABS/eval.log"; exit 1; }
echo
cat "$OUT_ABS/results.md" | sed -n '/^## Summary/,/^xy\/wz err/p'
echo "== report: $OUT_ABS/report.html  ($(date -Is))"
