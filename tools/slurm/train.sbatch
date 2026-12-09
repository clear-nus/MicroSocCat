#!/usr/bin/env bash
# Train one policy on the SoC compute cluster, resuming automatically if a run with the same
# RUN_NAME already has checkpoints (resubmit the same command after a timeout or a crash).
#
#   cd ~/soccat
#   sbatch tools/slurm/train.sbatch                                   # defaults below
#   TASK=Mjlab-VelStand-Flat-MicroDuck ITERS=3000 RUN_NAME=velstand-s1 SEED=1 \
#     sbatch tools/slurm/train.sbatch
#   sbatch --time=08:00:00 tools/slurm/train.sbatch                   # override any #SBATCH line
#
# A100 80GB: ~50k env steps/s at 4096 envs, 1.96 s/iteration -> 6000 iterations ~ 3 h 15 min,
# so this runs on gpu-long (the gpu partition stops at 3 h). Checkpoints every 250 iterations.
# Node pitfalls: see gpu_check.sbatch (xgph = x86 A100 80GB nodes; xgph3 has a broken driver).
#SBATCH --job-name=soccat-train
#SBATCH --partition=gpu-long
#SBATCH --gpus=a100-80
#SBATCH --constraint=xgph
#SBATCH --exclude=xgph3
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --output=logs/slurm/%x-%j.out
set -euo pipefail

TASK="${TASK:-Mjlab-Velocity-Flat-MicroDuck}"
ITERS="${ITERS:-6000}"
NUM_ENVS="${NUM_ENVS:-4096}"
SEED="${SEED:-42}"
RUN_NAME="${RUN_NAME:-$(echo "$TASK" | tr 'A-Z' 'a-z' | sed 's/^mjlab-//')-s$SEED}"
LOGGER="${LOGGER:-tensorboard}"          # wandb once the team project exists (#6)

export PATH="$HOME/.local/bin:$PATH"
export MUJOCO_GL=egl
[[ "$LOGGER" == wandb ]] || export WANDB_MODE=disabled
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
cd "$ROOT/soccat_rl"

echo "== node $(hostname) ($(uname -m)), job ${SLURM_JOB_ID:-none}, $(date -Is)"
[[ "$(uname -m)" == x86_64 ]] || { echo "not x86_64: the synced .venv cannot run here"; exit 1; }
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader \
  || { echo "GPU driver not working on $(hostname): resubmit with --exclude=$(hostname)"; exit 1; }
echo "task=$TASK iters=$ITERS envs=$NUM_ENVS seed=$SEED run=$RUN_NAME logger=$LOGGER"
echo "soccat_rl commit: $(git rev-parse --short HEAD)$(git diff --quiet || echo ' (dirty)')"

# Resume: newest run dir ending in _$RUN_NAME that holds a checkpoint.
ARGS=()
REMAINING="$ITERS"
PREV_DIR="$(ls -td logs/rsl_rl/*/*_"$RUN_NAME" 2>/dev/null | head -1 || true)"
if [[ -n "$PREV_DIR" ]] && ls "$PREV_DIR"/model_*.pt >/dev/null 2>&1; then
  LAST="$(ls "$PREV_DIR"/model_*.pt | sed 's/.*model_\([0-9]*\)\.pt/\1/' | sort -n | tail -1)"
  REMAINING=$(( ITERS - LAST - 1 ))
  if (( REMAINING <= 0 )); then echo "already done: $PREV_DIR/model_$LAST.pt"; exit 0; fi
  echo "resuming $PREV_DIR from model_$LAST.pt, $REMAINING iterations to go"
  ARGS+=(--agent.resume True --agent.load-run "$(basename "$PREV_DIR")" --agent.load-checkpoint "model_$LAST.pt")
fi

uv run --offline train "$TASK" \
  --env.scene.num-envs "$NUM_ENVS" --agent.max-iterations "$REMAINING" --agent.seed "$SEED" \
  --agent.logger "$LOGGER" --agent.run-name "$RUN_NAME" "${ARGS[@]}" 2>&1 | grep -v '^\[mdp\] Patch'

echo "== done $(date -Is)"
ls -t logs/rsl_rl/*/*_"$RUN_NAME"/model_*.pt | head -3
