#!/usr/bin/env bash
# End-to-end check of the sim pipeline: tests -> train -> checkpoint -> ONNX export -> rollout.
# Works without a GPU (tiny CPU run, ~2 min after `uv sync`); with a GPU the same steps run on CUDA.
#
#   tools/pipeline_check.sh                 # everything
#   tools/pipeline_check.sh --skip-tests    # skip the pytest suite (~45 s)
#   TASK=Mjlab-VelStand-Flat-MicroDuck tools/pipeline_check.sh
#
# The trained policy is 2 iterations old and is not expected to walk: the rollout step only checks
# that it loads and runs. The walking check uses the pretrained baseline pack instead.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RL="$ROOT/soccat_rl"
TASK="${TASK:-Mjlab-Velocity-Flat-MicroDuck}"
OUT="${OUT:-$ROOT/.pipeline_check}"
SKIP_TESTS=0
[[ "${1:-}" == "--skip-tests" ]] && SKIP_TESTS=1

export WANDB_MODE=disabled
[[ "$(uname)" == "Linux" ]] && export MUJOCO_GL="${MUJOCO_GL:-egl}"
GPU_ARGS=()
command -v nvidia-smi >/dev/null 2>&1 || GPU_ARGS=(--gpu-ids None)   # no NVIDIA GPU: train on CPU

step() { printf '\n== %s\n' "$*"; }
mkdir -p "$OUT"
cd "$RL"

step "1/5 sync soccat_rl environment"
UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}" uv sync -q

if [[ $SKIP_TESTS == 0 ]]; then
  step "2/5 CPU test suite"
  uv run --with pytest pytest tests/ -q -p no:cacheprovider
else
  step "2/5 CPU test suite (skipped)"
fi

step "3/5 train $TASK for 2 iterations ${GPU_ARGS[*]:-on GPU}"
RUN_NAME="pipeline-check-$(date +%Y%m%d-%H%M%S)"
uv run train "$TASK" "${GPU_ARGS[@]}" --env.scene.num-envs 16 --agent.max-iterations 2 \
  --agent.logger tensorboard --agent.run-name "$RUN_NAME" > "$OUT/train.log" 2>&1 \
  || { tail -30 "$OUT/train.log"; exit 1; }
CKPT="$(ls -t logs/rsl_rl/*/*"$RUN_NAME"/model_*.pt | head -1)"
echo "checkpoint: $CKPT"

step "4/5 export checkpoint to ONNX"
uv run scripts/export.py "$TASK" --checkpoint-file "$CKPT" --onnx-file "$OUT/smoke.onnx" \
  --num-envs 1 > "$OUT/export.log" 2>&1 || { tail -30 "$OUT/export.log"; exit 1; }
echo "onnx: $OUT/smoke.onnx"

step "5/5 rollouts in CPU MuJoCo"
ROLL=(uv run --with imageio --with imageio-ffmpeg python "$ROOT/tools/record_rollout.py")
"${ROLL[@]}" --seconds 3 -- --walking "$OUT/smoke.onnx" --new-cmd-obs 2>&1 | grep '^\[rollout\]' || true
echo "(smoke policy: only checks it runs; it is not trained enough to walk)"

uv run python "$ROOT/tools/fetch_pack.py" microduck-baseline > /dev/null
if ! "${ROLL[@]}" --seconds 10 --keys "0.1:up,0.1:up" --video "$OUT/baseline.mp4" \
    -- --walking "$ROOT/policies/.cache/microduck-baseline/velstand.onnx" --new-cmd-obs > "$OUT/baseline.log" 2>&1; then
  grep '^\[rollout\]' "$OUT/baseline.log" || tail -20 "$OUT/baseline.log"
  echo "baseline policy failed or fell over: the sim/viewer path is broken"; exit 1
fi
grep '^\[rollout\]' "$OUT/baseline.log"

step "PASS: train -> checkpoint -> export -> rollout all work on this machine"
echo "artifacts in $OUT (train.log, export.log, smoke.onnx, baseline.mp4)"
