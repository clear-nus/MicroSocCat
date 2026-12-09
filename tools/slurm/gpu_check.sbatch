#!/usr/bin/env bash
# GPU smoke test on the SoC compute cluster: driver, full pipeline check, and a short
# full-size run to measure throughput (to size the real training job).
#
#   cd ~/soccat && sbatch tools/slurm/gpu_check.sbatch            # A100 80GB by default
#   sbatch --gpus=h100-96 tools/slurm/gpu_check.sbatch            # other GPU types
#   sbatch --gpus=1 --constraint=xgpf tools/slurm/gpu_check.sbatch   # T4 (node type, not GPU name)
#
# Set up first, inside a job (login nodes cap memory, so uv cannot run there):
#   srun -p normal --cpus-per-task=8 --mem=16G --time=00:40:00 bash -c "cd soccat_rl && uv sync"
# Node pitfalls (2026-12-09):
#   - xgpj0 also offers a100-80 but is aarch64: our x86_64 uv/.venv cannot run there, hence
#     --constraint=xgph (the x86 A100 80GB nodes xgph[0-9]).
#   - xgph3 lists as idle but its NVIDIA driver is not loaded, hence --exclude=xgph3.
#SBATCH --job-name=soccat-gpucheck
#SBATCH --partition=gpu
#SBATCH --gpus=a100-80
#SBATCH --constraint=xgph
#SBATCH --exclude=xgph3
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=logs/slurm/%x-%j.out
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
export MUJOCO_GL=egl WANDB_MODE=disabled
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
cd "$ROOT"

echo "== node $(hostname) ($(uname -m)), job ${SLURM_JOB_ID:-none}, $(date -Is)"
[[ "$(uname -m)" == x86_64 ]] || { echo "not x86_64: the synced .venv cannot run here"; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv \
  || { echo "GPU driver not working on $(hostname): resubmit with --exclude=$(hostname)"; exit 1; }
nvidia-smi | grep -m1 'CUDA Version' || true

echo "== torch / warp see the GPU?"
(cd soccat_rl && uv run --offline python -c "
import torch, warp as wp
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')
wp.init(); print('warp devices', [d.alias for d in wp.get_devices()])
" 2>&1 | grep -v Patch)

echo "== pipeline check (train -> export -> rollout)"
tools/pipeline_check.sh --skip-tests

echo "== throughput: 4096 envs, 20 iterations"
cd soccat_rl
uv run --offline train Mjlab-Velocity-Flat-MicroDuck --env.scene.num-envs 4096 \
  --agent.max-iterations 20 --agent.logger tensorboard --agent.run-name "gpucheck-${SLURM_JOB_ID:-local}" 2>&1 \
  | grep -E 'Learning iteration|Steps per second|Iteration time|Traceback|Error' | tail -12
echo "== done $(date -Is)"
