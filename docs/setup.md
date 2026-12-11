# Setup: view, train, evaluate and check policies

Four ways in, from lightest to heaviest. Pick the first one that does what you need.

| You want to | Needs | Section |
|---|---|---|
| Watch a policy walk, drive it with the keyboard | Any laptop (Mac, Linux, WSL) | [1. View a policy](#1-view-a-policy-any-machine) |
| Check the whole pipeline still works after a change | Linux or WSL, no GPU | [2. Pipeline check](#2-pipeline-check-no-gpu) |
| Train a real policy | NVIDIA GPU, the SoC Slurm cluster, or Hugging Face Jobs | [3. Train](#3-train) |
| Compare policies with numbers (tracking, drift, pushes, getting up) | The SoC cluster, or any machine after `uv sync` (slower on CPU) | [4. Evaluate](#4-evaluate) |

## 0. Clone

```bash
git lfs install                        # once per machine (Fedora: sudo dnf install git-lfs)
git clone --recurse-submodules https://github.com/clear-nus/MicroSocCat soccat
cd soccat
# already cloned without submodules?
git submodule update --init
```

You need [uv](https://docs.astral.sh/uv/). `soccat_rl` runs on Python 3.12 (its `bam` dependency rules out 3.13); the umbrella repo pins 3.13. uv fetches both on its own, except where the distro turns that off (Fedora's `/etc/uv/uv.toml` sets `python-downloads = "manual"`): there, run `uv python install 3.12 3.13` once, or use the system Python with `uv run --python 3.12 ...`.

## 1. View a policy (any machine)

No GPU, no training stack. Policies come as **packs**: a `manifest.json` plus ONNX files on the Hugging Face Hub, pinned in [`policies/packs.yaml`](../policies/packs.yaml).

```bash
uv run tools/fetch_pack.py                       # list packs
uv run tools/fetch_pack.py microduck-baseline    # Pollen's shipped Microduck set -> policies/.cache/
```

Then run the keyboard simulator from `soccat_rl/`. The light install below pulls only MuJoCo, ONNX Runtime and the BAM servo models (no torch, no warp, about 1 minute):

```bash
cd soccat_rl
VIEW=(uv run --no-project --python 3.12 --with mujoco --with onnxruntime --with numpy
      --with "better-actuator-models @ git+https://github.com/Rhoban/bam.git@xl330m288t-mg-rl")

# Linux / WSL
PYTHONPATH=src "${VIEW[@]}" python scripts/infer_policy.py \
    --walking ../policies/.cache/microduck-baseline/velstand.onnx --new-cmd-obs

# macOS: MuJoCo's viewer must run under mjpython (ships with the mujoco package)
PYTHONPATH=src "${VIEW[@]}" mjpython scripts/infer_policy.py \
    --walking ../policies/.cache/microduck-baseline/velstand.onnx --new-cmd-obs
```

Type keys **in the terminal**, not the viewer window: arrow up/down = forward speed, left/right = sideways, `B` body-pose mode, `H` head mode, `P` push, `Q` quit. The full list prints at start. If you already ran `uv sync` in `soccat_rl`, `uv run scripts/infer_policy.py ...` works too.

Windows without WSL is not supported: `infer_policy.py` reads keys through `termios`.

**No display, or want a video?** `tools/record_rollout.py` runs the same script headless with scripted keys, writes an MP4 and reports `UPRIGHT`/`FALLEN` (exit code 2 on a fall):

```bash
cd soccat_rl
MUJOCO_GL=egl uv run --with imageio --with imageio-ffmpeg python ../tools/record_rollout.py \
    --seconds 20 --video ../media/walk.mp4 --keys "0.1:up,0.1:up,8:left,14:right" \
    -- --walking ../policies/.cache/microduck-baseline/velstand.onnx --new-cmd-obs
```

## 2. Pipeline check (no GPU)

```bash
tools/pipeline_check.sh               # ~1.5 min after the first sync; --skip-tests saves ~45 s
```

It syncs `soccat_rl` (first time: about 8 GB of wheels, a few minutes), runs the CPU test suite, trains `Mjlab-Velocity-Flat-MicroDuck` for 2 iterations (on CPU when there is no NVIDIA GPU), exports the checkpoint to ONNX, then runs a rollout of it and of the baseline pack. `PASS` means every link from training to viewing works on this machine; artifacts land in `.pipeline_check/`. Run it after changing anything in `soccat_rl`, and first thing on a new GPU box.

CPU training is real training, just ~750x slower than a big GPU (about 150 vs 114,000 env steps/s), so use it for smoke tests only.

## 3. Train

All commands from `soccat_rl/`. The task is `Mjlab-Velocity-Flat-MicroDuck`, unmodified, until SoCCat's own task exists (#3).

### On an NVIDIA GPU (Linux, or Windows via WSL2)

- **Linux:** a recent NVIDIA driver is all that is needed; the CUDA runtime comes inside the torch and warp wheels. Check with `nvidia-smi`.
- **WSL2:** install the NVIDIA driver on **Windows** only (not inside WSL), then in WSL install Ubuntu, `uv`, and check `nvidia-smi` works there. Keep the repo on the Linux filesystem (`~/...`), not `/mnt/c`, or syncing and training are slow.

```bash
UV_HTTP_TIMEOUT=600 uv sync     # first sync downloads ~2 GB of CUDA wheels; the default 30 s timeout can abort it
wandb login                     # or add --agent.logger tensorboard to skip W&B
uv run train Mjlab-Velocity-Flat-MicroDuck --env.scene.num-envs 4096 --agent.max-iterations 6000
```

Checkpoints land in `logs/rsl_rl/velocity/<date>_<run>/model_<iter>.pt`. Resume with `--agent.resume True --agent.load-run <run dir> --agent.load-checkpoint model_<iter>.pt`.

### Without an NVIDIA GPU: Hugging Face Jobs

Add `--hf-jobs` to the same command; it runs on Hugging Face's GPUs and streams logs back. Billed to the chosen HF namespace: agree on whose before launching (#6).

```bash
hf auth login                   # or export HF_TOKEN
wandb login
uv run train Mjlab-Velocity-Flat-MicroDuck --env.scene.num-envs 4096 --agent.max-iterations 6000 \
    --hf-jobs --namespace <account-or-org> --flavor l4x1 --detach
# first time: add --dry-run to see the job spec without submitting
```

Checkpoints are pushed every 60 s to the private model repo `<namespace>/<run-name>`. Details: `soccat_rl/scripts/hf/README.md`.

### On the SoC compute cluster (Slurm)

Free A100/H100 time, but with sharp edges. Everything below was hit and checked on 2026-12-09.

**Rule one: nothing heavy runs on the login node.** `xlogin` gives each user about 2 GB of RAM, a 1 GB virtual-memory cap and 64 processes: `uv sync` dies with `memory allocation ... failed`, Node.js won't start, and even 8 `srun`s launched in parallel hit the process limit. Use the login node only for `git`, `sbatch`, `squeue` and small edits; wrap everything else in `srun` or `sbatch`. Compute nodes have internet.

One-time setup:

```bash
ssh <soc-id>@xlogin.comp.nus.edu.sg
curl -LsSf https://astral.sh/uv/install.sh | env TMPDIR=$HOME/.cache UV_NO_MODIFY_PATH=1 sh   # uv -> ~/.local/bin
git clone --recurse-submodules https://github.com/clear-nus/MicroSocCat ~/soccat
cd ~/soccat && mkdir -p logs/slurm
srun -p normal --constraint=xcni --cpus-per-task=8 --mem=16G --time=00:40:00 \
  bash -c 'export PATH=$HOME/.local/bin:$PATH; cd soccat_rl && uv sync &&
           uv run --with imageio --with imageio-ffmpeg python -c pass &&
           uv run python ../tools/fetch_pack.py microduck-baseline'   # ~3 min, 6 GB
```

(The uv installer's own `TMPDIR` override is needed: unpacking in `/tmp` on the login node fails.)

Then check a GPU node end to end (driver, torch/warp, `pipeline_check.sh`, 20-iteration throughput run), about 4 minutes:

```bash
sbatch tools/slurm/gpu_check.sbatch          # output in logs/slurm/soccat-gpucheck-<jobid>.out
```

And train:

```bash
sbatch tools/slurm/train.sbatch                                      # Velocity-Flat, 6000 its, seed 42
SEED=1 RUN_NAME=velocity-s1 sbatch tools/slurm/train.sbatch          # another seed
TASK=Mjlab-VelStand-Flat-MicroDuck ITERS=3000 sbatch tools/slurm/train.sbatch
```

`train.sbatch` resumes by itself: if a run with the same `RUN_NAME` has checkpoints, resubmitting continues from the newest one with only the iterations left. That makes the 3-hour `gpu` partition usable for longer runs by chaining two jobs, which usually starts much sooner than `gpu-long` (whose five A100-80 nodes are often held by multi-day jobs):

```bash
A=$(sbatch --parsable --partition=gpu --time=02:59:00 tools/slurm/train.sbatch)
sbatch --partition=gpu --time=01:00:00 --dependency=afterany:$A tools/slurm/train.sbatch
squeue -u $USER                                   # state; add --start for the scheduler's estimate
sbatch --test-only <options> tools/slurm/train.sbatch   # estimated start time, submits nothing
```

**Which nodes.** The `.venv` is built for x86_64, so always pin a node type with `--constraint`:

| Use | Request | Notes |
|---|---|---|
| Training (measured) | `--gpus=a100-80 --constraint=xgph --exclude=xgph3` | A100 80GB, ~45-50k env steps/s at 4096 envs |
| Training (not yet measured) | `--gpus=h100-96 --constraint=xgpi` | H100 96GB, 2 per node |
| CPU work: export, rollouts, eval | `-p normal --constraint=xcni` (or `xcnf`) | 128 cores; export takes under a minute |
| Avoid | `xgpj0` (a100-80), `xcng` | aarch64: the x86 `.venv` fails with `Exec format error` |
| Avoid | `xgph3` | Listed idle, but its NVIDIA driver is not loaded |
| Avoid | `--gpus=a100-40` on `xgph[10-15]`, `h100-47` | Half-GPU slices (MIG): slower |

Partitions: `gpu` and `normal` allow 3 h, `gpu-long` and `long` 3 days. The driver is 580 (CUDA 13.0), fine for the CUDA 12.8/12.9 wheels. Video rendering on CPU nodes is slow (EGL falls back to software: 3.5 min for 30 s of video), so render on your laptop or a GPU node.

### After training: export and view

```bash
uv run scripts/export.py Mjlab-Velocity-Flat-MicroDuck \
    --checkpoint-file logs/rsl_rl/velocity/<run>/model_5999.pt --onnx-file walk.onnx
uv run scripts/infer_policy.py --walking walk.onnx --new-cmd-obs
```

Export runs fine on CPU (under a minute), so a checkpoint trained elsewhere can be exported on a laptop. Always export through `scripts/export.py`: it bakes the observation normaliser into the ONNX.

## 4. Evaluate

`soccat_rl/scripts/eval_policy.py` runs every policy through the same scenario suite (velocity tracking, straight-walk drift, standing, pushes, getting up) on batched envs with the training physics, and writes `results.md`, `results.csv`, `results.json` and a shareable `report.html`. What each battery and metric means: `soccat_rl/docs/eval.md`.

**Policies to compare.** Specs are `pack:<pack>/<file>` (packs listed in `policies/packs.yaml`), `hf://<owner>/<repo>/<file>`, or a path:

| Spec | What |
|---|---|
| `pack:microduck-velocity-s42/velocity-s42-5998.onnx` | Ours: Velocity-Flat, seed 42, 6000 its on an A100 (W&B `microsoccat/soccat/c9qwjdrk`). Committed in `policies/` |
| `hf://Datawhale/Microduck-RL-4096x6000/export/microduck_policy_5999.onnx` | Datawhale's reproduction of the same task |
| `pack:microduck-baseline/velstand.onnx` | Pollen's shipped walk policy (walk + stand + fall recovery) |

**On the SoC cluster** (after the one-time setup in [3. Train](#on-the-soc-compute-cluster-slurm)), from `~/soccat`:

```bash
git pull && git submodule update --init          # eval_policy.py lives in the submodule
POLICIES="pack:microduck-velocity-s42/velocity-s42-5998.onnx \
          hf://Datawhale/Microduck-RL-4096x6000/export/microduck_policy_5999.onnx \
          pack:microduck-baseline/velstand.onnx" \
OUT=eval/three-way sbatch tools/slurm/eval.sbatch
tail -f logs/slurm/soccat-eval-<jobid>.out       # summary table at the end, ~5 min for three policies
```

The job fetches the packs it needs, runs on an A100 40GB, prints the summary table and leaves the full output in `eval/three-way/eval.log`. Copy the report home with `scp -r <soc-id>@xlogin.comp.nus.edu.sg:soccat/eval/three-way .` and open `report.html`.

**Videos** are skipped on the cluster (software rendering there is about 10x slower). Render them on a laptop into the same folder; they merge into the existing report:

```bash
cd soccat_rl
uv run python ../tools/fetch_pack.py microduck-baseline microduck-velocity-s42
uv run scripts/eval_policy.py run pack:microduck-velocity-s42/velocity-s42-5998.onnx \
    hf://Datawhale/Microduck-RL-4096x6000/export/microduck_policy_5999.onnx pack:microduck-baseline/velstand.onnx \
    --only video --device cpu --out ../eval/three-way
```

**On a laptop only** (no cluster): after `uv sync` in `soccat_rl`, add `--device cpu`. A full suite takes a while on CPU; `--quick --envs-per-group 2` is a fast smoke test, not numbers to compare.

**Comparing runs fairly:** same suite, `--dr`, envs per group and seed (the report warns when merged results differ). With the default 32 envs per group a fall rate moves in steps of about 3 %, so for close calls raise `--envs-per-group` or merge several seeds with `eval_policy.py report a/results.json b/results.json --out <dir>`.

**Adding a policy for others to use:** put the ONNX (exported with `scripts/export.py`) and a `manifest.json` in `policies/<name>/`, add a `path:` entry to `policies/packs.yaml`, and commit both: ONNX files under `policies/` are plain git, about 0.8 MB each, so no Git LFS is needed. Copy `policies/microduck-velocity-s42/manifest.json` as the template.

## Reference numbers

`Mjlab-Velocity-Flat-MicroDuck`, unmodified, 4096 envs, 6000 PPO iterations (590 M env steps):

| | Ours (2026-12-09) | [Datawhale](https://huggingface.co/Datawhale/Microduck-RL-4096x6000) |
|---|---|---|
| Code | `soccat_rl` @ `b1c9301`, seed 42 | upstream `29e887e` |
| GPU | A100 80GB PCIe (SoC cluster `xgph1`) | RTX PRO 6000 Blackwell 96 GB |
| Throughput | ~45k env steps/s | ~114k env steps/s |
| Wall time | 3 h 44 min (two chained jobs, resumed at 4750) | 1 h 28 min |
| Final mean reward | 116.8 | 119.6 |
| Final episode length / 1000 | 954 | 973 |
| Final xy velocity error | 0.424 | 0.417 |
| 30 s rollouts in CPU MuJoCo | 7/7 upright | 3/3 upright |

Upstream quotes 1-2 h for a usable gait at 4096 envs on a fast GPU. Both policies drift about 3 m sideways over 30 s on a straight-ahead command (ours left, theirs right), so the yaw drift comes from the recipe rather than the run; this task trains without the left/right mirror loss (see #7). Datawhale's `model_5999.pt` exported on our CPU gives an ONNX identical to their published one (max output difference 0.0).

### Where training saturates

From our run's W&B history ([`microsoccat/soccat/c9qwjdrk`](https://wandb.ai/microsoccat/soccat/runs/c9qwjdrk)), as 100-iteration rolling means. "Reaches 95 %" means 95 % of the way from its value at iteration 100 to its mean over the last 500 iterations:

| Metric | Reaches 95 % at | At 1000 | At 2000 | Final (last 500) |
|---|---|---|---|---|
| Mean reward | ~900 | 117.7 | 118.1 | 118.0 |
| Episode length / 1000 | ~710 | 955 | 960 | 959 |
| Fell-over terminations (as logged) | ~160 | 0.42 | 0.37 | 0.37 |
| Policy action std | ~1400 | 0.27 | 0.18 | 0.18 |
| Action acceleration (smoothness) | ~1435 | 0.54 | 0.34 | 0.33 |
| Yaw-rate tracking error | ~4470 | 1.76 | 1.18 | 1.08 |

- **The reward plateaus at about 900 iterations, but the task keeps getting harder until 2000.** The env's curricula step up at 612, 750, 1000, 1250, 1500 and 2000: the action-rate penalty goes from -0.1 to -1.0, the head-pose command range from 0.07 to 1.4, CoM randomisation from 3 to 15 mm, and standing envs from 2 to 25 %. A flat reward over that stretch means the policy is keeping up with a harder task, not that it has stopped learning. Exploration noise (action std) and smoothness settle at about 1500-1700.
- **After 2000, almost nothing moves.** Reward, episode length, falls and smoothness are flat. Only yaw tracking keeps improving slowly, by about 8 % between 2000 and 4500.
- **So about 2000-2500 iterations is enough for this task.** At ~2.2 s per iteration on an A100 80GB, that's 70-90 minutes and fits one 3-hour `gpu` job, against 3 h 44 min for 6000. Use the remaining budget for more seeds rather than more iterations. Before settling on a shorter budget, evaluate the 2000 and 3000 checkpoints against 6000 with `eval_policy.py` (section 4), since training reward doesn't show drift, push recovery or get-up rate.
- **The dip around 4750-4800** (reward down to ~95, episode length ~760 for ~100 iterations) is our resume point, not a regression: on resume every env starts a fresh episode at once, so the logged episode means most likely cover only short episodes for a while.
- **Gaps in the W&B history:** iterations 160-611 are missing from the after-the-fact upload to W&B (5548 of 6000 rows). The analysis above starts at iteration 100 and is unaffected after 612.
- One seed only: treat the exact iteration numbers as rough.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `No interpreter found for Python 3.13` | Distro blocks uv's Python downloads: `uv python install 3.13`, or `uv run --python 3.12 ...` |
| `uv sync` times out downloading torch/nvidia wheels | `UV_HTTP_TIMEOUT=600 uv sync` |
| `git: 'lfs' is not a git command` | Install git-lfs (`dnf`/`apt`/`brew install git-lfs`), then `git lfs install` |
| macOS: `launch_passive requires that the Python script be run under mjpython` | Use `mjpython` instead of `python` (section 1) |
| Robot stands still although `--lin-vel-x` was given | With `--new-cmd-obs`, the starting command only reaches the policy after the first key press; press up/down once |
| Rendering error without a display (Linux, SSH) | `MUJOCO_GL=egl` (or `osmesa`) |
| Cluster: `memory allocation of ... bytes failed` from uv | You ran it on the login node; wrap it in `srun` |
| Cluster: `Exec format error` | Landed on an aarch64 node (`xgpj0`, `xcng`): add `--constraint=xgph` / `xcni` |
| Cluster: `NVIDIA-SMI has failed ... couldn't communicate with the NVIDIA driver` | Bad node (seen on `xgph3`): resubmit with `--exclude=<node>` |
| Training on DGX Spark / Jetson (ARM) | See the ARM note in `soccat_rl/README.md` (CUDA torch index, longer timeout) |

**Loading someone else's checkpoint:** rsl_rl loads `.pt` files with `weights_only=False`, which can run code hidden in the pickle. Only load checkpoints from sources you trust; for others, list the pickle's imports first (a clean checkpoint only references `torch`, `torch._utils` and `collections`). ONNX files carry no code and are safe to run.
