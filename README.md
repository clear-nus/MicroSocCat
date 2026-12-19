# MicroSocCat

Robot version of the NUS SoC mascot, inspired by Microduck: a 25 cm walking robot with 16 Dynamixel XL330 servos, running policies trained with RL in MuJoCo at 50 Hz.

## Layout

| Folder | What lives there |
|---|---|
| `hardware/` | CAD sources, printable STLs, electronics and wiring |
| `robot.yaml` | The robot description: joints, servo IDs, axes, limits, masses, named poses |
| `soccat_rl/` | Submodule. Sim and training, a fork of `pollen-robotics/microduck_rl` |
| `runtime/` | On-robot code and per-robot config |
| `tools/` | Bring-up: sim sync, servo setup, calibration, system identification |
| `policies/` | Exported policies (ONNX + manifest) or pointers to where they are hosted |
| `web/` | Browser simulator, to be published as a Hugging Face Space |
| `docs/` | Architecture, sprint plans, decision log |

## Getting started

```bash
git lfs install
git clone --recurse-submodules https://github.com/clear-nus/MicroSocCat soccat
cd soccat
uv run tools/sync_sim.py      # robot.yaml + STLs -> soccat_rl, rebuild MJCF, run checks
```

Then:

- **[docs/setup.md](docs/setup.md)**: view a pretrained policy on any laptop, play with SoCCat in the browser, check the pipeline without a GPU, and train (NVIDIA/WSL or Hugging Face Jobs).
- `soccat_rl/SOCCAT.md` for SoCCat-specific sim work, `docs/architecture.md` for how the pieces connect.

Quick look, no GPU needed:

```bash
uv run tools/fetch_pack.py microduck-baseline    # pretrained Microduck policies
tools/pipeline_check.sh --skip-tests             # train -> export -> rollout, on CPU
```

## Working rules

- Change the robot in `robot.yaml` or `hardware/stl`, never in the generated MJCF. Run `tools/sync_sim.py` after.
- Sim changes are committed inside `soccat_rl` first, then the submodule pointer is bumped here.
- Large binaries (STEP, GLB, PDFs) go through Git LFS (`git lfs install` once per machine). Exported policies in `policies/` are the exception: small, plain git (see `policies/README.md`).
