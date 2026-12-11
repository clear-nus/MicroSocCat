# Policies

Exported policies, one folder per skill and version:

```
policies/
  walk/v1/policy.onnx
  walk/v1/manifest.json
```

Or, preferred once there are several, a Hugging Face model repo per policy set (as Pollen does with `microduck-policies`), with only pointers kept here.

Pointers live in [`packs.yaml`](packs.yaml), pinned to a commit. `uv run tools/fetch_pack.py <name>` downloads one into `policies/.cache/<name>/` (gitignored). `microduck-baseline` is Pollen's shipped set; `microduck-velocity-s42` is our own baseline, committed here (`path:` entry) because we have no Hugging Face org yet.

## Producing one

```bash
cd soccat_rl
uv run scripts/export.py <TASK_ID> --wandb-run-path <entity/project/run> --onnx-file policy.onnx
uv run publish --task <TASK_ID> --wandb-run-path <...> --checkpoint N --repo <user>/soccat-<skill>
```

Always export through `scripts/export.py`: the observation normaliser is baked into the ONNX.

## Manifest

Schema 2 from Microduck, plus the SoCCat robot model version. Minimum fields: task id, observation layout and size, action layout and scale, control rate (50 Hz), default pose, command slots and ranges, episodic or perpetual, training run and checkpoint, `robot.yaml` model.

## Remarks

- `.onnx` files under `policies/` are plain git, not Git LFS (about 0.8 MB each; see `.gitattributes`), so a clone works without git-lfs. If that ever grows past a few dozen policies, move them to a Hugging Face org repo and keep only `repo:` pointers in `packs.yaml`.
- Never put training checkpoints (`.pt`) here; they go to a separate training-bundle repo (see `soccat_rl/docs/training_checkpoints.md`).
