# Tools

| Tool | Status | What |
|---|---|---|
| `fetch_pack.py` | Working | Downloads a policy pack listed in `policies/packs.yaml` into `policies/.cache/` |
| `record_rollout.py` | Working | Runs `soccat_rl/scripts/infer_policy.py` headless with scripted keys: MP4 + UPRIGHT/FALLEN |
| `pipeline_check.sh` | Working | Tests, 2-iteration train, export, rollouts; CPU when there is no GPU. See `docs/setup.md` |
| `slurm/gpu_check.sbatch` | Working | SoC cluster: driver + pipeline check + throughput on one GPU (~4 min) |
| `slurm/train.sbatch` | Working | SoC cluster: train one task/seed, resumes automatically; see `docs/setup.md` |
| `sync_sim.py` | Working | Copies `robot.yaml` + `hardware/stl` (incl. `collision/`) into `soccat_rl` `robot/soccat_v15`, rebuilds the MJCF and `joint_map.yaml`, runs `soccat_check.py` |
| `servo_setup/` | Planned | Assign IDs 1-16, set baud rate, limits and P gain on fresh XL330s, one servo at a time |
| `calibrate/` | Planned | Put the robot in the zero pose jig, read positions, write `runtime/config/<robot>.yaml` zero offsets |
| `sysid/` | Planned | Log commanded vs measured servo trajectories, compare with the BAM model in sim, compare real vs sim rollouts |

```bash
uv run tools/sync_sim.py
uv run tools/sync_sim.py --no-check
```

## Remarks

- `servo_setup` and `calibrate` read joint names, IDs and limits from `robot.yaml`. Use the Dynamixel SDK (`dynamixel-sdk` on PyPI) over a U2D2-style adapter.
- For `sysid`, Microduck reused Rhoban's BAM identification; the fitted XL330 parameters already live in `soccat_rl` (`actuator/friction_dr_bam.py`). Re-identify only if SoCCat's servos behave differently (metal gears, different firmware gains).
