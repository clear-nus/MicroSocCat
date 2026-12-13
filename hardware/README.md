# Hardware

| Folder | Contents |
|---|---|
| `cad/` | STEP assemblies, layout script, motor layout PDF, Onshape link |
| `stl/` | Printable parts, mm, robot frame B, assembled position. The sim reads these through `tools/sync_sim.py` |
| `electronics/` | Wiring, servo bus, power, IMU board |

Current model: v1.5 (117 meshes incl. servos and shells, plus convex collision pieces in `stl/collision/`), exported by
the v1.5 generator (`export_links12.py`). Motor layout PDF: v0.1 (`cad/soccat_motor_layout.pdf`).

## Exporting a new model version

1. Export every part as STL in assembled position, B frame, mm, one file per part, names as in `robot.yaml` `links:`.
2. Export the full assembly with servos at the zero pose as STEP into `cad/`.
3. Update joint points in `robot.yaml` if any axis moved, bump `model:`.
4. If a concave mesh changed (shells, arm, haunch, foot, brackets), rerun `decompose_collision.py` in
   `soccat_rl/src/mjlab_microduck/robot/soccat_v15/` and copy its pieces to `stl/collision/`.
5. Run `uv run tools/sync_sim.py`.

## Remarks

- Onshape document: (add link)
- BOM: "Soccat proc" Google Sheet, following the microduck-replica BOM.
- Not in this repo yet: a v1.5 assembly STEP and the v1.5 generator scripts (`gen12.py`, `export_links12.py`).
