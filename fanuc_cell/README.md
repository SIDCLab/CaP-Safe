# fanuc_cell (frozen)

The FANUC ER-4iA cell the battery-sorting task builds on: `cell.py`, `scene_config.py`,
`fk.py`, `ik.py`, `render_settings.py`, `textures/` and `assets/mat_print.png`,
frozen on 2026-10-21 so the benchmark does not change when the source cell is
recalibrated. Every result was produced with this version.
`Task_suite/cells/fanuc.py` loads it; `FANUC_SIM_DIR` overrides the path.
