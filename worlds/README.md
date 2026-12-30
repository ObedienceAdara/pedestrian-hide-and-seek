# Arena world (`worlds/`)

`hide_and_seek_arena.wbt` is **generated** by `tools/generate_arena_world.py`; do not edit it by hand.
`arena_layout.json` (schema `pedestrian_arena_layout_v1`) is written by the same script and records the
world SHA-256, arena dimensions, pedestrians, fixed obstacles, props, hiding zones and rules.
Both files are produced from the geometry constants in `lib/arena_common/spec.py` (the generator
imports `spec`), so the world, the layout JSON and the fast rules engine share one source of truth.
`spec.py` itself does not read the layout file at import time.

Regenerate both files after changing the generator or the geometry constants:

```powershell
python tools\generate_arena_world.py
```

Current world: 15,664 bytes, SHA-256 `454ddd6d5cef76265c0497d2c11a2bda8d4325dc52a2e98b46ec91a59f735abe`
(8 fixed obstacles, 16 props, 10 pedestrians, 5 hiding zones, 0.25 s control step = 10 x 25 ms).

## Contents

- **Floor / walls**: 9.0 m x 9.0 m play area (`bounds_xy_m = [-4.5, -4.5, 4.5, 4.5]`) drawn as a
  9.6 m `RectangleArena` floor, 0.12 m thick, with 1.8 m high perimeter walls (`Solid` boxes with
  names `env_*`). Collision geometry is whatever `core.py` implements for the same bounds.
- **Fixed obstacles (8 `env_*` solids)**: `west_wall` and `east_wall` (2.2 m tall cover walls at
  x = +/-2.2), `center_block` (0.9 m x 0.9 m, 1.4 m high), `sw_cover` / `se_cover` (1.4 m x 0.25 m,
  0.75 m high), `nw_wall` / `ne_wall`, and the raised `loft` platform (x in [-2, 2], y in [3.0, 4.25],
  1.2 m high, top surface walkable from layer 1). Bounds are in `arena_layout.json`.
- **Movable props (16 instances, `DEF P00` ... `DEF P15`, 6 prop types)**: 3 heavy crates, 4 light
  crates, 2 ramps, 2 ladders, 2 barrels and 3 cones (spawn positions, sizes, stackability and colours
  in `arena_layout.json` / `spec.PROP_TYPES`). The supervisor moves the `P{i:02d}` solids directly;
  every prop has `translation` and `rotation` field handles. Every prop can be grabbed, pushed,
  stacked (stackable types), dropped, deployed as ramp/ladder, or mortified by a hider (locked for
  10 s, 1.15 m range).
- **Pedestrians (10)**: stock Webots `Pedestrian` PROTO (imported via the R2027a GitHub
  `EXTERNPROTO` URL), `DEF HIDER_1..5` (orange shirts) and `DEF SEEKER_1..5` (cyan shirts).
  Each is instantiated with `controller "<none>"` and `controllerArgs [ "supervisor_driven" ]`:
  a non-empty `controllerArgs` makes the PROTO build its 13 `HingeJoint`s and expose the hidden
  joint-angle fields (`leftArmAngle`, ..., `headAngle`), `controller "<none>"` disables the stock
  gait controller so the arena supervisor poses roots and joints itself. All 10 joints sets and the
  13 hidden fields per pedestrian were verified reachable from the supervisor (`summary.json ->
  world.pedestrian_joint_fields`, `world.joints_driven = true`).
- **Hiding-zone markers (5)**: floor discs `marker_hiding_zone_{nw,ne,sw,se,loft}` at the ground
  corner zones (+/-3.6, +/-3.6), radius 0.8 m, and on the loft (0, 3.62, layer 1). These are
  landmarks and dataset telemetry; they do not grant invisibility. Hiding is determined by whether
  any living seeker can see a hider under the core's FOV, range and LOS rules.
- **Spawn markers**: `marker_hider_{1..5}_spawn`, `marker_seeker_spawn_pad`, `marker_loft_access`.
- **Supervisor**: one `Robot` node named `arena_supervisor` with `supervisor TRUE` and
  `controller "arena_supervisor"`. It is the only controller in the world; see
  `controllers/arena_supervisor/arena_supervisor.py`.

## How the world is driven (physics-lite)

## Agent sensor contract

`ArenaCore` is the authority for policy observations in both the fast environment and Webots.
Each agent knows its own arena-local position, heading, layer and task state. Its visual sensor sees
same-layer agents and props through clear line of sight, within 150° forward field (omnidirectional
inside 1.2 m) and role-specific range (5.5 m for hiders, 6.0 m for seekers). Teammate coordinates
and state are present only while that teammate is visible. Opponents are visible live or represented
by a last-seen snapshot that ages out after 10 steps; hidden movement, capture, carry, layer and
zone changes are not reflected. Six prop slots and movable-prop occupancy marks contain visible
props only. The local occupancy grid includes the known fixed arena geometry. Radio messages reach
alive teammates on the same layer within 5.0 m and provide a token without sender coordinates.
The centralized global state remains available to training critics and analysis, not actors.

The world is the **visual / dataset front-end**; the deterministic 2D `ArenaCore`
(`lib/arena_common/core.py`) is the single rules engine shared with the fast training environment
(`training/fast_env.py`). Every 0.25 s control step the supervisor:

1. asks the two team policies (scripted / random / passive / exported NumPy GRU actor `.npz`) for
   actions, runs `ArenaCore.step`, and
2. over the next 10 basic steps (25 ms each) interpolates each pedestrian root `translation` /
   `rotation` and the 13 joint-angle fields, walking through the stock pedestrian gait tables
   (`WALK_ANGLES`, `HEIGHT_OFFSETS`), lifting the root on the loft, playing a climb transition
   (ladder), a jump hop (ramps) and a carry pose, and moves the 16 `P{i:02d}` prop solids.
   Captured hiders drop to the floor, inactive team slots (`random` team sizes) are parked below
   the floor.

The Pedestrian PROTO's own physics is not used for gameplay decisions (root poses are teleported
each basic step); dynamic simulation only renders the result. That is why the fast environment and
the Webots run produce identical outcomes for the same seed, team sizes and policies.

## Running the world

Headless (batch / fast / no rendering), controlled by environment variables through
`tools/run_webots_episodes.ps1`:

```powershell
# smoke test only (no dataset): 4 simulated seconds
powershell -ExecutionPolicy Bypass -File tools\run_webots_episodes.ps1 `
    -RunDir data/webots_runs/smoke -SmokeSeconds 4 -SmokeReport data/webots_runs/smoke_report.json

# exported MAPPO actors, 3 episodes cycling 5v5 / 4v4 / 5v5, per-team datasets written
powershell -ExecutionPolicy Bypass -File tools\run_webots_episodes.ps1 `
    -RunDir data/webots_runs/final_showcase -Episodes 3 -Seed 0 `
    -HiderPolicy data/train/sp_comm/exports/final_hider.npz `
    -SeekerPolicy data/train/sp_comm/exports/final_seeker.npz `
    -TeamSizes "5,5;4,4;5,5"
```

Open `worlds/hide_and_seek_arena.wbt` in the Webots GUI for the same run with rendering (set the
`ARENA_*` environment variables documented at the top of `arena_supervisor.py` before launching,
or simply run the script without `--batch` flags). Outputs land in `<RunDir>/`: `summary.json`,
`run_config.json`, `episodes.csv`, `datasets/hider/ep_XXX.npz`, `datasets/seeker/ep_XXX.npz`,
`datasets/{hider,seeker}/steps.jsonl`.
