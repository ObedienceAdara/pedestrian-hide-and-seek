# Pedestrian Hide-and-Seek / Cops-and-Robbers - Project Report

All numbers below come from artifacts generated on this machine and are mirrored in
`report/metrics_summary.json` (built by `training/make_report.py` from the training logs,
evaluation JSON, tournament JSON, Webots run directories and role/creativity analyses). Exact
commands are in [`configs/experiments.md`](../configs/experiments.md). Figures are in
`report/figures/`.

**Objective-version warning:** all results in this report were produced under the previous reward
and capture rules. The source now uses visibility as the seek-phase objective and gates capture on
the same visibility predicate. Existing policy files and result artifacts are preserved for
historical comparison, but they must not be presented as evaluations of the current objective.

## 0. Summary

**What was built.** A self-contained, CPU-trainable pedestrian hide-and-seek game in Webots and in
a matching vectorised fast environment:

- a 9 m × 9 m Webots arena (`worlds/hide_and_seek_arena.wbt`, 10 stock `Pedestrian` PROTO agents,
  8 fixed obstacles including a loft, 5 hiding zones, 16 movable props: 3 heavy crates, 4 light
  crates, 2 ramps, 2 ladders, 2 barrels, 3 cones) generated from `lib/arena_common/spec.py`;
- one shared deterministic 2D rules/sensing engine (`arena_common.core.ArenaCore`) used by the
  batched fast env (training/eval) and by the Webots supervisor (`controllers/arena_supervisor`);
- hider-only **mortify** (lock a prop for 10 s of seek phase, 2 charges per hider), crates that
  stack to 2.0 m, ramps for running jumps over heavy/stacked crates, ladders up to the 1.2 m loft,
  partial observability, and a radio channel limited to 5.0 m;
- two **separate** PPO/MAPPO training streams (hider, seeker), each with its own shared GRU actor,
  centralised critic, rollout buffer, checkpoints, logs and `.npz` exports; scripted/random
  baselines; BC warm starts; deterministic cross-play matrices with and without radio; a 6×6 ELO
  tournament; per-team datasets from Webots and from the fast env; post-hoc role clustering; a
  behavioural build/tool-use audit; and a Colab CPU notebook + bundle.

**Headline results (measured).**

| Item | Result | Evidence |
|------|--------|----------|
| Unit tests | 32/32 pass (29 core + 3 model/export parity) | `tests/` |
| BC warm start | 64 scripted episodes (34 hider / 30 seeker wins), 12 epochs, 46,258 hider / 48,919 seeker active samples | `data/train/bc_*/bc_meta.json` |
| Stage-1 hider (`c1_hider`) | rollout hider wins 1/27 → 5/27; eval vs scripted seeker 1.00 win, return 0.734 → 0.502 | `data/train/c1_hider/` |
| Stage-1 seeker (`c1_seeker`) | eval vs scripted hider 0.00 win (0/4) at iter 5 and 10, return −1.019 → −1.035; rollout captures 1.38 → 0.75 | `data/train/c1_seeker/` |
| Self-play (`sp_comm`, 20 iters, 102,400 env steps) | rollout hider wins 16/16 (0.62 caps) → 5/21 (3.71 caps); eval self-play hider win 1.00 throughout, captures 0.00 → 0.17; entropy rose to 4.39 (hider) / 3.89 (seeker) nats | `data/train/sp_comm/` |
| Cross-play matrix (radio on, 25 cells × 16 eps) | learned hiders win 1.000 against every seeker; 0.00 captures against learned seekers except `bc`/`ppo_stage1` vs `ppo_sp` 0.44/0.38 and `ppo_sp` vs `ppo_sp` 0.44; learned seekers never beat the scripted hider (scripted hider wins 1.000 vs each) | `data/eval/final_matrix.json` |
| Radio ablation (identical seeds) | only 1 win-rate change of 25 cells (`random` hider vs `ppo_sp` seeker 0.938 → 0.875); captures shift by ≤ 0.5/ep | `data/eval/final_matrix_nocomm.json` |
| ELO tournament (36 pairings × 8 eps) | hiders `bc` 2164.7, `ppo_stage1` 2148.9, `ppo_sp` 2134.4 (all 48–0); `scripted` 1683.4 (42–6); seekers `scripted` 1805.2 (22–26), `random` 1156.2, `ppo_sp` 973.2, `ppo_stage1` 965.6, `bc` 957.3 (each learned seeker 0–48) | `data/tournaments/main/tournament.json` |
| Webots runs | smoke (4 s) ok; showcase 3 eps all hider wins, 0.33 captures, 0 warnings / 0 missing actions; `roles_sp` 8 eps all hider wins, 0 captures; `roles_scripted` 5 eps 3–2 hider, 3.6 captures; every run `joints_driven=true` | `data/webots_runs/` |
| Build / tool-use repertoire | deterministic learned-vs-learned cells: 0 mortify, 0 stacks, 0 ramps/ladders deployed or climbed, 0 jumps; stochastic `ppo_sp` set: 5.16 mortify, 8.72 stacks, 88.16 jumps, still 0 deployments/climbs; scripted set: 3.06 mortify, 4.19 stacks, 0.88 deployments, 1.75 climbs | `data/analysis/creativity.json` |
| Post-hoc roles (Webots self-play, 33 agent-episodes/team) | hiders: 25 corner campers, 5 runners, 3 wanderers (silhouette 0.625); seekers: 18 loiterers, 11 sweepers, 4 breachers (0.395) | `data/analysis/roles/roles_ppo_sp.json` |
| Colab kit | notebook (10 code + 2 markdown cells) and bundle (20 files) built and validated locally; **not executed on Colab** | `colab/` |

**Main honest caveats.** (1) Deterministic playback of the trained actors collapses into a
hider-favoured, low-action equilibrium: the same `ppo_sp` actors beat the hiders in 23/32
*stochastic* fast-env episodes but lose 8/8 in deterministic playback (and 0/16 in the matrix).
(2) The learned seeker never surpassed the scripted seeker. (3) Learned policies never deploy a
ramp or ladder and never climb or jump in deterministic play; those affordances are exercised only
by scripted and random baselines (and jumps by stochastic self-play). (4) The radio ablation only
removes messaging at evaluation time; a training-time `--no-comm` stream was not run. (5) Webots is
a visual/dataset front-end with teleported pedestrians (physics-lite), and only a headless batch
smoke/showcase was run - no rendered GUI recording. (6) Single seed per run, short training; no
`pool` league mode. (7) Roles are descriptive clusters, not demonstrated specialisation.

**Artifact compatibility note.** These results and checkpoints predate the visibility-based team
objective and current sensor contract (visible-only agents and props, last-seen opponent snapshots,
and token-only radio). They document the earlier implementation and are not evaluations of the
current rules or observations. Retraining and rerunning the reported experiments is required.

## 1. Environment and task definition

### 1.1 Arena (generated world)

`python tools\generate_arena_world.py` writes `worlds/hide_and_seek_arena.wbt` (15,664 bytes,
sha256 `454ddd6d5cef76265c0497d2c11a2bda8d4325dc52a2e98b46ec91a59f735abe`) and
`worlds/arena_layout.json` (schema `pedestrian_arena_layout_v1`). Both are derived from
`lib/arena_common/spec.py`; the core does not read the layout JSON (`worlds/README.md`).

- Playable floor 9.0 m × 9.0 m (`HALF = 4.5`), walls 1.8 m high.
- Fixed obstacles (`S.FIXED_OBSTACLES`, 8 logical entries): west/east walls, centre block
  (0.9 × 0.9 × 1.4 m), SW/SE low covers, NW/NE walls, and the loft terrace on the north side
  (`x ∈ [−2, 2], y ∈ [3.0, 4.25]`, top 1.2 m). The world scan also lists the loft leg geometry
  (12 fixed obstacle nodes in total).
- Hiding zones (5): NW, NE, SW, SE corners at ±3.6 m on the ground (radius 0.8 m) and the loft
  zone at `(0, 3.62)` on layer 1.
- Movable props (16, `DEF P00..P15`): heavy crates ×3, light crates ×4, ramps ×2, ladders ×2,
  barrels ×2, cones ×3. Props have type-specific height, radius, carry-speed factor, stackability
  and line-of-sight blocking (heavy crate and barrel block ground-level LOS).
- Agents: 5 hider slots (0–4, orange, 1.55 m/s) and 5 seeker slots (5–9, cyan, 1.70 m/s);
  episodes use 3, 4 or 5 per team. Spawns have 0.06 m jitter.

### 1.2 Timing, phases and win condition

- Basic Webots step 25 ms; one control step = 10 basic steps = 0.25 s (`DT`).
- Prep phase 48 steps (12 s): seekers frozen, hiders move, grab/drop/deploy/stack/mortify.
- Seek phase 272 steps (68 s): both teams act, capture checks, jumps, climbs, pushes.
- Episode = 320 control steps = 80 s (3,200 Webots basic steps).
- A hider is hidden on a seek step when no living seeker can currently see it under the same
  range, FOV and LOS predicate used for capture. Capture occurs when that visibility predicate is
  true and a seeker is within 0.50 m on the same layer. Hiders win at timeout if at least one
  survives; seekers win immediately when the last hider is captured. Marked hiding zones are
  landmarks and telemetry, not automatic invisibility.

### 1.3 Actions, observations and radio

- Four discrete heads per agent: `move` (9: stop + 8 compass directions in the world frame),
  `interact` (7: none, grab, drop_deploy, push, jump, climb, mortify), `target` (7: 6 nearest props
  or none, masked to props in reach), `msg` (6: silent, spotted, need_help, building, mortified,
  breaching).
- `OBS_DIM = 244`: self state includes arena-local position and heading; the 5×5 local occupancy
  grid is world-aligned and exposes known fixed geometry plus currently visible movable props.
  Agents and props use same-layer, clear-LOS sensing with a 150° forward field, omnidirectional
  within 1.2 m, and role range of 5.5 m (hiders) or 6.0 m (seekers). Teammate state is present only
  while visible. Opponents are live when visible and otherwise represented by a last-seen snapshot
  for up to 10 steps; unseen movement, capture, carry, layer and zone changes are withheld. The six
  prop slots contain only currently visible props.
- Radio: same-layer teammates within 5.0 m receive a token and validity flag; sender offsets are
  reserved zero fields. Out-of-range or overflow deliveries are dropped. `--no-comm` removes
  delivery entirely.
- Global state `GS_DIM = 284`: 10 agents × 12 fields (pos/HALF, sin, cos, alive, layer,
  carry_type, charges, cooldown, jump, climb, in_zone) + 16 props × 10 values from offset 120 +
  globals from offset 280. The global state is used only by the centralised training critic and
  by analysis; it is not included in actor observations.

### 1.4 Building, mortify, ramps and ladders

- **Mortify** (hiders only, seek phase): within 1.15 m of a prop, costs one of 2 charges, 3 s
  cooldown; the prop is locked for 40 steps (10 s). A lock does not change collision height or
  line of sight. Seeker grab, push and mortify attempts on a reachable locked prop fail and are
  logged as `blocked_attempt`; the hiders can still manipulate it. A carried prop can still be
  dropped while locked, and a stackable prop can still be stacked on a locked base.
- **Stacking**: a dropped crate within 0.70 m of a stackable crate lands on top, up to 2.0 m.
- **Jump**: a plain jump clears colliders up to 0.65 m; a ramp-assisted jump (`RAMP_JUMP_RANGE =
  1.0 m`) clears combined ground colliders up to 1.45 m. Taller stacks are not cleared. Jump
  airtime is 2 steps at 1.9× speed.
- **Ladder / loft**: a ladder placed at the loft edge lets any agent climb (3 steps) to layer 1,
  where the loft hiding zone is; ground-layer agents cannot enter the loft footprint.
- **Push/grab**: carrying multiplies speed (heavy crate 0.42×, light 0.85×, ramp 0.75×, ladder
  0.70×, ...); each successful push moves the prop by a fixed type-dependent displacement.

### 1.5 Rewards

Zero-sum team reward: on each seek step, seekers receive +1.0 if any living hider is visible and
−1.0 if all living hiders are hidden; hiders receive the opposite. Captures add +0.30 for seekers,
terminal wins add ±1.0, and seekers retain up to ±0.015 of visible-target progress shaping.
Preparation steps receive no visibility reward. Episode returns are not clipped. Marked hiding-zone
occupancy is telemetry only. Training streams optimise their team return; both receive the same
scalar with opposite sign.

### 1.6 Webots supervisor and physics-lite architecture

`controllers/arena_supervisor/arena_supervisor.py` is the only controller. It reads the config
from `ARENA_*` environment variables, scans the scene (10 pedestrians with 13 joint fields each,
16 `DEF P00..P15` props), instantiates `ArenaCore`, resolves the two team policies (`scripted`,
`random`, `mixed_random`, `passive` or a NumPy `.npz` GRU actor), and every control step:

1. asks each team policy for actions from the same observations the fast env uses;
2. steps `ArenaCore`;
3. teleports the pedestrian roots/joints (walk-gait joint tables) and prop nodes to the kinematic
   poses, interpolated over the 10 basic steps of the control step for smooth mo-cap.

Verified by the smoke run (`data/webots_runs/smoke_report.json`): world scan `ok=true`,
`pedestrian_root_ok=10`, `pedestrian_joint_fields` present for all 10, `prop_nodes=16`,
`missing_prop_defs=[]`, `joints_driven=true`; 4.0 s simulated in 2.057 s wall (0.511 wall/sim-s),
16 control steps / 161 basic steps, 0 warnings. Consequence: contact physics, falls, balance and
cloth are **not** simulated; Webots supplies the 3D world, agent/prop visuals and the dataset
recording front-end, while the authoritative game state is the deterministic 2D `ArenaCore`.

## 2. Methods

### 2.1 Baselines

- `scripted` hider: picks a hiding zone, carries/deploys crates to build cover, mortifies props
  when a seeker is near, retreats into the zone (or climbs to the loft if a ladder is placed).
- `scripted` seeker: grid path-plans toward visible/last-known hiders, pushes blocking props away,
  mortifies-aware (avoids locked props), jumps low obstacles and climbs ladders when useful.
- `random`: uniformly random legal move/interact/target actions (message with low probability).
- `mixed_random`: 35% of the time acts randomly, otherwise stays idle (a "passive" mixture).
- `passive`: always no-op.

### 2.2 Behaviour-cloning warm start (`training/bc_warmstart.py`)

Per team, 64 scripted-vs-scripted episodes (15,363 control steps; 34 hider / 30 seeker wins) are
collected and the team's shared GRU actor is trained by supervised cross-entropy on its own active
samples only:

| Stream | Active samples | Epochs | Export | Collection time |
|--------|----------------|--------|--------|-----------------|
| hider | 46,258 | 12 | `data/policies/bc_hider.npz` | 73.75 s |
| seeker | 48,919 | 12 | `data/policies/bc_seeker.npz` | 99.46 s |

The two streams are independent: separate data, optimiser, logs (`data/train/bc_*/bc_log.csv`,
`bc_meta.json`), checkpoints and exports.

### 2.3 PPO / MAPPO with separate training streams (`training/train_mappo.py`)

- **Actor** (shared across a team's 5 slots): `obs 244 → Linear 192 → tanh → GRU 128 →` four linear
  heads (9 / 7 / 7 / 6) with action masks on target and unavailable interactions.
- **Critic** (centralised, per team): MLP 256 on `[global state (284), mean own obs (244), mean
  opponent obs (244)]`, trained on team return.
- **Optimisation**: full 320-step episodes in 16 parallel `VecEnv` instances with random team
  sizes from `5,5;4,4;3,3` and prop jitter; team-level GAE (γ 0.99, λ 0.95); PPO clip 0.2, 4
  epochs, minibatch 8 envs, lr 3e-4 (actor) / 1e-3 (critic), entropy coef 0.01, target KL 0.03
  early stop, max grad norm 0.5. Each team owns its buffers, optimisers, `log_<team>.csv`,
  checkpoints and `exports/{iter_XXX,final}_<team>.npz`.
- **Modes**: `learn`, `scripted`, `frozen`, `pool` (only `learn` via `--init-*` and `scripted` were
  used in the reported runs). `--no-comm` exists in the trainer but no training run used it.
- **Runs** (seed, total env steps = last `env_steps`, wall = last `wall_s`):

| Run | Streams | Iters × envs | Env steps | Wall | Initialisation |
|-----|---------|--------------|-----------|------|----------------|
| `c1_hider` | hider learn / seeker scripted | 10 × 16 | 51,200 | 422.9 s | `bc_hider` |
| `c1_seeker` | hider scripted / seeker learn | 10 × 16 | 51,200 | 351.5 s | `bc_seeker` |
| `sp_comm` | both learn, radio on | 20 × 16 | 102,400 | 1,266.8 s (log) / 1,378.9 s (console incl. eval) | stage-1 finals |

The `iter_s` column averages 39.7 s (`c1_hider`), 33.1 s (`c1_seeker`) and 55.6 s (`sp_comm`) on
the 4-core/8-thread i5-8250U, CPU only.

### 2.4 Evaluation, ELO and radio ablation

- `training/eval_matrix.py --config configs/eval_matrix.json`: deterministic argmax, 5v5, 16
  episodes per cell, seeds `seed + 1000 × cell_index` (cell index in nested hider × seeker order),
  batch 8, 3 workers. Entrants: hiders `scripted, random, bc, ppo_stage1, ppo_sp`; seekers
  `scripted, random, bc, ppo_stage1, ppo_sp` (25 cells = 400 episodes per run).
- The `--no-comm` run uses the same config, seeds and pairings; only message delivery and learned
  message heads are disabled (`NumpyPolicy(comm=False)`).
- `training/tournament.py`: 6 hider × 6 seeker entrants (`scripted, random, mixed_random, bc,
  ppo_stage1, ppo_sp`), 8 episodes per pairing (288 episodes), seeds `0 + 1000 × pairing index`,
  ELO start 1500, logistic update, K = 24 with ×0.9 decay per sweep over 40 sweeps; separate rat-
  ing pools for hider and seeker entrants (a seeker rating is only comparable within seekers).

### 2.5 Datasets

Both collectors write per-team files with identical tensor schemas (`obs (T,5,244)`,
`move (T,5,9)`, `interact (T,5,7)`, `target (T,5,7)`, `msg (T,5,6)` as `u8`, `can_act (T,5)`,
`actions (T,5,4) i16`, `reward (T,) f32`, `gs (T,284) f32`, `team`), plus `meta.json` /
`episodes.csv` (fast env) or `steps.jsonl` with per-step events (Webots).

| Dataset | Collector | Episodes | Policies | Steps/team | Wall |
|---------|-----------|----------|----------|------------|------|
| `data/datasets/fastenv_scripted` | fast env | 16 | scripted vs scripted | 4,279 | 127.07 s |
| `data/datasets/fastenv_ppo_sp` | fast env | 32 | `ppo_sp` vs `ppo_sp`, stochastic | 7,483 | 386.7 s |
| `data/datasets/fastenv_ppo_sp_det` | fast env | 8 | `ppo_sp` vs `ppo_sp`, deterministic | 2,560 | 77.82 s |
| `data/webots_runs/final_showcase` | Webots | 3 | `ppo_sp` vs `ppo_sp` | 960 control | 80.33 s |
| `data/webots_runs/roles_sp` | Webots | 8 | `ppo_sp` vs `ppo_sp` | 2,560 control | 676.19 s |
| `data/webots_runs/roles_scripted` | Webots | 5 | scripted vs scripted | 1,162 control | 139.94 s |

### 2.6 Analysis and Colab kit

- `training/roles.py`: KMeans (k = 3) per team on standardised per-(episode, agent) behaviour
  features from the `gs` tensor and `steps.jsonl`; labels are assigned post hoc from centroid
  thresholds; nothing is used during play.
- `training/analyze_creativity.py`: counts constructive/tool events and per-episode counters
  (`mortify, grab, drop, deploy, stack, push, ramp_jump, ladder_climb, blocked_attempt, capture`,
  messages) from Webots `steps.jsonl`, fast-env `episodes.csv` and matrix summaries. "Creativity"
  is operationalised as observed build/tool-use repertoire; it is not a learned reward or score.
- Colab kit: `tools/make_colab_notebook.py` → `colab/hide_seek_colab.ipynb`;
  `tools/make_colab_bundle.py` → `colab/hide_seek_colab_bundle.zip` (20 files: `lib/`, selected
  `training/` scripts, tests, `configs/eval_matrix.json`, `data/policies/bc_*.npz`, notebook,
  `COLAB_README.md`; manifest in `colab/bundle_manifest.json`). All notebook code cells compile;
  the bundle was assembled and inspected locally. **It was not run on Colab.**

## 3. Results

### 3.1 Behaviour cloning

The results in this section and the rest of Section 3 predate the objective update described above.
They are historical results for the old rules and must be regenerated for the current reward and
capture semantics.

BC was only a warm start; its quality is visible in the matrix (Section 3.3) where the BC actors
play directly as `bc`: the BC hider wins 16/16 against every seeker, and the BC seeker forces
1.31–2.00 captures against scripted/random hiders (the most captures of any learned seeker) but 0
against learned hiders except `ppo_sp` (0.44). Figures: `bc_hider` / `bc_seeker` logs in
`data/train/bc_*/bc_log.csv`.

### 3.2 PPO training runs

**Stage 1 - hider learns vs scripted seeker (`c1_hider`, seed 0).** Rollout (stochastic) over 16
envs: hider win rate 1/27 = 0.037 at iter 1 → 5/27 = 0.185 at iter 10; mean captures 4.00 → 3.89;
capture and terminal terms keep the return negative (−2.25 → −1.97). Eval (deterministic, 4 eps,
seeds 5000 + iter): trained hider vs scripted seeker wins 4/4 at iter 5 and 10 with hider return
+0.7338 → +0.5017. `selfplay_*` duplicates this cell (the seeker stream is `scripted`);
`seeker_vs_scripted` in this run is the scripted-vs-scripted baseline on the eval seeds because
neither side is the trained actor there.

**Stage 1 - seeker learns vs scripted hider (`c1_seeker`, seed 0).** Rollout: hider (scripted)
wins 16/16 at every iteration; mean captures 1.38 (iter 1) → 1.31 (5) → 0.75 (10). Eval
(deterministic, 4 eps): trained seeker vs scripted hider wins 0/4 at iter 5 and 10, seeker return
−1.019 → −1.035. `selfplay_*` duplicates this cell (hider return +1.019 / +1.035); the
`hider_vs_scripted` column in this run is the scripted-vs-scripted baseline on the same eval seeds
(0.75 at iter 5, 0.00 at iter 10). So 10 iterations of PPO did not move the seeker past the
scripted hider; it slightly reduced its stochastic rollout captures.

**Stage 2 - self-play with radio (`sp_comm`, seed 1, 20 iters).** Starting from both stage-1
final exports (`data/train/c1_*/exports/final_*.npz`), both streams learn. Rollout milestones:

| Iter | Completed | Hider wins | Captures | Hider return | Hider entropy | Seeker entropy |
|------|-----------|------------|----------|--------------|---------------|----------------|
| 1 | 16 | 16 | 0.62 | +0.587 | 3.10 | 3.44 |
| 5 | 16 | 15 | 2.31 | −0.04 | 3.40 | 3.54 |
| 10 | 16 | 16 | 1.38 | +0.43 | 3.88 | 3.52 |
| 15 | 16 | 14 | 1.62 | +0.10 | 3.94 | 3.82 |
| 16 | 16 | 11 | 2.62 | −0.57 | 3.95 | 3.81 |
| 20 | 21 | 5 | 3.71 | −1.77 | 4.39 | 3.89 |

Pooled over the 20 rollouts the hider win rate is 0.771 (198/257 completed episodes), pooled mean
captures 2.16/ep. Eval every 5 iters (deterministic, 6 eps):

| Iter | hider vs scripted win / return | seeker vs scripted win / return | self-play hider win / captures / hider return |
|------|-------------------------------|--------------------------------|-----------------------------------------------|
| 5 | 1.00 / +0.761 | 0.00 / −1.028 | 1.00 / 0.00 / +1.000 |
| 10 | 1.00 / +0.915 | 0.00 / −1.048 | 1.00 / 0.00 / +1.000 |
| 15 | 1.00 / +0.570 | 0.00 / −0.995 | 1.00 / 0.00 / +1.004 |
| 20 | 1.00 / +0.596 | 0.00 / −0.728 | 1.00 / 0.17 / +0.893 |

Interpretation: the *stochastic* self-play rollouts show seekers progressively capturing more
(0.62 → 3.71 captures/ep, hider win rate falling to 5/21 by the last iteration), yet the
*deterministic argmax* self-play eval stays hider-dominated (hider win 1.00 throughout) with
captures only appearing at iter 20 (1 capture in 6 episodes). Entropy rose over training instead
of collapsing, i.e. the stochastic policy did not converge to a sharp deterministic strategy.
Stage-1 evals use only 4 episodes, so one episode moves a win rate by 0.25; the scripted-vs-
scripted baseline column jumping between 0.25 and 1.00 across the two stage-1 evals illustrates
that noise.

![Training curves](figures/training_curves.png)

### 3.3 Final cross-play matrix (deterministic, radio on)

`data/eval/final_matrix.json` (400 episodes, 529.68 s wall, 3 workers, 5v5, 16 episodes/cell,
seeds 0 + 1000 × cell index, prop jitter on). Upper number per cell = hider win rate (16 eps),
lower = mean captures per episode (of up to 5 hiders).

| Hider \ Seeker | scripted | random | bc | ppo_stage1 | ppo_sp |
|----------------|----------|--------|----|------------|--------|
| scripted | 0.500 / 4.12 | 1.000 / 1.25 | 1.000 / 0.00 | 1.000 / 0.00 | 1.000 / 0.12 |
| random | 0.000 / 5.00 | 0.875 / 3.69 | 1.000 / 1.75 | 1.000 / 1.69 | 0.938 / 2.06 |
| bc | 1.000 / 1.31 | 1.000 / 2.00 | 1.000 / 0.00 | 1.000 / 0.00 | 1.000 / 0.44 |
| ppo_stage1 | 1.000 / 0.62 | 1.000 / 1.25 | 1.000 / 0.00 | 1.000 / 0.00 | 1.000 / 0.38 |
| ppo_sp | 1.000 / 0.69 | 1.000 / 1.31 | 1.000 / 0.00 | 1.000 / 0.00 | 1.000 / 0.44 |

Key readings:

- **Every learned hider beats every seeker 16/16**: all 15 cells with a learned hider (`bc`,
  `ppo_stage1`, `ppo_sp` rows) have win rate 1.000. The only cells where the seeker wins any
  episode are `scripted` vs `scripted` (8/16), `random` vs `scripted` (16/16), `random` vs
  `random` (2/16) and `random` vs `ppo_sp` (1/16).
- **The scripted seeker is the only seeker that captures learned hiders consistently**: 1.31
  captures vs `bc`, 0.62 vs `ppo_stage1`, 0.69 vs `ppo_sp`; yet the hiders still win all 16 games
  because at least one of the 5 survives. Learned seekers get 0.00 captures against `bc` /
  `ppo_stage1` hiders; against `ppo_sp` hiders `bc` and `ppo_sp` seekers get 0.44 and
  `ppo_stage1` 0.38 captures/ep, still 0 wins.
- **Scripted hider vs scripted seeker is balanced/noisy** (8/16 hider wins, 4.12 captures/ep,
  mean length 229.9 steps - seekers win early in the episodes they win).

Per-cell action/tool counters from the same matrix (team totals per episode, both teams counted;
`deploy`/`climb`/`jump` include seeker actions, `mortify` is hider-only):

| Hider | Seeker | mortify | stacks | deploy | climb | jumps | blocked | msgs sent / delivered | conceal agent-steps |
|-------|--------|---------|--------|--------|-------|-------|---------|-----------------------|---------------------|
| scripted | scripted | 3.75 | 7.69 | 1.12 | 2.75 | 0.0 | 2.88 | 1230 / 3091 | 270.8 |
| scripted | ppo_sp | 4.88 | 5.38 | 1.19 | 0.94 | 0.0 | 2.81 | 2445 / 6912 | 630.0 |
| random | scripted | 4.69 | 4.94 | 0.19 | 0.31 | 93.6 | 6.38 | 369 / 1006 | 162.1 |
| random | random | 8.56 | 27.19 | 0.44 | 0.12 | 451.8 | 3.38 | 318 / 582 | 379.8 |
| bc | scripted | 0.00 | 0.00 | 0.00 | 0.00 | 0.0 | 0.00 | 2588 / 6516 | 39.3 |
| bc | random | 0.00 | 14.25 | 0.00 | 0.00 | 250.2 | 0.00 | 1425 / 3468 | 199.0 |
| bc | bc | 0.00 | 0.00 | 0.00 | 0.00 | 0.0 | 0.00 | 2960 / 9360 | 9.2 |
| bc | ppo_sp | 0.00 | 0.00 | 0.00 | 0.00 | 0.0 | 0.00 | 2710 / 8060 | 105.6 |
| ppo_stage1 | scripted | 0.00 | 0.00 | 0.00 | 0.00 | 0.0 | 0.00 | 2660 / 7105 | 645.6 |
| ppo_stage1 | ppo_sp | 0.00 | 0.00 | 0.00 | 0.00 | 0.0 | 0.00 | 2600 / 5465 | 748.6 |
| ppo_sp | scripted | 0.00 | 0.00 | 0.00 | 0.00 | 0.0 | 0.00 | 2125 / 6651 | 349.6 |
| ppo_sp | random | 0.00 | 12.31 | 0.00 | 0.00 | 250.2 | 0.00 | 877 / 2280 | 563.9 |
| ppo_sp | ppo_sp | 0.00 | 0.00 | 0.00 | 0.00 | 0.0 | 0.00 | 2055 / 4842 | 483.5 |

(Full 25-cell table in `report/metrics_summary.json` → `eval_matrix.final_matrix.cells`.) Every
row with a learned hider (`bc`, `ppo_stage1`, `ppo_sp`) has `mortify = 0`; against learned
seekers it also has `stack = 0`, `deploy = 0`, `climb = 0` and `jump = 0`. Learned agents
therefore never mortify, stack, deploy, climb or jump in deterministic learned-vs-learned play;
the nonzero stacks/jumps in learned-hider rows against `random` seekers (and the single 0.12
deploy in `ppo_stage1` vs `random`) come from the random seeker's own actions. Blocked attempts
against mortified props are 0 in learned-vs-learned cells (nothing is locked); against scripted
or random hiders, learned seekers do register blocked attempts (0.69–3.00 per episode vs random
hiders, 2.81 for `ppo_sp` seeker vs scripted hider), i.e. they do try to touch locked props when
they meet them. Learned hiders can win 16/16 with almost no concealment (`bc` vs `bc`: 9.2
agent-steps in zone out of 1,600 possible, vs 270.8 for scripted vs scripted) because learned
seekers do not reach them.

![Evaluation matrix radio on](figures/eval_matrix.png)

### 3.4 Radio ablation (radio on vs off, identical pairings and seeds)

`data/eval/final_matrix_nocomm.json` (400 episodes, 1,022.0 s wall, same config/seeds, run while
Webots and dataset collection shared the CPU). Hider win rate / mean captures per cell:

| Hider \ Seeker | scripted | random | bc | ppo_stage1 | ppo_sp |
|----------------|----------|--------|----|------------|--------|
| scripted | 0.500 / 4.12 | 1.000 / 1.25 | 1.000 / 0.00 | 1.000 / 0.00 | 1.000 / 0.25 |
| random | 0.000 / 5.00 | 0.875 / 3.69 | 1.000 / 1.69 | 1.000 / 2.06 | 0.875 / 2.38 |
| bc | 1.000 / 1.00 | 1.000 / 2.12 | 1.000 / 0.00 | 1.000 / 0.00 | 1.000 / 0.31 |
| ppo_stage1 | 1.000 / 0.56 | 1.000 / 1.75 | 1.000 / 0.00 | 1.000 / 0.00 | 1.000 / 0.50 |
| ppo_sp | 1.000 / 0.62 | 1.000 / 1.19 | 1.000 / 0.00 | 1.000 / 0.00 | 1.000 / 0.44 |

Cells that changed (12 of 25, all but one only in captures):

| Pairing | win on → off | captures on → off |
|---------|--------------|-------------------|
| scripted vs ppo_sp | 1.000 → 1.000 | 0.125 → 0.250 |
| random vs bc | 1.000 → 1.000 | 1.750 → 1.688 |
| random vs ppo_stage1 | 1.000 → 1.000 | 1.688 → 2.062 |
| random vs ppo_sp | **0.938 → 0.875** | 2.062 → 2.375 |
| bc vs scripted | 1.000 → 1.000 | 1.312 → 1.000 |
| bc vs random | 1.000 → 1.000 | 2.000 → 2.125 |
| bc vs ppo_sp | 1.000 → 1.000 | 0.438 → 0.312 |
| ppo_stage1 vs scripted | 1.000 → 1.000 | 0.625 → 0.562 |
| ppo_stage1 vs random | 1.000 → 1.000 | 1.250 → 1.750 |
| ppo_stage1 vs ppo_sp | 1.000 → 1.000 | 0.375 → 0.500 |
| ppo_sp vs scripted | 1.000 → 1.000 | 0.688 → 0.625 |
| ppo_sp vs random | 1.000 → 1.000 | 1.312 → 1.188 |

The remaining 13 cells (including scripted vs scripted and every learned-hider vs learned-seeker
cell except the ones listed) are bit-identical in win rate and captures. The delivered-message
count is 0 in every no-comm cell; scripted and random senders still emit their token (sent counts
unchanged), while learned actors send zero messages unless their opponent is scripted/random. The one
win-rate difference is a single episode of 16 (random hider vs ppo_sp seeker). With this training
budget the radio channel has **no measurable effect** on the outcome of trained policies; it only
matters for scripted policies' throughput. A training-time `--no-comm` stream was not run, so this
is an evaluation-time ablation only.

![Radio ablation](figures/eval_comm_ablation.png)

### 3.5 ELO tournament (`data/tournaments/main/`, 2026-12)

6 hider × 6 seeker entrants, 8 episodes per pairing (288 episodes, 5v5, deterministic, radio on),
seed 0 + 1000 × pairing index, wall 390.55 s, 3 workers. ELO: start 1500, K = 24, 0.9 decay over
40 sweeps. Ratings are comparable **within** a role only.

| Role | Entrant | ELO | Games | Wins | Losses | Win rate |
|------|---------|-----|-------|------|--------|----------|
| hider | bc | 2164.7 | 48 | 48 | 0 | 1.000 |
| hider | ppo_stage1 | 2148.9 | 48 | 48 | 0 | 1.000 |
| hider | ppo_sp | 2134.4 | 48 | 48 | 0 | 1.000 |
| hider | scripted | 1683.4 | 48 | 42 | 6 | 0.875 |
| hider | mixed_random | 1585.3 | 48 | 40 | 8 | 0.833 |
| hider | random | 1477.6 | 48 | 38 | 10 | 0.792 |
| seeker | scripted | 1805.2 | 48 | 22 | 26 | 0.458 |
| seeker | random | 1156.2 | 48 | 2 | 46 | 0.042 |
| seeker | ppo_sp | 973.2 | 48 | 0 | 48 | 0.000 |
| seeker | ppo_stage1 | 965.6 | 48 | 0 | 48 | 0.000 |
| seeker | bc | 957.3 | 48 | 0 | 48 | 0.000 |
| seeker | mixed_random | 948.1 | 48 | 0 | 48 | 0.000 |

Pairing highlights (hider wins – seeker wins):

- `scripted` hider vs `scripted` seeker: 2–6 (the only pairing where the scripted seeker beats a
  scripted-level hider in this seed block; the 16-episode matrix cell split 8–8, first 8 seeds
  here give 2–6 because the tournament pairing uses seeds 0–7).
- `scripted` hider vs each learned seeker: 8–0, with 0.00 captures against `bc` and `ppo_stage1`
  and 0.50 against `ppo_sp` (4 captures in 8 episodes).
- Each learned hider vs `scripted` seeker: 8–0, with 1.25 (`bc`), 0.75 (`ppo_stage1`) and 0.50
  (`ppo_sp`) captures per episode.
- Every learned seeker lost all 48 games (against scripted, random, mixed_random and all three
  learned hiders). The `random` seeker's only 2 wins were the 2 episodes it took against the
  `random` hider in the 6–2 `random` vs `random` pairing.

![Hider ELO ratings](figures/elo_ratings.png)
![Seeker ELO ratings](figures/elo_ratings_seeker.png)

The tournament reproduces the matrix conclusion on a different seed block and with the extra
`mixed_random` entrant: learned hiders and the scripted seeker are the strong entrants; learned
seekers are the weakest.

### 3.6 Webots runs and datasets

All runs were headless (`webots.exe --batch --mode=fast --no-rendering --minimize`) via
`tools/run_webots_episodes.ps1`. Every run reported `ok=true`, `joints_driven=true`,
`missing_actions=0`, `warnings=[]`.

| Run | Episodes (teams) | Hider wins | Mean captures | Mean hider return | Wall / sim | Control / basic steps |
|-----|------------------|-----------|---------------|-------------------|------------|-----------------------|
| smoke (`smoke_report.json`) | 4.0 s, 5v5 | – | 0 | 0 | 2.057 s / 4.025 s (0.511/s) | 16 / 161 |
| `final_showcase` | 3 (5v5, 4v4, 5v5) | 3/3 | 0.33 | +0.830 | 80.33 s / 240.03 s (0.335/s) | 960 / 9,601 |
| `roles_sp` | 8 (5v5, 4v4, 3v3 ×2 + 5v5, 4v4) | 8/8 | 0.00 | +0.927 | 676.19 s / 640.03 s (1.057/s) | 2,560 / 25,601 |
| `roles_scripted` | 5 (5v5, 4v4, 3v3, 5v5, 4v4) | 3/5 | 3.60 | −0.993 | 139.94 s / 290.53 s (0.482/s) | 1,162 / 11,621 |

`roles_sp` ran while the eval chain and dataset collection shared the CPU (episode walls ranged
22.5–172.5 s; launcher elapsed 701.5 s including startup vs 676.19 s supervisor time). The
scripted Webots run also matches the fast-env scripted datasets qualitatively (hiders win 3/5 in
Webots vs 11/16 in the 16-episode fast-env set) while exercising building:

| Run | Episode | Teams | Winner | Steps | Captures | Hider return | Mortify | Stacks | Deploys | Climb |
|-----|---------|-------|--------|-------|----------|--------------|---------|--------|---------|-------|
| `final_showcase` | 0 | 5v5 | hider | 320 | 0 | +0.9377 | 0 | 0 | 0 | 0 |
| | 1 | 4v4 | hider | 320 | 0 | +0.8755 | 0 | 0 | 0 | 0 |
| | 2 | 5v5 | hider | 320 | 1 | +0.6771 | 0 | 0 | 0 | 0 |
| `roles_scripted` | 0 | 5v5 | seeker | 124 | 5 | −2.6795 | 3 | 4 | 2 | 4 |
| | 1 | 4v4 | seeker | 78 | 4 | −2.2504 | 2 | 3 | 1 | 0 |
| | 2 | 3v3 | hider | 320 | 2 | +0.2089 | 2 | 4 | 1 | 0 |
| | 3 | 5v5 | hider | 320 | 4 | −0.2969 | 4 | 5 | 0 | 0 |
| | 4 | 4v4 | hider | 320 | 3 | +0.0549 | 4 | 3 | 1 | 0 |

Totals for `roles_scripted`: 15 mortify casts, 19 stacks, 5 deployments, 4 ladder climbs, 8
seeker blocked attempts, 5,132 messages sent / 8,706 delivered. Totals for `roles_sp` (8 eps):
0 mortify, 0 stacks, 0 deployments, 0 climbs, 0 jumps, 0 blocked attempts, 12,131 messages sent /
20,469 delivered - learned self-play in Webots only moves and talks. `final_showcase` totals: 5,652
messages sent / 10,159 delivered, nothing else.

Datasets: each run directory contains `datasets/hider/ep_XXX.npz`, `datasets/seeker/ep_XXX.npz`
(separate per team; `final_showcase` 8 files = 6 npz + 2 jsonl; `roles_sp` 18 files = 16 npz + 2
jsonl; `roles_scripted` 12 files = 10 npz + 2 jsonl), `episodes.csv`, `run_config.json`,
`summary.json` and `steps.jsonl` with per-step actions/rewards/events. Trajectory plot:

![Webots trajectories](figures/webots_trajectories.png)
![Webots episodes](figures/webots_episodes.png)

The trajectories make the deterministic self-play behaviour clear: hiders run from spawn into a
corner/zone vicinity and then remain nearly stationary (orange dots), while seekers bunch up in
the lower half or drift to a few waypoints; in episode 2 one hider is captured in the south-west
quadrant. The scripted run exercises the whole repertoire (climbing the loft in ep 0, captures in
the first two episodes).

### 3.7 Stochastic vs deterministic play, and the build/tool-use repertoire

`data/analysis/creativity.json` (built by `training/analyze_creativity.py`) compares the
fast-env datasets and Webots runs:

| Dataset / run | Eps | Hider wins | Captures | Mortify | Stacks | Deploys | Ladder climbs | Jumps (ramp jumps) | Msgs sent / delivered |
|---------------|-----|-----------|----------|---------|--------|---------|---------------|--------------------|-----------------------|
| `fastenv_scripted` (det.) | 16 | 11 | 2.81 | 3.06 | 4.19 | 0.88 | 1.75 | 0 (0) | 1,234 / 2,381 |
| `fastenv_ppo_sp` (stoch.) | 32 | 9 | 3.75 | 5.16 | 8.72 | 0.00 | 0.00 | 88.16 (0) | 1,024 / 1,630 |
| `fastenv_ppo_sp_det` (det.) | 8 | 8 | 0.63 | 0.00 | 0.00 | 0.00 | 0.00 | 0 (0) | 1,301 / 1,996 |
| Webots `roles_sp` (det.) | 8 | 8 | 0.00 | 0 | 0 | 0 | 0 | 0 (0) | 12,131 / 20,469 (totals) |
| Webots `roles_scripted` (det.) | 5 | 3 | 3.60 | 15 (tot.) | 19 (tot.) | 5 (tot.) | 4 (tot.) | 0 | 5,132 / 8,706 (totals) |

Mean counters per episode in the fast-env sets are team totals across both teams. Findings:

1. **Stochastic vs deterministic gap.** The same `ppo_sp` actors, sampled stochastically on the
   same seed policy as the training rollouts (seed 1, 32 eps), give the seekers 23/32 wins, 3.75
   captures, 5.16 mortify casts and 8.72 stacks per episode; deterministic argmax playback (seed
   1, first 8 episodes, 8 eps) gives hiders 8/8 wins, 0.63 captures and zero build actions.
   Deterministic plays of the same actors in the matrix (16 eps, seed 0) agree: 1.000 hider wins,
   0.44 captures. Stochastic play also differs in which actions are sampled: `jumps` average
   88.16/ep in the stochastic set (samples of the jump head) but 0 in deterministic play.
2. **No ramp/ladder use by learned policies.** Deployments = 0 and ladder climbs = 0 in all
   `ppo_sp` datasets and Webots runs (deployments 0/32 and ladder climbs 0/32 in the stochastic
   fast-env set); the learned actors do mortify and stack stochastically but never place a ramp or
   ladder or use the loft, even though the scripted policies do (0.88 deploy events - ramp/ladder
   placement - per episode and 1.75 ladder climbs per episode in the scripted fast-env set, where
   12/16 episodes contain a deploy and 11/16 a climb; 5 deploy events and 4 ladder climbs in 5
   Webots episodes; the loft cluster appears once in the scripted Webots roles). In the scripted
   Webots run mortify is cast on 7 distinct props (cone, heavy crate, light crate, ramp, ladder
   types) and 3 distinct props are deployed (ramp and ladder types). Ramps and ladders therefore
   remain affordances the learned policies did not acquire in this budget; ramp-assisted jumps
   are 0 in every dataset and matrix cell.
3. **Mortify and stacking are learned only stochastically**: 5.16 mortify casts and 8.72 stacks
   per episode, with at least one mortify and one stack in all 32/32 stochastic `ppo_sp` episodes
   (vs scripted 3.06 mortify and 4.19 stacks per episode, 16/16 episodes). Both vanish under
   deterministic argmax (0.00 in `fastenv_ppo_sp_det` and in all learned-vs-learned matrix cells),
   so they are not part of a robust deterministic strategy.

### 3.8 Post-hoc role analysis (Webots datasets)

KMeans k = 3 per team on standardised behaviour features; labels are assigned after clustering
from centroid thresholds and are descriptive only (no role is assigned during play, no role
conditioning exists in the policy). Three Webots runs were analysed (outputs in
`data/analysis/roles/`, figures `report/figures/roles_<tag>_{hider,seeker}.png`):

| Run (episodes) | Team | Agents | Silhouette | Cluster labels (n) |
|----------------|------|--------|------------|--------------------|
| `roles_sp` (8, `ppo_sp` self-play) | hider | 33 | 0.625 | corner_camper 25, runner 5, wanderer 3 |
| | seeker | 33 | 0.395 | loiterer 18, sweeper 11, breacher 4 |
| `final_showcase` (3, `ppo_sp` self-play) | hider | 14 | 0.472 | corner_camper 10, runner 3, wanderer 1 |
| | seeker | 14 | 0.339 | prop_handler 10, sweeper 3, breacher 1 |
| `roles_scripted` (5, scripted) | hider | 21 | 0.320 | fortifier 18, runner 2, loft_denizen 1 |
| | seeker | 21 | 0.296 | closer 11, chaser 2, breacher 8 |

Centroid highlights (raw values per agent-episode):

- `roles_sp` hiders: corner_camper path 1.9 m, speed 0.02 m/s, still 98%, in-zone 33%, prop ops 0;
  runner path 7.9 m, speed 0.10 m/s, zone 1%; wanderer path 3.4 m, zone 1%. Even the "runner"
  cluster moves < 8 m in an 80 s episode (scripted runner: 118.3 m). All hider clusters have
  prop_ops 0, mortify 0, climbs 0.
- `roles_sp` seekers: loiterer path 3.3 m, prop ops 1.5, still 97%; sweeper path 7.6 m, prop ops
  4.9, in-zone 14%; breacher path 5.6 m, prop ops 5.75, still 95%. All clusters have captures 0 and
  blocked 0; "prop ops" counts grabs/pushes/drops without any mortify or deploy.
- `roles_scripted` hiders: fortifier path 31.0 m, speed 1.31 m/s, prop ops 3.9, mortify 0.72;
  runner path 118.3 m, prop ops 7.5, mortify 1.0, message rate 1.0; loft_denizen climbs 1.0,
  loft 27%. Seekers: chaser path 95.4 m, captures 0.5; breacher path 105.8 m, blocked 0.75,
  captures 0.62, prop ops 4.5; closer path 24.3 m, captures 1.09, prop ops 2.0.

Interpretation: clusters describe how much each agent moved and interacted, not a division of
labour. Self-play roles are "mostly stationary hiders" and "loitering / prop-touching seekers";
only the scripted run shows distinct builder vs runner vs loft-climber hider profiles and
fast-breaching vs slow-closing seeker profiles. There is no evidence that emergent hider/seekers
specialisation (blocker, scout, chaser) arises from the learned policies. Silhouette values are
moderate (0.30–0.63) and the label suffixes (`_2`, `_3` in older runs) were removed by the final
threshold table; labels are heuristic names for clusters.

![Hider roles self-play](figures/roles_ppo_sp_hider.png)
![Seeker roles self-play](figures/roles_ppo_sp_seeker.png)
![Hider roles scripted](figures/roles_scripted_hider.png)
![Seeker roles scripted](figures/roles_scripted_seeker.png)

## 4. Discussion and limitations

### What is verified working

- **Shared deterministic core**: 29 core tests pass (geometry, rules, mortify lock, stacking,
  ramps, ladders, capture/LOS, radio, obs/GS layout, scripted policies, env API); the vectorised
  fast env and the Webots supervisor run the same `ArenaCore`.
- **Neural pipeline end to end**: Torch GRU actor → `.npz` export → pure-NumPy runtime; 3 parity
  tests pass; the exported actors drive both the fast env and Webots (960 control steps in
  `final_showcase`, 2,560 in `roles_sp`, 0 missing actions, 0 warnings).
- **Separate training streams and datasets**: own actor/critic/buffer/checkpoints/exports per
  team in training; separate per-team datasets in Webots and fast env; distinct
  `log_hider.csv` / `log_seeker.csv`.
- **Reproducible evaluation**: deterministic matrices (comm on/off) with identical seeds, a 36-
  pairing ELO tournament, dataset collection and report regeneration from artifacts.
- **Webots world**: 10 stock `Pedestrian` PROTO agents with 13 joint fields each, 16 `DEF P00..P15`
  props, 8 fixed obstacles, 5 zone markers; headless runs verified from `summary.json`.

### What did not work as hoped

- **Learned seeker is weak.** Stage-1 PPO seeker stayed at 0/4 vs the scripted hider and 0.75
  captures/ep in stochastic rollouts; in the final matrix every learned seeker loses to the
  scripted hider; in the tournament each learned seeker goes 0–48 and ELO < 1000 (vs 1805 for
  the scripted seeker). Behaviour cloning alone (no PPO) is the best learned seeker.
- **Self-play is hider-dominated under deterministic evaluation.** All learned hiders win 1.000
  in the matrix and 48/48 in the tournament; the only seeker wins against them come in
  stochastic rollouts. The `sp_comm` stochastic rollouts do show the seeker improving (captures
  0.62 → 3.71, hider win 16/16 → 5/21), but that progress does not transfer to deterministic
  argmax play. A likely contributor is the high-entropy, multi-modal action distribution
  (entropy rose to 4.39 nats over 4 heads; the argmax picks one mode and the teams cycle); this
  is a hypothesis, not a verified cause.
- **No ramp/ladder behaviour emerged** in deterministic play and no deployment at all in any
  dataset; learned hiders never used hiding zones in the `bc`/`ppo_stage1` mirror cells yet still
  survived, because learned seekers rarely reach them. The rich build mechanics are exercised
  mainly by scripted agents (and random seekers jumping).
- **Radio ablation is flat.** Turning messaging off changed one win-rate cell (1/16 episodes)
  and otherwise only small capture counts; learned actors send nothing when comm is off. The
  channel is implemented and tested, but this training budget does not produce a measurable
  reliance on it. No training-time `--no-comm` run was performed, so we cannot claim that
  training without radio would be worse or better.
- **Webots is physics-lite.** Pedestrians and props are teleported to kinematic poses; there is no
  contact dynamics. The Webots runs demonstrate visual/dataset integration and rule consistency
  with the fast env (e.g. `final_showcase` returns match a fast-env replay of the same episodes
  to 1e-6), not emergent physics. Only headless batch runs were made; no GUI video was recorded.

### Not run / open

- Training with `--no-comm` (only evaluation), `pool` league mode, more seeds, longer runs,
  reward shaping experiments, or curriculum variants beyond `c1_*` → `sp_comm`.
- Any execution of the Colab notebook on Colab (built and locally validated only).
- A GUI-rendered Webots recording or human-viewer demo.
- Fine-grained per-agent credit assignment inside a team (teams share a scalar reward; roles are
  post hoc only).

### Recommended next steps

1. **Seeker learning signal**: the scripted seeker is a strong teacher; distill its action
   distribution (BC) more aggressively and add self-play against a mixture of scripted and
   frozen hider snapshots (pool) so the seeker sees hiders that do not simply stand still.
2. **Reduce stochastic/deterministic gap**: tune entropy coefficient / temperature, evaluate with
   sampled actions at low temperature, and report both; the deterministic argmax equilibrium
   hides the stochastic progress that `sp_comm` rollouts show.
3. **Incentivise ramp/ladder/loft use**: the scripted hider already climbs the loft; add scripted
   hider snapshots that use ladders in the pool and check whether mortify/deploy events receive
   enough reward signal in the 320-step horizon.
4. **Evaluate with more episodes and seeds**; 4-episode stage-1 evals have 0.25 granularity and
   16-episode matrix cells still have ±0.25 95% CIs on most win rates.
5. **Colab run** to obtain longer CPU training and multiple seeds, then bring the exported `.npz`
   actors back for Webots matrix evaluation.

## 5. Reproducibility and artifacts

Commands: [`configs/experiments.md`](../configs/experiments.md). Figures and all quoted numbers:
`report/metrics_summary.json` (regenerate with `python training\make_report.py`; it skips missing
sources with a warning, none are missing in the final state).

| Artifact | Path |
|----------|------|
| World + layout | `worlds/hide_and_seek_arena.wbt`, `worlds/arena_layout.json`, `worlds/README.md` |
| Rules/spec/tests | `lib/arena_common/*.py`, `tests/test_core.py`, `tests/test_models.py` |
| BC warm starts | `data/policies/bc_{hider,seeker}.npz`, `data/train/bc_{hider,seeker}/` |
| Training runs | `data/train/{c1_hider,c1_seeker,sp_comm}/` (logs, console, checkpoints, exports) |
| Final actors | `data/policies/bc_*.npz`, `data/train/c1_*/exports/final_*.npz`, `data/train/sp_comm/exports/final_*.npz` |
| Eval matrices | `data/eval/final_matrix.json`, `data/eval/final_matrix_nocomm.json`, `data/eval/*.log`, `*.exit` |
| Tournament | `data/tournaments/main/{tournament.json,matches.json,matches.csv,ratings.csv,REPORT.md}` |
| Fast-env datasets | `data/datasets/fastenv_{scripted,ppo_sp,ppo_sp_det}/` |
| Webots runs | `data/webots_runs/{smoke_report.json,final_showcase,roles_sp,roles_scripted}/` |
| Roles & creativity | `data/analysis/roles/*`, `data/analysis/creativity.json` |
| Report | `report/REPORT.md`, `report/metrics_summary.json`, `report/figures/*.png` (14 figures) |
| Colab kit | `colab/hide_seek_colab.ipynb`, `colab/hide_seek_colab_bundle.zip`, `colab/bundle_manifest.json` |

Checks run at the end: `python -m compileall -q lib training controllers tools` (exit 0);
`python -m unittest tests.test_core tests.test_models` → 32 tests OK. Timing record: BC
collection 73.75 s + 99.46 s; stage 1 422.9 s + 351.5 s; self-play 1,266.8 s log wall (1,378.9 s
console); matrix 529.7 s comm / 1,022.0 s no-comm; tournament 390.55 s; fast-env datasets 127.1 +
386.7 + 77.8 s; Webots smoke 2.1 s (plus interpreter/startup), showcase 80.3 s, `roles_sp` 676.2 s
supervisor (701.5 s launcher), `roles_scripted` 139.9 s. All on one CPU-only i5-8250U laptop with
Python 3.13, torch 2.16.0+cpu, numpy, scikit-learn, matplotlib; no new packages installed, no
global configuration changed.

Hygiene: the sibling project `../epuck-hide-and-seek` was not modified (its newest file is dated
2026-12-28 05:37, before this project's first file at 2026-12-28 07:56). This project is not a git
repository and nothing was committed or pushed. Leftover temporary files: `data/_parity_test.npz`
(export parity check), empty Webots batch logs `data/webots_runs/*.log` and the wrapper console
logs `*_run.log` / `*.err`; they are harmless and were kept for traceability.
