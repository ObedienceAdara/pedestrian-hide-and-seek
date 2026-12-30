# Pedestrian Hide-and-Seek / Cops-and-Robbers Arena (Webots + MAPPO)

A self-contained multi-agent RL project: 3–5 Webots `Pedestrian` humans per team play
hide-and-seek-build-breach in a 9 m × 9 m arena with movable blocks, ramps and ladders, a raised
loft, partial observability and a range-limited radio channel. The project provides:

- a real Webots world, a supervisor game server and stock `Pedestrian` PROTO agents,
- a shared deterministic 2D rule/sensing core used identically by the fast vectorized training env
  and by the Webots supervisor (physics-lite: Webots is the visual / dataset front-end),
- scripted and random baselines plus behaviour-cloning (BC) warm-started actors,
- separate **hider** and **seeker** PPO/MAPPO training streams (own shared GRU actor, own
  centralized critic, own rollout buffer, checkpoints and `.npz` exports),
- fast-env cross-play evaluation matrices (radio on / off), round-robin ELO tournaments,
- separate per-team datasets from both Webots runs and the fast environment,
- post-hoc role analysis and a behavioural build/tool-use ("creativity") audit,
- a Colab CPU notebook + bundle for training on Colab and bringing the final actors back.

Start with the [report](report/REPORT.md) for results and limitations, and
[`configs/experiments.md`](configs/experiments.md) for the exact commands that produced them.

## Status at a glance (2026-12-30)

**Objective update:** the rules now use seeker visibility as the primary seek-phase reward and
require visibility for capture. All training, evaluation and Webots results below were produced
before this change and are historical; retrain and rerun them before treating them as results for
the current objective.

Completed and verified on the local machine: shared core + tests, BC warm start, stage-1 PPO runs
(`c1_hider`, `c1_seeker`), 20-iteration self-play (`sp_comm`), radio on/off 5×5 evaluation
matrices, the 6×6 ELO tournament, Webots smoke / showcase / self-play / scripted runs with
per-team datasets, fast-env datasets, post-hoc role clustering and the Colab kit (built, validated
locally, **not run on Colab**). Key findings (details and caveats in the report):

- **Hiders dominate as trained.** In the deterministic 5v5 matrix the learned hiders (`bc`,
  `ppo_stage1`, `ppo_sp`) win 16/16 against every seeker and allow 0.00 captures against
  `bc`, `ppo_stage1` and `ppo_sp` seekers; only `ppo_sp` vs `ppo_sp` gives the seeker any captures
  (0.44 per episode) while the hider still wins 16/16.
- **The learned seeker did not beat the scripted seeker.** Stage-1 seeker (`c1_seeker`, PPO vs
  scripted hider) wins 0/4 eval episodes against the scripted hider at both eval points (return
  −1.02 → −1.04); in the final 16-episode matrix every learned seeker still loses 16/16 to the
  scripted hider and each learned seeker wins 0/48 tournament games. Behaviour cloning alone
  (`bc` seeker) is the best learned seeker (0.31–1.00 captures vs learned hiders; 2.00 vs random
  hider).
- **Stochastic vs deterministic gap.** In 32 stochastic self-play episodes the PPO seekers win
  23/32 with 3.75 captures/episode and hiders average 5.16 mortify casts, 8.72 stacks and 88.16
  jumps; deterministic argmax playback of the same actors gives hiders 8/8 wins and 0.62
  captures/episode with zero mortify/stack/jump events. Policy entropy stayed high (hider 4.39,
  seeker 3.89 nats over the four heads at the last iteration).
- **Learned play is narrow.** Across the deterministic matrix and Webots self-play runs the learned
  actors push and mortify but never deploy a ramp or ladder or climb (scripted play does all of
  these: 0.88 deployments, 1.75 ladder climbs and 3.06 mortify casts per episode in the fast env;
  15 mortify, 19 stacks, 5 deployments and 4 ladder climbs in a 5-episode Webots run).
- **Roles are post-hoc descriptions only.** KMeans on observed behaviour separates mostly active
  vs idle agents (self-play Webots hiders: 25 corner campers, 5 runners, 3 wanderers; seekers: 18
  loiterers, 11 sweepers, 4 breachers); no specialised blocker/scout/chaser division of labour is
  demonstrated.
- **Not run:** a training-time `--no-comm` self-play stream (only the evaluation ablation exists),
  `pool` league training, extra seeds, any rendered Webots recording, or anything on Colab.

## Layout

```
controllers/arena_supervisor/arena_supervisor.py   Webots supervisor: ArenaCore rules + NumPy actors + datasets
lib/arena_common/spec.py                           constants, obs/GS layouts, arena/prop definitions
lib/arena_common/core.py                           ArenaCore rules, obs, sensing, radio, rewards
lib/arena_common/navigation.py                     grid path planning for scripted baselines
lib/arena_common/scripted.py                       scripted and random baselines
lib/arena_common/policy_runtime.py                 pure-numpy .npz GRU actor runtime + policy factory
training/fast_env.py                               vectorized env (same ArenaCore rules)
training/models.py                                 torch actor/critic, export/import, numpy parity
training/bc_warmstart.py                           behaviour cloning from scripted demos (per team)
training/train_mappo.py                            separate-stream MAPPO / PPO trainer
training/evaluate.py                               pair evaluation CLI and reusable runner
training/eval_matrix.py                            configured policy matrix evaluation
training/tournament.py                             round-robin ELO tournament
training/collect_dataset.py                        fast-env per-team dataset collector
training/roles.py                                  post-hoc role clustering from Webots datasets
training/analyze_creativity.py                     build/tool-use repertoire counts from events
training/make_report.py                            report figures + report/metrics_summary.json
training/make_colab_notebook.py / make_colab_bundle.py   Colab kit builders (tools/)
tools/generate_arena_world.py                      generates world + layout JSON
tools/run_webots_episodes.ps1                      headless Webots run wrapper
worlds/hide_and_seek_arena.wbt, arena_layout.json  generated world and layout (see worlds/README.md)
configs/eval_matrix.json, experiments.md           evaluation config and reproducibility record
colab/hide_seek_colab.ipynb, hide_seek_colab_bundle.zip   Colab CPU training kit
tests/test_core.py, tests/test_models.py           32 unit tests
data/  report/                                    generated outputs and report (see data paths in the report)
```

The unrelated sibling project `../epuck-hide-and-seek` is untouched. This project is not a git
repository; nothing was committed or pushed.

## Game definition (`lib/arena_common/spec.py`)

- **Arena**: 9 m × 9 m playable floor (`HALF = 4.5`), 1.8 m walls, 8 fixed obstacles (7 blocks plus
  the 1.2 m high loft terrace on the north side, `x ∈ [−2, 2], y ∈ [3.0, 4.25]`), 5 hiding zones
  (4 ground corners at ±3.6 m, radius 0.8 m, and the loft zone), 16 movable props of 6 types:
  3 heavy crates, 4 light crates, 2 ramps, 2 ladders, 2 barrels, 3 cones (`N_PROP_TYPES = 6`).
- **Teams**: up to 5 hiders (slots 0–4, orange) and 5 seekers (slots 5–9, cyan); every episode
  uses 3, 4 or 5 per team (`TEAM_SIZES` pool `5,5;4,4;3,3` in training, 5v5 in matrix evals).
- **Timing**: 25 ms basic step; one RL control step = 10 basic steps = 0.25 s; prep phase
  `PREP_STEPS = 48` (12 s, seekers frozen, hiders move and build), seek phase `SEEK_STEPS = 272`
  (68 s); total 320 steps = 80 s.
- **Actions** (4 discrete heads per agent): `move` 9 (stop + 8 compass directions), `interact` 7
  (`none, grab, drop_deploy, push, jump, climb, mortify`), `target` 7 (6 nearest props / none,
  masked), `msg` 6 (`silent, spotted, need_help, building, mortified, breaching`).
- **Rules**: a hider is hidden when no living seeker can currently see it under the same range, FOV
  and line-of-sight predicate used by capture. Each seek step, seekers receive +1 if any living
  hider is visible and −1 otherwise; hiders receive the opposite. Captures require that same
  visibility plus distance ≤ 0.50 m on the same layer. Seekers win when all hiders are captured;
  hiders win at timeout if at least one survives. Marked hiding zones are landmarks and telemetry,
  not automatic invisibility. Mortify is a 40-step lock; it does not change collision height or LOS.
- **Sensors and observations**: per agent `OBS_DIM = 244`; self state includes arena-local position,
  heading and layer (the 5×5 occupancy grid is world-aligned). Visible agents and props use one
  visual model: same layer, unobstructed LOS, a 150° forward field with an omnidirectional 1.2 m
  near field, and 5.5 m hider / 6.0 m seeker range. Teammate slots contain data only while visible.
  Opponent slots contain current visible state or a last-seen snapshot aged for at most 10 steps;
  unseen movement, capture, layer, carry and zone changes are not revealed. The six prop slots and
  dynamic-prop occupancy marks include only currently visible props. The local grid also exposes
  the arena's fixed geometry as a known map. Radio inbox `INBOX_SLOTS = 4` exposes token and
  validity only, with reserved sender-offset fields always zero; delivery requires an alive
  same-layer teammate within 5.0 m. The 16 zone descriptors and global state are public map/task
  context; the centralized `GS_DIM = 284` state is for the critic and analysis, not actor input.
  Observation dimensions remain unchanged.
  global state `GS_DIM = 284` = 10 agents × 12 (`x/HALF, y/HALF, sin, cos, alive, layer,
  carry_type, charges, cooldown, jump, climb, in_zone`) + 16 props × 10 (offset 120) + globals
  (offset 280). Radio messages travel only within range 5.0 m.
- **Rewards**: zero-sum team reward: ±1.0 visibility reward on each seek step, ±0.30 per capture,
  ±1.0 terminal win reward, plus up to ±0.015 of seeker visible-target progress shaping. Preparation
  steps have no visibility reward. Episode returns are not clipped.
- **Policies**: scripted hiders build cover / mortify / hide in zones and on the loft; scripted
  seekers path to hiders, push obstacles, jump and climb; random and mixed-random baselines are
  also provided.

## Running in Webots

The world (`worlds/hide_and_seek_arena.wbt`, sha256 `454ddd6d5cef…`) is generated by
`python tools\generate_arena_world.py` and uses stock `Pedestrian` PROTO instances (5 hiders,
5 seekers; 13 joint fields each) plus 16 prop nodes `DEF P00..P15`. The single controller
`arena_supervisor` runs `ArenaCore`, asks the two configured team policies for NumPy actions and
teleports the pedestrian roots/joints and prop nodes every control step (10 basic steps per
control step, smoothly interpolated). It writes `summary.json`, `run_config.json`, `episodes.csv`
and per-team datasets `datasets/hider/ep_XXX.npz`, `datasets/seeker/ep_XXX.npz` plus
`steps.jsonl` (actions, rewards, events).

```powershell
# headless (batch / fast / no-rendering / minimized), 3 episodes with the final self-play actors
powershell -ExecutionPolicy Bypass -File tools\run_webots_episodes.ps1 `
    -RunDir data/webots_runs/final_showcase -Episodes 3 -Seed 0 `
    -HiderPolicy data/train/sp_comm/exports/final_hider.npz `
    -SeekerPolicy data/train/sp_comm/exports/final_seeker.npz -TeamSizes "5,5;4,4;5,5"
```

Policies may be `scripted`, `random`, `passive` or a path to an exported `.npz` actor. Available
runs in `data/webots_runs/`:

| Run | Policies | Episodes | Hider wins | Mean captures | Wall / sim | Notes |
|-----|----------|----------|-----------|---------------|------------|-------|
| `smoke_report.json` | scripted | 4 s smoke | – | – | 2.1 s / 4.0 s | 16 control steps, 161 basic steps, 0 warnings |
| `final_showcase` | `ppo_sp` vs `ppo_sp` | 3 (5v5, 4v4, 5v5) | 3 | 0.33 | 80.3 s / 240.0 s | 0 missing actions, 0 warnings, 0.335 wall/sim-s |
| `roles_sp` | `ppo_sp` vs `ppo_sp` | 8 (5v5, 4v4, 3v3 ×2 + 5v5, 4v4) | 8 | 0.00 | 676.2 s / 640.0 s | contended CPU, 0.75–1.06 wall/sim-s |
| `roles_scripted` | `scripted` vs `scripted` | 5 (5v5, 4v4, 3v3, 5v5, 4v4) | 3 | 3.60 | 139.9 s / 290.5 s | 15 mortify, 19 stacks, 5 deployments, 4 climbs |

Webots is used as a visual/dataset front-end: the supervisor drives kinematic pedestrian poses
from the 2D rules engine, so contact physics, falls and cloth are not simulated. `worlds/README.md`
has the world details.

## Fast environment and tests

`training/fast_env.py` (`VecEnv`) runs batches of `ArenaCore` instances in lock-step: reset with
random team sizes and prop jitter, step all agents, auto-reset finished episodes. It is the
training and evaluation environment; the Webots supervisor uses the same `ArenaCore` and the same
`.npz` actor runtime.

```powershell
python -m compileall -q lib training controllers tools
python -m unittest tests.test_core tests.test_models
```

Current result: 29 core tests + 3 model/export-parity tests pass. The NumPy `.npz` actor matches
the Torch checkpoint on random observations.

## Learning pipeline

- **Networks**: per team, one shared GRU actor (`obs 244 → 192 tanh → GRU 128 → 4 linear heads`
  for move / interact / target / msg, masked logits) and a centralized team critic on
  `[global state, mean own obs, mean opponent obs]` (256 hidden). Exported to a pure-NumPy
  `gru_v1` `.npz` runnable without torch (`policy_runtime.NumpyPolicy`).
- **BC warm start**: `training/bc_warmstart.py --team {hider,seeker}` collects 64 scripted demos
  and trains only that team's actor; exports `data/policies/bc_{hider,seeker}.npz`.
- **MAPPO**: `training/train_mappo.py` with team modes `learn / scripted / frozen / pool`. Each
  team has its own actor, critic, rollout slice, optimizers, `log_{hider,seeker}.csv`,
  checkpoints and exports. Rollouts are full 320-step episodes in 16 parallel envs; PPO with
  team-level GAE (γ 0.99, λ 0.95, clip 0.2, 4 epochs, minibatch 8 envs, lr actor 3e-4, critic
  1e-3, entropy 0.01, target KL 0.03, grad clip 0.5).
- **Curriculum actually run**:
  1. `c1_hider` (10 iters, 51,200 env steps, 422.9 s): hider learns from `bc_hider` vs scripted
     seeker. Rollout hider wins 1/27 → 5/27, captures 4.0 → 3.89, eval vs scripted ret 0.73 →
     0.50.
  2. `c1_seeker` (10 iters, 51,200 env steps, 351.5 s): seeker learns from `bc_seeker` vs scripted
     hider. Rollout captures 1.38 → 0.75, eval seeker win 0.0 in both evals, ret −1.02 → −1.04.
  3. `sp_comm` (20 iters, 102,400 env steps, 1,266.8 s log wall): both learn from the stage-1
     finals. Rollout hider win 16/16 (captures 0.62) at iter 1 → 5/21 (captures 3.71) at iter 20;
     eval `hider_vs_scripted` win 1.0 throughout, `seeker_vs_scripted` win 0.0 throughout (ret
     −1.03 → −0.73), `selfplay_hider_win` 1.0 with captures 0.0 → 0.17.
- **Evaluation** (`training/eval_matrix.py`): deterministic argmax, 5v5, 16 episodes per cell,
  seeds `seed + 1000 × cell_index`, nested hider × seeker loop so radio-on and radio-off runs use
  identical pairings and seeds.
- **Tournament** (`training/tournament.py`): 6 hider × 6 seeker entrants (bc, ppo_stage1, ppo_sp,
  scripted, random, mixed_random), 8 episodes per pairing, ELO K = 24 with 0.9 decay over 40
  sweeps, separate rating pools per role (`data/tournaments/main/`).

Full per-iteration numbers, the matrices and tournament tables are in the [report](report/REPORT.md)
and `report/metrics_summary.json`.

## Teams, datasets and analysis

- **Fast-env datasets** (`data/datasets/fastenv_*`, `training/collect_dataset.py`): per-team
  `ep_XXX.npz` with `obs (T,5,244)`, `move (T,5,9)`, `interact (T,5,7)`, `target (T,5,7)`,
  `msg (T,5,6)`, `can_act (T,5)`, `actions (T,5,4) i16`, `reward (T,)`, `gs (T,284)` and the team
  reward; `episodes.csv` and `meta.json` hold counters and config. Three sets: scripted (16 eps),
  `ppo_sp` stochastic (32 eps) and `ppo_sp` deterministic (8 eps).
- **Webots datasets**: written by the supervisor into each run directory, same tensor schema,
  plus `steps.jsonl` rows (`ep, seed, step, phase, team, actions, reward, events`). Hider and
  seeker streams are separate files in both fast-env and Webots collectors.
- **Post-hoc roles** (`training/roles.py`): KMeans (k = 3) on standardized per-(episode, agent)
  features (path length, speed, still fraction, zone/loft occupancy, carry fraction, prop ops,
  mortify, jumps, climbs, message rate, close fraction; seekers add blocked attempts, ramp jumps,
  captures) computed from the `gs` tensor and `steps.jsonl`; labels are heuristic descriptions of
  cluster centroids assigned after clustering. Never used during play. Outputs:
  `data/analysis/roles/roles_{scripted,ppo_sp,showcase}.json`, `agent_metrics_*.csv` and
  `report/figures/roles_<tag>_{hider,seeker}.png`.
- **Creativity / build repertoire** (`training/analyze_creativity.py`): counts mortify, grab/drop,
  deploy, stack, push, ramp jumps, ladder climbs, blocked attempts, captures, message sends and
  deliveries from Webots events, fast-env counters and matrix summaries →
  `data/analysis/creativity.json`. It measures tool use, not a creativity score.

## Colab CPU kit

`colab/hide_seek_colab.ipynb` (built by `tools/make_colab_notebook.py`) walks through install of
CPU torch, the shared library, BC warm start, stage-1 PPO for each team, self-play, evaluation and
download of the final `.npz` actors. `colab/hide_seek_colab_bundle.zip` (built by
`tools/make_colab_bundle.py`, manifest in `colab/bundle_manifest.json`) bundles `lib/`,
selected `training/` scripts, tests, the eval config, the two BC actors and the notebook so the
notebook can run from an empty Colab VM without the Webots assets. The notebook compiles and the
bundle was validated locally, but **no cell was executed on Colab**; bring the resulting
`final_hider.npz` / `final_seeker.npz` back into `data/policies/` and pass them to
`run_webots_episodes.ps1`.

## Report and reproducibility

- [`report/REPORT.md`](report/REPORT.md): results, figures, datasets, role analysis, limitations.
- `report/metrics_summary.json`: every number quoted in the report, regenerated from artifacts by
  `python training\make_report.py`.
- [`configs/experiments.md`](configs/experiments.md): exact commands for every run in order.
- `data/train/*/console.log`, `log*.csv`, `eval.csv`, `data/eval/*.log`,
  `data/webots_runs/*.log`: raw logs and timings.

## Requirements

- Python 3.13 with `numpy`, `torch` (CPU, `2.16.0+cpu` used here), `scikit-learn`, `matplotlib`,
  `pandas`.
- Webots R2027a (`C:\Program Files\Webots\msys64\ucrt64\bin\webots.exe`) for the world and the
  Webots dataset runs; Webots is **not** required for training or fast-env evaluation.
- No extra packages were installed and no global configuration was changed.
