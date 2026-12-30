# Experiment commands (reproducibility record)

All commands are run from the project root `C:\Users\HP\Documents\Webots\pedestrian-hide-and-seek`
with the system Python 3.13 (numpy, torch 2.16.0+cpu, scikit-learn, matplotlib; CPU only, no new
installs).  `webots.exe` is used only for the visual/dataset front-end steps.  Everything was run
locally; the Colab kit (`colab/hide_seek_colab.ipynb`) was **not** executed on Colab.

## Objective change and artifact status

The current rules use visibility as the seek-phase team objective and require seeker visibility
for capture. Actor observations now expose only sensed agents/props, stale opponent snapshots,
and token-only radio. Existing checkpoints and result files listed below predate these objective
and sensor changes; they are not valid evaluations of the current rules or observation contract.
Retrain and rerun the experiments before comparing current-policy performance.

## 1. Checks and world generation

```powershell
python -m compileall -q lib training controllers tools
python -m unittest tests.test_core tests.test_models      # 29 core tests + 3 model/export-parity tests
python tools\generate_arena_world.py                      # worlds\hide_and_seek_arena.wbt + worlds\arena_layout.json
```

## 2. Behaviour-cloning warm start (one stream per team)

```powershell
python training\bc_warmstart.py --team hider  --episodes 64 --epochs 12 --seed 0
python training\bc_warmstart.py --team seeker --episodes 64 --epochs 12 --seed 0
```

Outputs: `data/policies/bc_hider.npz`, `data/policies/bc_seeker.npz`,
`data/train/bc_{hider,seeker}/{bc_actor.pt,bc_log.csv,bc_meta.json}`.
Demos are 64 scripted-vs-scripted episodes with random 3..5 team sizes on each side (34 hider wins,
30 seeker wins); each stream only learns its own team's actions (15,363 control steps; 46,258
active hider samples, 48,919 active seeker samples).

## 3. Stage 1 - separate PPO streams against scripted opponents

```powershell
python training\train_mappo.py --run-name c1_hider  --iters 10 --seed 0 `
    --hider-mode learn --seeker-mode scripted --init-hider data/policies/bc_hider.npz
python training\train_mappo.py --run-name c1_seeker --iters 10 --seed 0 `
    --hider-mode scripted --seeker-mode learn --init-seeker data/policies/bc_seeker.npz
```

Defaults used: 16 envs, team-size pool `5,5;4,4;3,3`, 320-step episodes, 4 PPO epochs, eval every 5
iters x 4 episodes, save every 5 iters.  Each run owns its actor, critic, rollout slice, optimizers,
`log_{hider,seeker}.csv`, checkpoints and `exports/{iter_XXX,final}_{hider,seeker}.npz`.
Artifacts: `data/train/c1_hider/`, `data/train/c1_seeker/`.

## 4. Stage 2 - PPO self-play (radio on)

```powershell
python training\train_mappo.py --run-name sp_comm --iters 20 --seed 1 `
    --hider-mode learn --seeker-mode learn `
    --init-hider data/train/c1_hider/exports/final_hider.npz `
    --init-seeker data/train/c1_seeker/exports/final_seeker.npz `
    --eval-episodes 6
```

Artifacts: `data/train/sp_comm/` (20 iters x 16 envs = 102,400 env steps; checkpoints + exports at
iters 5/10/15/20 and final; `eval.csv`).  The first attempt was killed mid-iteration 3 with the
shell; the run was relaunched from scratch detached (`console.log` shows the completed run,
1,378.9 s wall).  No `--no-comm` self-play training run was performed (only the radio ablation at
evaluation time, step 6).

## 5. Fast-environment datasets (offline / analysis)

```powershell
python training\collect_dataset.py --hider scripted --seeker scripted --episodes 16 --seed 0 `
    --out data/datasets/fastenv_scripted
python training\collect_dataset.py `
    --hider data/train/sp_comm/exports/final_hider.npz `
    --seeker data/train/sp_comm/exports/final_seeker.npz `
    --episodes 32 --seed 1 --stochastic --out data/datasets/fastenv_ppo_sp
python training\collect_dataset.py `
    --hider data/train/sp_comm/exports/final_hider.npz `
    --seeker data/train/sp_comm/exports/final_seeker.npz `
    --episodes 8 --seed 1 --out data/datasets/fastenv_ppo_sp_det
```

Each dataset holds `hider/ep_XXX.npz` and `seeker/ep_XXX.npz` (separate per team), `episodes.csv`
and `meta.json`; `--stochastic` samples actions, without it actions are deterministic argmax.

## 6. Final cross-play matrix + radio ablation (deterministic argmax, 5v5, 16 eps/cell)

```powershell
python training\eval_matrix.py --config configs\eval_matrix.json --workers 3
python training\eval_matrix.py --config configs\eval_matrix.json --no-comm `
    --out data\eval\final_matrix_nocomm.json --workers 3
```

Outputs: `data/eval/final_matrix.json` (529.7 s wall), `data/eval/final_matrix_nocomm.json`
(1,022.0 s wall - run while Webots runs and dataset collection shared the CPU), logs
`data/eval/eval_matrix_{comm,nocomm}.log`.  Both runs used the same 5 hider entrants
(`scripted`, `random`, `bc`, `ppo_stage1`, `ppo_sp`) x 5 seeker entrants, the same seeds
(`seed + 1000 * cell_index`), so cells are paired.

## 7. ELO tournament

```powershell
python training\tournament.py --out data\tournaments\main `
    --hider-npz bc=data/policies/bc_hider.npz `
    --hider-npz ppo_stage1=data/train/c1_hider/exports/final_hider.npz `
    --hider-npz ppo_sp=data/train/sp_comm/exports/final_hider.npz `
    --seeker-npz bc=data/policies/bc_seeker.npz `
    --seeker-npz ppo_stage1=data/train/c1_seeker/exports/final_seeker.npz `
    --seeker-npz ppo_sp=data/train/sp_comm/exports/final_seeker.npz `
    --episodes 8 --workers 3
```

6 hider x 6 seeker entrants (the six named above plus the defaults `scripted`, `random`,
`mixed_random`), 8 episodes per pairing, ELO K=24 with 0.9 decay over 40 sweeps.  Outputs in
`data/tournaments/main/`: `tournament.json`, `matches.json`, `matches.csv`, `ratings.csv`,
`REPORT.md`.

## 8. Webots runs (headless batch / fast / no-rendering) and datasets

```powershell
# smoke (4 simulated seconds, no dataset)
powershell -ExecutionPolicy Bypass -File tools\run_webots_episodes.ps1 `
    -RunDir data/webots_runs/smoke -SmokeSeconds 4 -SmokeReport data/webots_runs/smoke_report.json

# final showcase: PPO self-play actors, 3 episodes 5v5 / 4v4 / 5v5 (seed 0)
powershell -ExecutionPolicy Bypass -File tools\run_webots_episodes.ps1 `
    -RunDir data/webots_runs/final_showcase -Episodes 3 -Seed 0 `
    -HiderPolicy data/train/sp_comm/exports/final_hider.npz `
    -SeekerPolicy data/train/sp_comm/exports/final_seeker.npz -TeamSizes "5,5;4,4;5,5"

# PPO self-play actors, 8 episodes 5,5 / 4,4 / 3,3 alternating (seed 0)
powershell -ExecutionPolicy Bypass -File tools\run_webots_episodes.ps1 `
    -RunDir data/webots_runs/roles_sp -Episodes 8 -Seed 0 `
    -HiderPolicy data/train/sp_comm/exports/final_hider.npz `
    -SeekerPolicy data/train/sp_comm/exports/final_seeker.npz -TeamSizes "5,5;4,4;3,3;5,5;4,4;3,3;5,5;4,4"

# scripted vs scripted, 5 episodes (seed 3)
powershell -ExecutionPolicy Bypass -File tools\run_webots_episodes.ps1 `
    -RunDir data/webots_runs/roles_scripted -Episodes 5 -Seed 3 `
    -HiderPolicy scripted -SeekerPolicy scripted -TeamSizes "5,5;4,4;3,3;5,5;4,4"
```

Each run directory holds `summary.json`, `run_config.json`, `episodes.csv`,
`datasets/hider/ep_XXX.npz`, `datasets/seeker/ep_XXX.npz`, `datasets/{hider,seeker}/steps.jsonl`.
The smoke run's report is `data/webots_runs/smoke_report.json`.

## 9. Role / build-repertoire analysis and figures

```powershell
python training\roles.py --run-dir data/webots_runs/roles_scripted --out data/analysis/roles --tag scripted
python training\roles.py --run-dir data/webots_runs/roles_sp       --out data/analysis/roles --tag ppo_sp
python training\roles.py --run-dir data/webots_runs/final_showcase --out data/analysis/roles --tag showcase
python training\analyze_creativity.py
python training\make_report.py
```

Outputs: `data/analysis/roles/roles_{scripted,ppo_sp,showcase}.json`,
`data/analysis/roles/agent_metrics_*.csv`, `report/figures/roles_*_{hider,seeker}.png`,
`data/analysis/creativity.json`, figures in `report/figures/` and
`report/metrics_summary.json`.

## 10. Colab CPU kit (built and validated locally, not run on Colab)

```powershell
python tools\make_colab_notebook.py     # colab/hide_seek_colab.ipynb
python tools\make_colab_bundle.py       # colab/hide_seek_colab_bundle.zip + colab/bundle_manifest.json
```

## Notes on runs that were replaced or not done

- `sp_comm` attempt 1: the first detached launch was killed when the session shell ended mid-iter 3;
  restarted from scratch (attempt 2 is the reported run). The `c1_hider`/`c1_seeker`/`sp_comm`
  log column `env_steps` is cumulative per run (final values 51,200 / 51,200 / 102,400).
- Temporary smoke-test run directories (`data/train/_smoke*`) used to check the pipeline were
  deleted; `data/train/bc_*` holds the 64-episode / 12-epoch runs.
- No self-play training with `--no-comm`, no `pool` league mode, no continuation training beyond
  10 + 10 + 20 iterations, no Colab execution, and no Webots GUI (rendered) recording.
