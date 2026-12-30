"""Generate colab/hide_seek_colab.ipynb (nbformat 4.5) for CPU training on Colab.

The notebook is the Colab companion of the local trainer: it unpacks
``hide_seek_colab_bundle.zip`` (built by ``tools/make_colab_bundle.py``), runs
the unit tests, warms up behaviour cloning, trains the hider and seeker
streams separately (stage 1), then runs PPO self-play (stage 2, optionally
``--no-comm``), backs runs up to Google Drive, supports ``--resume`` and
finally zips the exported ``gru_v1`` actor ``.npz`` files plus logs for
download back into ``data/train/<run>/`` on the local project.

Usage:  python tools/make_colab_notebook.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "colab" / "hide_seek_colab.ipynb"

CELLS: list[tuple[str, str]] = []


def md(src: str) -> None:
    CELLS.append(("markdown", src.strip("\n")))


def code(src: str) -> None:
    CELLS.append(("code", src.strip("\n")))


md(r"""
# Pedestrian Hide-Seek-Build-Breach — Colab CPU training kit

Train the two neural teams (orange **hiders**, cyan **seekers**) with PPO / MAPPO on a **CPU** Colab runtime — no GPU, no pip installs.
Everything runs on the same deterministic 2D rules engine (`lib/arena_common/core.py`) that the Webots front-end uses.

**What happens here**
1. Unpack `hide_seek_colab_bundle.zip` (uploaded to `/content`) → `/content/pedestrian-hide-and-seek`.
2. Run the unit tests (`tests.test_core`, `tests.test_models`).
3. Behaviour-cloning warm start (`bc_hider.npz`, `bc_seeker.npz`) if not in the bundle.
4. **Stage 1 — separate streams**: hiders learn against scripted seekers, seekers learn against scripted hiders. Each team has its own actor, critic, rollout slice, logs, checkpoints and `.npz` exports.
5. **Stage 2 — self-play**: both teams learn together from the stage-1 exports (optionally with radio disabled, `--no-comm`, for the ablation).
6. Resume from the latest checkpoint (`--resume`), back runs up to Google Drive, and download the final `.npz` actors + logs.

**Runtime choice:** *Runtime → Change runtime type → CPU* (2 vCPU is enough; `envs 16` uses ~1–1.5 cores).
The local reference timings on a 4-core laptop CPU were ≈ 50–65 s per iteration at 16 envs (rollout 5 120 steps + 4 PPO epochs + 3 small eval jobs every `eval_every` iterations).
""")

code(r"""
# 1) Kernel / library check
import os, sys, shutil, subprocess, textwrap, zipfile, json
from pathlib import Path
try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except Exception:
    IN_COLAB = False
print("in_colab =", IN_COLAB, "| python", sys.version.split()[0])
import numpy as np, torch
print("numpy", np.__version__, "| torch", torch.__version__, "| cuda", torch.cuda.is_available())
print("cpu threads", torch.get_num_threads(), "| cpus", os.cpu_count())
""")

code(r"""
# 2) Locate / unpack the project (upload hide_seek_colab_bundle.zip to /content first)
BUNDLE = Path("/content/hide_seek_colab_bundle.zip")
REPO_URL = ""   # optional: if the project is in git, set e.g. "https://github.com/<you>/pedestrian-hide-and-seek.git"
PROJECT = Path("/content/pedestrian-hide-and-seek")
if not (PROJECT / "training" / "train_mappo.py").exists():
    if BUNDLE.exists():
        shutil.unpack_archive(str(BUNDLE), "/content")
        print("unpacked", BUNDLE, "->", "/content")
    elif REPO_URL:
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(PROJECT)], check=True)
    else:
        raise SystemExit("Upload hide_seek_colab_bundle.zip to /content (or set REPO_URL), then re-run this cell.")
os.chdir(PROJECT)
for d in ("data/policies", "data/train", "data/eval", "report/figures"):
    Path(d).mkdir(parents=True, exist_ok=True)
print("cwd:", os.getcwd())
print(sorted(p.name for p in PROJECT.iterdir()))
""")

code(r"""
# 3) Sanity checks: byte-compile + unit + parity tests (≈10-20 s on CPU)
!python -m compileall -q lib training && echo "compile ok"
!python -m unittest tests.test_core tests.test_models 2>&1 | tail -n 5
""")

code(r"""
# 4) Training preset + helpers
PRESET = "standard"   # "smoke" | "standard" | "long"
PRESETS = {
    # envs, stage-1 iters, self-play iters, eval/save cadence, eval episodes
    "smoke":    dict(envs=8,  iters_stage1=2,  iters_sp=2,  eval_every=1, save_every=1, eval_episodes=2),
    "standard": dict(envs=16, iters_stage1=10, iters_sp=20, eval_every=5, save_every=5, eval_episodes=4),
    "long":     dict(envs=16, iters_stage1=20, iters_sp=60, eval_every=10, save_every=10, eval_episodes=4),
}
C = PRESETS[PRESET]
USE_DRIVE = True       # back runs up to /content/drive/MyDrive/pedestrian_hide_seek (survives runtime recycling)
RUN_TAG = ""           # optional suffix for run names, e.g. "_try2"
COMM = True            # False = train/evaluate with radio disabled (--no-comm ablation)
DRIVE_DIR = Path("/content/drive/MyDrive/pedestrian_hide_seek")
if USE_DRIVE and IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    DRIVE_DIR.mkdir(parents=True, exist_ok=True)
print("preset", PRESET, C, "| comm", COMM, "| tag", repr(RUN_TAG))

def run(cmd, log_path=None):
    "Run a command, stream output to the notebook, optionally tee to a log file."
    cmd = [str(c) for c in cmd]
    print("$", " ".join(cmd), flush=True)
    if log_path:
        logf = open(log_path, "w", encoding="utf-8")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            print(line, end="")
            logf.write(line)
        logf.close()
        code_ = proc.wait()
    else:
        code_ = subprocess.call(cmd)
    if code_ != 0:
        raise RuntimeError(f"command failed ({code_}): {' '.join(cmd)}")
    return code_

def backup(run_name):
    if USE_DRIVE and IN_COLAB:
        src = Path("data/train") / run_name
        dst = DRIVE_DIR / run_name
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        print("backed up", src, "->", dst)

def restore(run_name):
    "Bring a previously backed-up run back after a runtime restart."
    src = DRIVE_DIR / run_name
    dst = Path("data/train") / run_name
    if src.exists() and not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst)
        print("restored", src, "->", dst)
""")

code(r"""
# 5) Behaviour-cloning warm start (skipped when the bundle already ships the .npz files)
for team in ("hider", "seeker"):
    if not Path(f"data/policies/bc_{team}.npz").exists():
        run([sys.executable, "training/bc_warmstart.py", "--team", team, "--episodes", "64", "--epochs", "12"],
            f"data/train/bc_{team}.log")
    else:
        print("bc warm start present:", f"data/policies/bc_{team}.npz")
""")

code(r"""
# 6) STAGE 1 — two separate training streams (own actor, critic, buffers, logs, checkpoints, exports)
TAG = RUN_TAG
COMMON1 = ["--envs", C["envs"], "--iters", C["iters_stage1"], "--seed", "0",
           "--eval-every", C["eval_every"], "--eval-episodes", C["eval_episodes"], "--save-every", C["save_every"]]
if not COMM:
    COMMON1.append("--no-comm")

# 6a) Hiders learn against the scripted seekers
restore(f"c1_hider{TAG}")
run([sys.executable, "training/train_mappo.py", "--run-name", f"c1_hider{TAG}", *COMMON1,
     "--hider-mode", "learn", "--seeker-mode", "scripted", "--init-hider", "data/policies/bc_hider.npz"],
    f"data/train/c1_hider{TAG}_colab.log")
backup(f"c1_hider{TAG}")

# 6b) Seekers learn against the scripted hiders
restore(f"c1_seeker{TAG}")
run([sys.executable, "training/train_mappo.py", "--run-name", f"c1_seeker{TAG}", *COMMON1,
     "--hider-mode", "scripted", "--seeker-mode", "learn", "--init-seeker", "data/policies/bc_seeker.npz"],
    f"data/train/c1_seeker{TAG}_colab.log")
backup(f"c1_seeker{TAG}")
""")

code(r"""
# 7) STAGE 2 — PPO self-play from the stage-1 exports (both teams learn together)
SP_NAME = f"sp_comm{TAG}" if COMM else f"sp_nocomm{TAG}"
COMMON2 = ["--envs", C["envs"], "--iters", C["iters_sp"], "--seed", "1",
           "--hider-mode", "learn", "--seeker-mode", "learn",
           "--init-hider", f"data/train/c1_hider{TAG}/exports/final_hider.npz",
           "--init-seeker", f"data/train/c1_seeker{TAG}/exports/final_seeker.npz",
           "--eval-every", C["eval_every"], "--eval-episodes", C["eval_episodes"], "--save-every", C["save_every"]]
if not COMM:
    COMMON2.append("--no-comm")
restore(SP_NAME)
run([sys.executable, "training/train_mappo.py", "--run-name", SP_NAME, *COMMON2],
    f"data/train/{SP_NAME}_colab.log")
backup(SP_NAME)
""")

code(r"""
# 8) RESUME an interrupted run (run after a runtime restart; restores from Drive if needed)
RESUME_RUN = SP_NAME          # e.g. "sp_comm" or "c1_hider"
restore(RESUME_RUN)
resume_args = ["--run-name", RESUME_RUN, "--resume", f"data/train/{RESUME_RUN}",
               "--envs", C["envs"], "--iters", C["iters_sp"], "--seed", "1",
               "--hider-mode", "learn", "--seeker-mode", "learn",
               "--init-hider", f"data/train/c1_hider{TAG}/exports/final_hider.npz",
               "--init-seeker", f"data/train/c1_seeker{TAG}/exports/final_seeker.npz",
               "--eval-every", C["eval_every"], "--eval-episodes", C["eval_episodes"], "--save-every", C["save_every"]]
if not COMM:
    resume_args.append("--no-comm")
run([sys.executable, "training/train_mappo.py", *resume_args], f"data/train/{RESUME_RUN}_resume.log")
backup(RESUME_RUN)
""")

code(r"""
# 9) Evaluation: single pairings + optional matrix on the learned exports (NumPy runtime, no torch needed)
H = f"data/train/{SP_NAME}/exports/final_hider.npz"
S = f"data/train/{SP_NAME}/exports/final_seeker.npz"
run([sys.executable, "training/evaluate.py", "--hider", H, "--seeker", "scripted", "--episodes", "16", "--out", "data/eval/colab_sp_vs_scripted.json"])
run([sys.executable, "training/evaluate.py", "--hider", "scripted", "--seeker", S, "--episodes", "16", "--out", "data/eval/colab_scripted_vs_sp.json"])
run([sys.executable, "training/evaluate.py", "--hider", H, "--seeker", S, "--episodes", "16", "--out", "data/eval/colab_sp_selfplay.json"])
""")

code(r"""
# 10) Package results for download (exports + logs + configs); on Drive they are already backed up
export_name = f"colab_exports_{SP_NAME}"
tmp = Path("/content") / export_name
if tmp.exists():
    shutil.rmtree(tmp)
for run_name in (f"c1_hider{TAG}", f"c1_seeker{TAG}", SP_NAME):
    rd = Path("data/train") / run_name
    if not rd.exists():
        continue
    dst = tmp / run_name
    (dst / "exports").mkdir(parents=True, exist_ok=True)
    for f in (rd / "exports").glob("final_*.npz"):
        shutil.copy2(f, dst / "exports" / f.name)
    for f in list(rd.glob("*.csv")) + [rd / "run_config.json"]:
        if f.exists():
            shutil.copy2(f, dst / f.name)
if tmp.exists():
    for extra in Path("data/eval").glob("colab_*.json"):
        shutil.copy2(extra, tmp / extra.name)
zip_path = shutil.make_archive(f"/content/{export_name}", "zip", root_dir=tmp.parent, base_dir=tmp.name)
print("wrote", zip_path, round(Path(zip_path).stat().st_size / 1e6, 2), "MB")
print("On the local machine: unzip into the project root so data/train/<run>/exports/final_*.npz exists again,")
print("then run:  python training/eval_matrix.py --config configs/eval_matrix.json --workers 3")
if IN_COLAB:
    from google.colab import files
    files.download(zip_path)
""")

md(r"""
### Bringing the results back to the local project

Copy from the downloaded zip (or from `MyDrive/pedestrian_hide_seek/`) into the project:

| Colab path | Local path |
|---|---|
| `c1_hider/exports/final_hider.npz` | `data/train/c1_hider/exports/final_hider.npz` |
| `c1_seeker/exports/final_seeker.npz` | `data/train/c1_seeker/exports/final_seeker.npz` |
| `sp_comm/exports/final_{hider,seeker}.npz` | `data/train/sp_comm/exports/final_{hider,seeker}.npz` |
| `sp_comm/{log.csv,log_hider.csv,log_seeker.csv,eval.csv,run_config.json}` | `data/train/sp_comm/` |

Then locally:
1. `python training/eval_matrix.py --config configs/eval_matrix.json --workers 3` (cross-play matrix, deterministic, CPU).
2. `python training/tournament.py --out data/tournaments/main --hider-npz ppo_sp=data/train/sp_comm/exports/final_hider.npz --seeker-npz ppo_sp=data/train/sp_comm/exports/final_seeker.npz --episodes 8 --workers 3` (ELO table).
3. `powershell -ExecutionPolicy Bypass -File tools\run_webots_episodes.ps1 -RunDir data/webots_runs/final_showcase -Episodes 8 -HiderPolicy data/train/sp_comm/exports/final_hider.npz -SeekerPolicy data/train/sp_comm/exports/final_seeker.npz -Smooth 0` (Webots demo + per-team datasets) then `python training/roles.py --run-dir data/webots_runs/final_showcase`.

**Notes**
- `final_*.npz` are plain `gru_v1` NumPy actors: they need only `numpy` (no torch) to run in evaluation, tournaments and the Webots supervisor.
- Stage 1 checks: hider run `eval.csv → hider_vs_scripted_win`; seeker run `eval.csv → seeker_vs_scripted_win` / `seeker_vs_scripted_ret` (less negative is better; the heuristic hider is strong, so look at captures and return rather than only win rate).
- Stage 2 self-play can look non-monotonic across iterations (seeker learns to beat the learned hider while hiders keep beating the scripted seeker); evaluate the exported actors with `eval_matrix.py` rather than judging by the training curve alone.
""")


def build() -> dict:
    cells = []
    for i, (kind, src) in enumerate(CELLS):
        lines = src.split("\n")
        source = [ln + "\n" for ln in lines[:-1]] + [lines[-1]]
        if kind == "markdown":
            cells.append({"cell_type": "markdown", "id": f"cell-{i:02d}", "metadata": {}, "source": source})
        else:
            cells.append({"cell_type": "code", "id": f"cell-{i:02d}", "execution_count": None,
                          "metadata": {}, "outputs": [], "source": source})
    return {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "colab": {"provenance": [], "name": "hide_seek_colab.ipynb"},
        },
        "cells": cells,
    }


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nb = build()
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    n_code = sum(1 for c in nb["cells"] if c["cell_type"] == "code")
    print(f"wrote {OUT} ({n_code} code cells, {len(nb['cells']) - n_code} markdown cells)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
