"""Cross-play evaluation matrix: every configured hider x seeker pairing.

Config (JSON)::

    {
      "episodes": 24, "seed": 0, "team_sizes": [5, 5], "comm": true, "batch": 8,
      "out": "data/eval/final_matrix.json",
      "hider":  {"scripted": "scripted", "random": "random", "ppo": "data/train/.../final_hider.npz"},
      "seeker": {"scripted": "scripted", "random": "random", "ppo": "data/train/.../final_seeker.npz"}
    }

Each cell is evaluated with the same episode seed block (``seed + 1000*cell``)
and deterministic (argmax) actions unless ``--stochastic``.  ``--no-comm``
ablates radio for both teams.  Cells can run in parallel worker processes
(NumPy runtime only).  Writes a JSON with per-cell aggregates, CIs and the
raw per-episode rows.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "lib", ROOT / "training", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from training.evaluate import _clean_runner_name, evaluate_chunked, summarize  # noqa: E402


def _cell_task(task: dict) -> dict:
    t0 = time.time()
    rows = evaluate_chunked(
        task["hider_policy"], task["seeker_policy"], n_episodes=task["episodes"], seed_base=task["seed"],
        team_sizes=tuple(task["team_sizes"]), comm=task["comm"], deterministic=task["deterministic"],
        batch=task["batch"], randomize=task.get("randomize", True),
    )
    summary = summarize(rows)
    return {
        "hider_name": task["hider_name"], "seeker_name": task["seeker_name"],
        "hider_policy": task["hider_policy"], "seeker_policy": task["seeker_policy"],
        "summary": summary, "rows": rows, "wall_seconds": round(time.time() - t0, 2),
        "config": {k: task[k] for k in ("episodes", "seed", "team_sizes", "comm", "deterministic", "batch")},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/eval_matrix.json")
    ap.add_argument("--out", default="", help="override output JSON path")
    ap.add_argument("--episodes", type=int, default=0, help="override episodes per cell")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--no-comm", dest="comm", action="store_false", default=None)
    ap.add_argument("--stochastic", action="store_true", help="sample actions instead of argmax")
    ap.add_argument("--tag", default="")
    args = ap.parse_args(argv)

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    episodes = int(args.episodes or cfg.get("episodes", 24))
    seed = int(cfg.get("seed", 0) if args.seed is None else args.seed)
    comm = bool(cfg.get("comm", True)) if args.comm is None else bool(args.comm)
    team_sizes = [int(v) for v in cfg.get("team_sizes", [5, 5])]
    batch = int(args.batch or cfg.get("batch", 8))
    randomize = bool(cfg.get("randomize", True))
    hiders: dict[str, str] = cfg["hider"]
    seekers: dict[str, str] = cfg["seeker"]

    tasks = []
    i = 0
    for h_name, h_pid in hiders.items():
        for s_name, s_pid in seekers.items():
            tasks.append({
                "hider_name": h_name, "seeker_name": s_name, "hider_policy": h_pid, "seeker_policy": s_pid,
                "episodes": episodes, "seed": seed + 1000 * i, "team_sizes": team_sizes, "comm": comm,
                "deterministic": not args.stochastic, "batch": min(batch, episodes), "randomize": randomize,
            })
            i += 1

    t0 = time.time()
    print(f"[matrix] {len(hiders)} hiders x {len(seekers)} seekers, {episodes} episodes/cell, "
          f"comm={comm}, stochastic={args.stochastic}, workers={args.workers}", flush=True)
    results: list[dict] = []
    if args.workers > 1 and len(tasks) > 1:
        with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for res in ex.map(_cell_task, tasks):
                results.append(res)
                s = res["summary"]
                print(f"[matrix] {res['hider_name']:>12} vs {res['seeker_name']:<12} "
                      f"hider_win={s['hider_win_rate']:.3f}+-{s['hider_win_ci95']:.3f} "
                      f"caps={s['mean_captures']:.2f} ({res['wall_seconds']}s)", flush=True)
    else:
        for task in tasks:
            res = _cell_task(task)
            results.append(res)
            s = res["summary"]
            print(f"[matrix] {res['hider_name']:>12} vs {res['seeker_name']:<12} "
                  f"hider_win={s['hider_win_rate']:.3f}+-{s['hider_win_ci95']:.3f} "
                  f"caps={s['mean_captures']:.2f} ({res['wall_seconds']}s)", flush=True)

    h_names = list(hiders.keys())
    s_names = list(seekers.keys())
    lookup = {(r["hider_name"], r["seeker_name"]): r for r in results}
    print("\nHider win rate (rows=hider, cols=seeker):", flush=True)
    print("            " + "".join(f"{s:>14}" for s in s_names), flush=True)
    for h in h_names:
        print(f"{h:<12}" + "".join(
            f"{lookup[(h, s)]['summary']['hider_win_rate']:>14.3f}" if (h, s) in lookup else f"{'-':>14}"
            for s in s_names), flush=True)
    print("\nMean captures per episode:", flush=True)
    print("            " + "".join(f"{s:>14}" for s in s_names), flush=True)
    for h in h_names:
        print(f"{h:<12}" + "".join(
            f"{lookup[(h, s)]['summary']['mean_captures']:>14.2f}" if (h, s) in lookup else f"{'-':>14}"
            for s in s_names), flush=True)

    out_path = Path(args.out or cfg.get("out", "data/eval/final_matrix.json"))
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    if args.tag:
        out_path = out_path.with_name(out_path.stem + f"_{args.tag}" + out_path.suffix)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "pedestrian_hide_and_seek_eval_matrix_v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": {"episodes": episodes, "seed": seed, "team_sizes": team_sizes, "comm": comm,
                   "deterministic": not args.stochastic, "batch": batch, "randomize": randomize,
                   "workers": args.workers},
        "hider_names": h_names, "seeker_names": s_names,
        "policies": {"hider": {k: _clean_runner_name(v) if not Path(v).exists() else v for k, v in hiders.items()},
                     "seeker": {k: _clean_runner_name(v) if not Path(v).exists() else v for k, v in seekers.items()}},
        "hider_win_rate": {h: {s: lookup[(h, s)]["summary"]["hider_win_rate"] for s in s_names if (h, s) in lookup}
                           for h in h_names},
        "hider_win_ci95": {h: {s: lookup[(h, s)]["summary"]["hider_win_ci95"] for s in s_names if (h, s) in lookup}
                           for h in h_names},
        "mean_captures": {h: {s: lookup[(h, s)]["summary"]["mean_captures"] for s in s_names if (h, s) in lookup}
                          for h in h_names},
        "results": results,
        "wall_seconds": round(time.time() - t0, 2),
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[matrix] wrote {out_path} in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
