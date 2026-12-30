"""Round-robin ELO tournament for pedestrian hide-and-seek policies.

Hider entrants play seeker entrants in every combination (team-specialised
policies: scripted, random, mixed_random or exported GRU actor ``.npz``).
Every pairing plays the same number of full 80 s episodes on a matched seed
block.  Ratings are standard ELO (initial 1500, logistic expectation, K = 24)
fitted by iterative sweeps over all recorded games with a per-sweep K decay
(40 sweeps, K x 0.9^s, floor 1.0), so the final table is insensitive to the
order in which pairings were simulated.  Everything is written under
``data/tournaments/<run>/`` (tournament.json, matches.json/csv, ratings.csv,
REPORT.md).  This script never schedules jobs by itself.

Example:
    python training/tournament.py --out data/tournaments/main \\
        --hider-npz ppo=data/train/sp_comm/exports/final_hider.npz \\
        --seeker-npz ppo=data/train/sp_comm/exports/final_seeker.npz \\
        --episodes 24 --workers 3 --comm
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import datetime as _dt
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "lib", ROOT / "training", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from training.evaluate import evaluate_chunked, summarize  # noqa: E402

K_FACTOR = 24.0
INITIAL_ELO = 1500.0
DEFAULT_HIDERS = [("scripted", "scripted"), ("random", "random"), ("mixed_random", "mixed_random")]
DEFAULT_SEEKERS = [("scripted", "scripted"), ("random", "random"), ("mixed_random", "mixed_random")]
ELO_SWEEPS = 40
ELO_K_DECAY = 0.9


def parse_entrants(raw_list: list[str] | None, defaults: list[tuple[str, str]]) -> list[tuple[str, str]]:
    out = list(defaults)
    seen = {n for n, _ in out}
    for item in raw_list or []:
        if "=" not in item:
            raise ValueError(f"Entrant must be name=policy_id, got {item!r}")
        name, pid = item.split("=", 1)
        name = name.strip()
        if name in seen:
            raise ValueError(f"duplicate entrant name {name!r}")
        seen.add(name)
        out.append((name, pid.strip()))
    return out


def _pair_task(task: dict) -> dict:
    rows = evaluate_chunked(
        task["hider_policy"], task["seeker_policy"], n_episodes=task["episodes"], seed_base=task["seed"],
        team_sizes=tuple(task["team_sizes"]), comm=task["comm"], deterministic=True, batch=task["batch"],
    )
    sm = summarize(rows)
    n = int(sm["episodes"])
    hw = int(round(sm["hider_win_rate"] * n))
    return {
        "hider_name": task["hider_name"], "seeker_name": task["seeker_name"],
        "hider_policy": task["hider_policy"], "seeker_policy": task["seeker_policy"],
        "seed": task["seed"], "episodes": n, "hider_wins": hw, "seeker_wins": n - hw,
        "hider_win_rate": round(sm["hider_win_rate"], 4), "hider_win_ci95": round(sm["hider_win_ci95"], 4),
        "mean_steps": round(sm["mean_steps"], 2), "mean_captures": round(sm["mean_captures"], 4),
        "mean_mortify_casts": round(sm["mean_mortify_casts"], 3),
        "mean_seeker_blocked_attempts": round(sm["mean_seeker_blocked_attempts"], 3),
        "mean_deployments": round(sm["mean_deployments"], 3), "mean_stacks": round(sm["mean_stacks"], 3),
        "mean_ladder_climbs": round(sm["mean_ladder_climbs"], 3),
        "mean_jumps": round(sm["mean_jumps"], 3), "mean_ramp_jumps": round(sm["mean_ramp_jumps"], 3),
        "mean_messages_sent": round(sm["mean_messages_sent"], 3),
        "mean_messages_delivered": round(sm["mean_messages_delivered"], 3),
        "mean_conceal_steps": round(sm["mean_conceal_steps"], 2),
        "mean_hider_return": round(sm["mean_hider_return"], 4),
        "mean_seeker_return": round(sm["mean_seeker_return"], 4),
        "wall_seconds": 0.0,
    }


def expected_score(rating_a: float, rating_b: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))


def compute_ratings(matches: list[dict], hiders: list[tuple[str, str]], seekers: list[tuple[str, str]],
                    sweeps: int = ELO_SWEEPS, k_decay: float = ELO_K_DECAY) -> list[dict]:
    state: dict[str, dict] = {}
    for name, pid in hiders:
        state[f"hider:{name}"] = {"entity": f"hider:{name}", "role": "hider", "name": name, "policy": pid,
                                  "elo": INITIAL_ELO, "games": 0, "wins": 0, "losses": 0}
    for name, pid in seekers:
        state[f"seeker:{name}"] = {"entity": f"seeker:{name}", "role": "seeker", "name": name, "policy": pid,
                                   "elo": INITIAL_ELO, "games": 0, "wins": 0, "losses": 0}
    for m in matches:
        he, se = state[f"hider:{m['hider_name']}"], state[f"seeker:{m['seeker_name']}"]
        n, hw = int(m["episodes"]), int(m["hider_wins"])
        he["games"] += n
        se["games"] += n
        he["wins"] += hw
        he["losses"] += n - hw
        se["wins"] += n - hw
        se["losses"] += hw
    for sweep in range(max(1, int(sweeps))):
        k = max(1.0, K_FACTOR * (k_decay ** sweep))
        for m in matches:
            he, se = state[f"hider:{m['hider_name']}"], state[f"seeker:{m['seeker_name']}"]
            n, hw = int(m["episodes"]), int(m["hider_wins"])
            for g in range(n):
                hider_won = g < hw
                ra, rb = he["elo"], se["elo"]
                delta = k * ((1.0 if hider_won else 0.0) - expected_score(ra, rb))
                he["elo"] = ra + delta
                se["elo"] = rb - delta
    rows = []
    for entity, st in state.items():
        row = dict(st)
        row["elo"] = round(row["elo"], 1)
        row["win_rate"] = round(row["wins"] / row["games"], 4) if row["games"] else 0.0
        rows.append(row)
    rows.sort(key=lambda r: (r["role"], -r["elo"], r["name"]))
    return rows


def _write_markdown(path: Path, meta: dict, ratings: list[dict], matches: list[dict]) -> None:
    lines = [
        f"# Pedestrian hide-and-seek ELO tournament - {meta['run']}",
        "",
        f"- Run UTC: {meta['created_utc']}",
        f"- Episodes per pairing: {meta['config']['episodes']} (seeds from {meta['config']['seed']}, "
        f"team sizes {meta['config']['team_sizes']}, comm={meta['config']['comm']})",
        f"- ELO: initial {INITIAL_ELO:.0f}, logistic expectation, K={K_FACTOR:.0f} x "
        f"{meta['config']['elo_k_decay']} per sweep ({meta['config']['elo_sweeps']} sweeps, floor 1.0)",
        "- Each role has its own entrant pool, so hider and seeker ratings are not comparable across roles.",
        "- `scripted` = heuristic builder/engineer (hider) or patrol/chase/dismantle (seeker); "
        "`random` = masked uniform random; `mixed_random` = 35% random, else no-op.",
        "",
        "## Ratings",
        "",
        "| Role | Entrant | Policy | ELO | Games | Wins | Losses | Win rate |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in ratings:
        lines.append(f"| {r['role']} | {r['name']} | `{r['policy']}` | {r['elo']:.1f} | {r['games']} | "
                     f"{r['wins']} | {r['losses']} | {r['win_rate']:.3f} |")
    lines += [
        "",
        "## Matches (hider entrant vs seeker entrant)",
        "",
        "| Hider | Seeker | Eps | Hider wins | Seeker wins | Hider win rate | Captures | Mortify | Blocked | Deploy | Stacks | Ladder climbs | Conceal steps | Hider ret | Seeker ret |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in matches:
        lines.append(
            f"| {m['hider_name']} | {m['seeker_name']} | {m['episodes']} | {m['hider_wins']} | {m['seeker_wins']} | "
            f"{m['hider_win_rate']:.3f} | {m['mean_captures']:.2f} | {m['mean_mortify_casts']:.2f} | "
            f"{m['mean_seeker_blocked_attempts']:.2f} | {m['mean_deployments']:.2f} | {m['mean_stacks']:.2f} | "
            f"{m['mean_ladder_climbs']:.2f} | {m['mean_conceal_steps']:.1f} | "
            f"{m['mean_hider_return']:+.3f} | {m['mean_seeker_return']:+.3f} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hider-npz", action="append", default=[], help="name=policy_id for a hider entrant")
    ap.add_argument("--seeker-npz", action="append", default=[], help="name=policy_id for a seeker entrant")
    ap.add_argument("--no-defaults", action="store_true", help="do not include scripted/random/mixed_random")
    ap.add_argument("--episodes", type=int, default=16, help="episodes per pairing")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--team-sizes", default="5,5")
    ap.add_argument("--no-comm", dest="comm", action="store_false", default=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--elo-sweeps", type=int, default=ELO_SWEEPS)
    ap.add_argument("--elo-decay", type=float, default=ELO_K_DECAY)
    ap.add_argument("--out", default="")
    ap.add_argument("--monthly", action="store_true", help="write to data/tournaments/<YYYY-MM>/")
    ap.add_argument("--month", default="", help="YYYY-MM for --monthly")
    args = ap.parse_args(argv)

    defaults_h = [] if args.no_defaults else DEFAULT_HIDERS
    defaults_s = [] if args.no_defaults else DEFAULT_SEEKERS
    hiders = parse_entrants(args.hider_npz, defaults_h)
    seekers = parse_entrants(args.seeker_npz, defaults_s)
    if not hiders or not seekers:
        raise SystemExit("need at least one hider and one seeker entrant")
    nh, ns = [int(v) for v in args.team_sizes.split(",")]
    team_sizes = (nh, ns)

    tasks, idx = [], 0
    for h_name, h_pid in hiders:
        for s_name, s_pid in seekers:
            tasks.append({"hider_name": h_name, "seeker_name": s_name, "hider_policy": h_pid,
                          "seeker_policy": s_pid, "episodes": args.episodes, "seed": args.seed + 1000 * idx,
                          "team_sizes": team_sizes, "comm": args.comm, "batch": min(args.batch, args.episodes)})
            idx += 1

    month = args.month.strip() or _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m")
    if args.out:
        out_dir = Path(args.out)
        if not out_dir.is_absolute():
            out_dir = ROOT / out_dir
    elif args.monthly:
        out_dir = ROOT / "data" / "tournaments" / month
    else:
        out_dir = ROOT / "data" / "tournaments" / f"adhoc_{_dt.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"[tournament] {len(hiders)} hider x {len(seekers)} seeker = {len(tasks)} pairings, "
          f"{args.episodes} episodes each, workers={args.workers}, out={out_dir}", flush=True)
    results: list[dict] = []
    if args.workers > 1 and len(tasks) > 1:
        with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for i, res in enumerate(ex.map(_pair_task, tasks), 1):
                results.append(res)
                print(f"[tournament] {i:02d}/{len(tasks)} {res['hider_name']} vs {res['seeker_name']}: "
                      f"{res['hider_wins']}-{res['seeker_wins']} caps={res['mean_captures']:.2f}", flush=True)
    else:
        for i, task in enumerate(tasks, 1):
            t1 = time.time()
            res = _pair_task(task)
            res["wall_seconds"] = round(time.time() - t1, 2)
            results.append(res)
            print(f"[tournament] {i:02d}/{len(tasks)} {res['hider_name']} vs {res['seeker_name']}: "
                  f"{res['hider_wins']}-{res['seeker_wins']} caps={res['mean_captures']:.2f} "
                  f"wall={res['wall_seconds']}s", flush=True)

    ratings = compute_ratings(results, hiders, seekers, sweeps=args.elo_sweeps, k_decay=args.elo_decay)
    created = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    meta = {
        "schema": "pedestrian_hide_and_seek_elo_tournament_v1",
        "created_utc": created, "month": month if args.monthly else None, "run": out_dir.name,
        "config": {"episodes": args.episodes, "seed": args.seed, "team_sizes": list(team_sizes),
                   "comm": bool(args.comm), "elo_k": K_FACTOR, "elo_initial": INITIAL_ELO,
                   "elo_method": "iterative per-episode elo with per-sweep K decay",
                   "elo_sweeps": int(args.elo_sweeps), "elo_k_decay": float(args.elo_decay)},
        "hider_entrants": [{"name": n, "policy": p} for n, p in hiders],
        "seeker_entrants": [{"name": n, "policy": p} for n, p in seekers],
        "ratings": ratings, "matches": results, "wall_seconds": round(time.time() - t0, 2),
    }
    (out_dir / "tournament.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (out_dir / "matches.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    with open(out_dir / "ratings.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["entity", "role", "name", "policy", "elo", "games", "wins", "losses", "win_rate"])
        w.writeheader()
        w.writerows(ratings)
    match_cols = ["hider_name", "seeker_name", "hider_policy", "seeker_policy", "seed", "episodes",
                  "hider_wins", "seeker_wins", "hider_win_rate", "hider_win_ci95", "mean_steps", "mean_captures",
                  "mean_mortify_casts", "mean_seeker_blocked_attempts", "mean_deployments", "mean_stacks",
                  "mean_ladder_climbs", "mean_jumps", "mean_ramp_jumps", "mean_messages_sent",
                  "mean_messages_delivered", "mean_conceal_steps", "mean_hider_return", "mean_seeker_return"]
    with open(out_dir / "matches.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=match_cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(results)
    _write_markdown(out_dir / "REPORT.md", meta, ratings, results)
    print("[tournament] final ratings:", flush=True)
    for r in ratings:
        print(f"  {r['entity']:<28} elo={r['elo']:7.1f} games={r['games']:3d} wins={r['wins']:3d} "
              f"losses={r['losses']:3d}", flush=True)
    print(f"[tournament] wrote {out_dir} in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
