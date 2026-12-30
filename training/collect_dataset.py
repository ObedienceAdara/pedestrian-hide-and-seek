"""Collect a fast-environment (ArenaCore, no Webots) dataset for both teams.

The Webots supervisor writes datasets from the rendered show runs; this script
writes the same per-team tensor layout from the fast rules engine, so a larger
offline dataset can be gathered in seconds on CPU with exported NumPy actors,
scripted baselines or random policies.

For every episode ``ep`` two files are written (teams kept separate):

  <out>/hider/ep_000.npz    obs (T,5,244) f32, move/interact/target/msg masks
                            (T,5,N) u8, can_act (T,5) bool, actions (T,5,4) i16,
                            reward (T,) f32 (team reward), gs (T,284) f32
  <out>/seeker/ep_000.npz   same, for the seeker half of the agents

plus ``<out>/episodes.csv`` (one row per episode) and ``<out>/meta.json``.

Usage:
  python training/collect_dataset.py --hider scripted --seeker scripted \
      --episodes 16 --out data/datasets/fastenv_scripted
  python training/collect_dataset.py \
      --hider data/train/sp_comm/exports/final_hider.npz \
      --seeker data/train/sp_comm/exports/final_seeker.npz \
      --episodes 32 --stochastic --out data/datasets/fastenv_ppo_sp
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / "lib"
if str(LIB) not in sys.path:
    sys.path.insert(0, str(LIB))

from arena_common import spec as S  # noqa: E402
from arena_common.core import ArenaCore  # noqa: E402
from arena_common.policy_runtime import NumpyPolicy, random_actions  # noqa: E402
from arena_common.scripted import ScriptedPolicy  # noqa: E402

TEAM_BASE = {"hider": 0, "seeker": S.N_HIDERS}
MASK_SIZES = {"move": S.NUM_MOVE_ACTIONS, "interact": S.NUM_INTERACT_ACTIONS,
              "target": S.NUM_TARGET_ACTIONS, "msg": S.NUM_MSG_TOKENS}


def resolve_policy(ident: str) -> str:
    ident = str(ident).strip()
    if ident in ("scripted", "random", "mixed_random", "passive"):
        return ident
    cands = [Path(ident)]
    if not Path(ident).is_absolute():
        cands += [ROOT / ident, ROOT / "data" / "policies" / ident, ROOT / "data" / "policies" / (ident + ".npz")]
        if not ident.endswith(".npz"):
            cands.append(ROOT / (ident + ".npz"))
    for c in cands:
        if c.exists() and c.is_file():
            return str(c.resolve())
    raise FileNotFoundError(f"policy not found: {ident}")


class Policy:
    """scripted / random / mixed_random / passive / neural .npz action source."""

    def __init__(self, role: str, ident: str, comm: bool, deterministic: bool, seed: int):
        self.role = role
        self.ident = ident
        self.comm = bool(comm)
        self.deterministic = bool(deterministic)
        self.seed = int(seed)
        self.base = TEAM_BASE[role]
        self.model: NumpyPolicy | None = None
        self.scripted: ScriptedPolicy | None = None
        self.rng = np.random.default_rng(seed)
        if ident == "scripted":
            self.kind = "scripted"
        elif ident in ("random", "mixed_random", "passive"):
            self.kind = ident
        else:
            self.kind = "neural"
            self.model = NumpyPolicy(resolve_policy(ident), role=role, comm=comm,
                                     deterministic=deterministic, seed=seed)

    @property
    def label(self) -> str:
        if self.kind == "neural" and self.model is not None:
            return f"neural:{self.model.name}:{Path(self.model.actor.path).name}"
        return self.kind

    def reset(self, ep: int) -> None:
        seed = self.seed * 1000003 + ep * 7919 + (11 if self.role == "hider" else 29)
        if self.kind == "scripted":
            self.scripted = ScriptedPolicy(self.role)
        elif self.kind in ("random", "mixed_random"):
            self.rng = np.random.default_rng(seed)
        elif self.kind == "neural" and self.model is not None:
            self.model.reset(1)
            self.model.rng = np.random.default_rng(seed)

    def act(self, core: ArenaCore):
        z = lambda: np.zeros(S.N_AGENTS, dtype=np.int64)  # noqa: E731
        if self.kind == "passive":
            return z(), z(), z(), z()
        if self.kind == "scripted":
            m, it, ta, ms = self.scripted.act(core)
            return (np.asarray(m, dtype=np.int64), np.asarray(it, dtype=np.int64),
                    np.asarray(ta, dtype=np.int64), np.asarray(ms, dtype=np.int64))
        if self.kind in ("random", "mixed_random"):
            if self.kind == "mixed_random" and self.rng.random() > 0.35:
                return z(), z(), z(), z()
            m, it, ta, ms = random_actions(core, self.rng, msg_prob=0.2 if self.role == "hider" else 0.1)
            return m, it, ta, ms
        self.model.ensure_batch(1)
        m, it, ta, ms = self.model.act_cores([core])[0]
        return (np.asarray(m, dtype=np.int64), np.asarray(it, dtype=np.int64),
                np.asarray(ta, dtype=np.int64), np.asarray(ms, dtype=np.int64))


def _empty_team_buffers():
    return {"obs": [], "move": [], "interact": [], "target": [], "msg": [], "can_act": [],
            "actions": [], "reward": [], "gs": []}


def _record_state(buf: dict, core: ArenaCore, team: str) -> None:
    base = TEAM_BASE[team]
    obs = np.zeros((5, S.OBS_DIM), dtype=np.float32)
    masks = {h: np.zeros((5, n), dtype=np.uint8) for h, n in MASK_SIZES.items()}
    can = np.zeros(5, dtype=bool)
    for k in range(5):
        o, mm, mi, mt, mg, c = core.build_obs_masks(base + k)
        obs[k] = o
        masks["move"][k] = mm
        masks["interact"][k] = mi
        masks["target"][k] = mt
        masks["msg"][k] = mg
        can[k] = bool(c)
    buf["obs"].append(obs)
    for h in MASK_SIZES:
        buf[h].append(masks[h])
    buf["can_act"].append(can)
    buf["gs"].append(core.global_state())


def _record_result(buf: dict, team: str, actions: np.ndarray, reward: float) -> None:
    base = TEAM_BASE[team]
    acts = np.zeros((5, 4), dtype=np.int16)
    for k in range(5):
        i = base + k
        acts[k] = (int(actions[0][i]), int(actions[1][i]), int(actions[2][i]), int(actions[3][i]))
    buf["actions"].append(acts)
    buf["reward"].append(float(reward))


def _save_team(path: Path, team: str, buf: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        obs=np.stack(buf["obs"]).astype(np.float32),
        move=np.stack(buf["move"]).astype(np.uint8),
        interact=np.stack(buf["interact"]).astype(np.uint8),
        target=np.stack(buf["target"]).astype(np.uint8),
        msg=np.stack(buf["msg"]).astype(np.uint8),
        can_act=np.stack(buf["can_act"]).astype(bool),
        actions=np.stack(buf["actions"]).astype(np.int16),
        reward=np.asarray(buf["reward"], dtype=np.float32),
        gs=np.stack(buf["gs"]).astype(np.float32),
        team=np.asarray(team),
    )


def parse_team_sizes(raw: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for part in str(raw).split(";"):
        part = part.strip()
        if not part:
            continue
        a, b = part.split(",")
        nh, ns = int(a), int(b)
        if not (S.TEAM_SIZE_MIN <= nh <= S.TEAM_SIZE_MAX and S.TEAM_SIZE_MIN <= ns <= S.TEAM_SIZE_MAX):
            raise ValueError(f"team size out of range: {part!r}")
        out.append((nh, ns))
    if not out:
        raise ValueError("no team sizes given")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hider", default="scripted", help="scripted | random | mixed_random | passive | .npz path")
    ap.add_argument("--seeker", default="scripted")
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--team-sizes", default="5,5;4,4;3,3")
    ap.add_argument("--no-comm", dest="comm", action="store_false", default=True)
    ap.add_argument("--stochastic", action="store_true", help="sample neural actions instead of argmax")
    ap.add_argument("--no-randomize", dest="randomize", action="store_false", default=True)
    ap.add_argument("--out", default="data/datasets/fastenv_scripted")
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    sizes = parse_team_sizes(args.team_sizes)

    hider = Policy("hider", args.hider, args.comm, not args.stochastic, args.seed)
    seeker = Policy("seeker", args.seeker, args.comm, not args.stochastic, args.seed)
    core = ArenaCore(seed=args.seed, comm=args.comm, randomize=args.randomize)

    wall0 = time.time()
    rows: list[dict] = []
    totals = {t: 0 for t in S.TEAMS}
    for ep in range(args.episodes):
        ts = sizes[ep % len(sizes)]
        ep_seed = args.seed + ep * 7919
        core.rng = np.random.default_rng(ep_seed)
        core.reset(team_sizes=ts, randomize=args.randomize)
        hider.reset(ep)
        seeker.reset(ep)
        bufs = {t: _empty_team_buffers() for t in S.TEAMS}
        t0 = time.time()
        while not core.done and core.step_idx < S.TOTAL_STEPS:
            for team in S.TEAMS:
                _record_state(bufs[team], core, team)
            ha = hider.act(core)
            sa = seeker.act(core)
            is_h = np.arange(S.N_AGENTS) < S.N_HIDERS
            actions = tuple(np.where(is_h, a, b).astype(np.int64) for a, b in zip(ha, sa))
            res = core.step(*actions)
            for team in S.TEAMS:
                _record_result(bufs[team], team, actions, res["rewards"][team])
            totals["hider"] += 1
            totals["seeker"] += 1
        for team in S.TEAMS:
            _save_team(out_dir / team / f"ep_{ep:03d}.npz", team, bufs[team])
        sm = core.summary()
        alive_h = int(sm["alive_hiders"])
        winner = "hider" if core.winner == S.WINNER_HIDER else "seeker"
        rows.append({
            "episode": ep, "episode_seed": ep_seed, "hiders": ts[0], "seekers": ts[1],
            "winner": winner, "steps": int(core.step_idx), "captures": int(sm["captures"]),
            "alive_hiders": alive_h, "hider_return": round(float(sm["hider_return"]), 6),
            "seeker_return": round(float(sm["seeker_return"]), 6),
            "mortify_casts": int(sm["mortify_casts"]), "stacks": int(sm["stacks"]),
            "deployments": int(sm["deployments"]), "ladder_climbs": int(sm["ladder_climbs"]),
            "jumps": int(sm["jumps"]), "ramp_jumps": int(sm["ramp_jumps"]),
            "hider_visible_steps": int(sm["hider_visible_steps"]),
            "hider_hidden_steps": int(sm["hider_hidden_steps"]),
            "hider_visible_step_rate": round(
                float(sm["hider_visible_steps"]) / max(1, int(sm["hider_visible_steps"]) + int(sm["hider_hidden_steps"])), 6),
            "messages_sent": int(sm["messages_sent"]),
            "messages_delivered": int(sm["messages_delivered"]),
            "wall_seconds": round(time.time() - t0, 3),
        })
        print(f"[collect_dataset] ep={ep} {ts[0]}v{ts[1]} winner={winner} steps={core.step_idx} "
              f"caps={sm['captures']} hret={sm['hider_return']:+.3f} wall={rows[-1]['wall_seconds']:.2f}s",
              flush=True)

    cols = list(rows[0].keys()) if rows else []
    if rows:
        with open(out_dir / "episodes.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
    wall = time.time() - wall0
    meta = {
        "schema": "pedestrian_fastenv_dataset_v1",
        "out_dir": str(out_dir),
        "policies": {"hider": {"requested": args.hider, "resolved": hider.label},
                     "seeker": {"requested": args.seeker, "resolved": seeker.label}},
        "config": {"episodes": args.episodes, "seed": args.seed, "team_sizes": args.team_sizes,
                   "comm": args.comm, "stochastic": args.stochastic, "randomize": args.randomize,
                   "max_steps": S.TOTAL_STEPS},
        "decision_steps": totals["hider"],
        "tensor_shapes": {"obs": [5, S.OBS_DIM], "gs": [S.GS_DIM],
                          "move": [5, S.NUM_MOVE_ACTIONS], "interact": [5, S.NUM_INTERACT_ACTIONS],
                          "target": [5, S.NUM_TARGET_ACTIONS], "msg": [5, S.NUM_MSG_TOKENS]},
        "aggregate": {
            "episodes": len(rows),
            "hider_wins": int(sum(1 for r in rows if r["winner"] == "hider")),
            "seeker_wins": int(sum(1 for r in rows if r["winner"] == "seeker")),
            "mean_captures": round(float(np.mean([r["captures"] for r in rows])), 4) if rows else None,
            "mean_mortify_casts": round(float(np.mean([r["mortify_casts"] for r in rows])), 4) if rows else None,
            "mean_deployments": round(float(np.mean([r["deployments"] for r in rows])), 4) if rows else None,
            "mean_ladder_climbs": round(float(np.mean([r["ladder_climbs"] for r in rows])), 4) if rows else None,
            "mean_jumps": round(float(np.mean([r["jumps"] for r in rows])), 4) if rows else None,
            "mean_ramp_jumps": round(float(np.mean([r["ramp_jumps"] for r in rows])), 4) if rows else None,
            "mean_hider_visible_steps": round(float(np.mean([r["hider_visible_steps"] for r in rows])), 4) if rows else None,
            "mean_hider_visible_step_rate": round(float(np.mean([r["hider_visible_step_rate"] for r in rows])), 4) if rows else None,
        },
        "files": {"hider": [f"hider/ep_{ep:03d}.npz" for ep in range(len(rows))],
                  "seeker": [f"seeker/ep_{ep:03d}.npz" for ep in range(len(rows))]},
        "wall_seconds": round(wall, 2),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[collect_dataset] wrote {out_dir} episodes={len(rows)} steps/team={totals['hider']} wall={wall:.2f}s",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
