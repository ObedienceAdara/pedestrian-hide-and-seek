"""Evaluation runtime and CLI: scripted / random / exported .npz policies.

A *runner* adapts a policy identifier to batched evaluation:
    runner.reset(batch); acts = runner.act_cores(cores, indices)
Each returned action is a 4-tuple of length-10 int arrays (full arena action).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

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
STAT_KEYS = [
    "captures", "mortify_casts", "seeker_blocked_attempts", "jumps", "vaults", "ramp_jumps",
    "ramp_climbs", "ladder_climbs", "deployments", "stacks", "pushes", "grabs", "drops",
    "messages_sent", "messages_delivered", "messages_dropped", "conceal_steps", "prop_lock_steps",
    "hider_visible_steps", "hider_hidden_steps",
]


def resolve_policy(identifier: str) -> str:
    """Return a canonical identifier: builtin name or existing .npz path."""
    ident = str(identifier).strip()
    if ident in ("scripted", "random", "mixed_random", "passive"):
        return ident
    candidates = [Path(ident), ROOT / ident, ROOT / "data" / "policies" / ident]
    if not ident.endswith(".npz"):
        candidates += [Path(ident + ".npz"), ROOT / "data" / "policies" / (ident + ".npz")]
    for c in candidates:
        if c.exists():
            return str(c.resolve())
    # Common shorthand: "bc_hider" -> data/policies/bc_hider.npz
    for base in (ROOT / "data" / "policies", Path("data/policies")):
        cand = base / f"{ident}.npz"
        if cand.exists():
            return str(cand.resolve())
    raise FileNotFoundError(f"unknown policy identifier: {identifier}")


class ScriptedRunner:
    def __init__(self, role: str, **kw):
        self.role = role
        self.policies: list[ScriptedPolicy] = []

    def reset(self, batch: int) -> None:
        self.policies = [ScriptedPolicy(self.role) for _ in range(batch)]

    def act_cores(self, cores, indices=None):
        if indices is None:
            indices = list(range(len(cores)))
        return [self.policies[idx].act(core) for idx, core in zip(indices, cores)]


class RandomRunner:
    def __init__(self, role: str, seed: int = 0, msg_prob: float = 0.2, mixed: bool = False, **kw):
        self.role = role
        self.seed = int(seed)
        self.msg_prob = float(msg_prob)
        self.mixed = bool(mixed)
        self.rngs: list[np.random.Generator] = []

    def reset(self, batch: int) -> None:
        self.rngs = [np.random.default_rng(self.seed * 7919 + k) for k in range(batch)]

    def act_cores(self, cores, indices=None):
        if indices is None:
            indices = list(range(len(cores)))
        base = TEAM_BASE[self.role]
        out = []
        for idx, core in zip(indices, cores):
            rng = self.rngs[idx]
            if self.mixed and rng.random() > 0.35:
                out.append(tuple(np.zeros(S.N_AGENTS, dtype=np.int64) for _ in range(4)))
                continue
            m, it, ta, ms = random_actions(core, rng, msg_prob=self.msg_prob if self.role == "hider" else 0.1)
            for arr in (m, it, ta, ms):
                arr[:base] = 0
                arr[base + 5:] = 0
            out.append((m, it, ta, ms))
        return out


class PassiveRunner:
    def __init__(self, role: str, **kw):
        self.role = role

    def reset(self, batch: int) -> None:
        pass

    def act_cores(self, cores, indices=None):
        return [tuple(np.zeros(S.N_AGENTS, dtype=np.int64) for _ in range(4)) for _ in cores]


class NeuralRunner:
    def __init__(self, path: str, role: str, comm: bool = True, deterministic: bool = True, seed: int = 0, **kw):
        self.policy = NumpyPolicy(path, role=role, comm=comm, deterministic=deterministic, seed=seed)
        self.path = path
        self.role = role

    def reset(self, batch: int) -> None:
        self.policy.reset(batch)

    def act_cores(self, cores, indices=None):
        return self.policy.act_cores(cores, indices=indices)

    @property
    def name(self) -> str:
        return self.policy.name


def make_runner(identifier: str, role: str, comm: bool = True, deterministic: bool = True, seed: int = 0):
    ident = resolve_policy(identifier)
    if ident == "scripted":
        return ScriptedRunner(role)
    if ident == "random":
        return RandomRunner(role, seed=seed)
    if ident == "mixed_random":
        return RandomRunner(role, seed=seed, mixed=True)
    if ident == "passive":
        return PassiveRunner(role)
    return NeuralRunner(ident, role=role, comm=comm, deterministic=deterministic, seed=seed)


def _clean_runner_name(identifier: str) -> str:
    ident = resolve_policy(identifier)
    if ident.endswith(".npz"):
        return Path(ident).stem
    return ident


def evaluate_batch(hider_runner, seeker_runner, seeds: list[int], team_sizes: tuple[int, int] = (5, 5),
                   comm: bool = True, randomize: bool = True, max_steps: int = S.TOTAL_STEPS,
                   progress: bool = False) -> list[dict[str, Any]]:
    n = len(seeds)
    cores = []
    for s in seeds:
        c = ArenaCore(seed=int(s), comm=comm, randomize=randomize)
        c.reset(team_sizes=team_sizes, randomize=randomize)
        cores.append(c)
    hider_runner.reset(n)
    seeker_runner.reset(n)
    active = list(range(n))
    rows: dict[int, dict[str, Any]] = {}
    started = time.time()
    step = 0
    while active:
        h_acts = hider_runner.act_cores([cores[b] for b in active], indices=active)
        s_acts = seeker_runner.act_cores([cores[b] for b in active], indices=active)
        nxt = []
        for k, b in enumerate(active):
            hm, hi, ht, hg = h_acts[k]
            sm, si, st, sg = s_acts[k]
            idx = np.arange(S.N_AGENTS) < S.N_HIDERS
            m = np.where(idx, hm, sm)
            it = np.where(idx, hi, si)
            ta = np.where(idx, ht, st)
            ms = np.where(idx, hg, sg)
            core = cores[b]
            core.step(m, it, ta, ms)
            if core.done:
                row = core.summary()
                row["seed"] = int(seeds[b])
                row["team_sizes"] = list(core.team_size)
                row["steps"] = int(core.step_idx)
                rows[b] = row
            else:
                nxt.append(b)
        active = nxt
        step += 1
        if progress and step % 40 == 0:
            print(f"  eval step {step}: {len(active)}/{n} active, {time.time() - started:.1f}s", flush=True)
    return [rows[b] for b in range(n)]


def evaluate_chunked(hider: str, seeker: str, n_episodes: int = 24, seed_base: int = 0,
                     team_sizes: tuple[int, int] = (5, 5), comm: bool = True, deterministic: bool = True,
                     batch: int = 8, randomize: bool = True, max_steps: int = S.TOTAL_STEPS,
                     progress: bool = False) -> list[dict[str, Any]]:
    all_rows: list[dict[str, Any]] = []
    seeds = [seed_base + k for k in range(n_episodes)]
    for c0 in range(0, n_episodes, batch):
        chunk = seeds[c0:c0 + batch]
        hr = make_runner(hider, "hider", comm=comm, deterministic=deterministic, seed=seed_base + c0)
        sr = make_runner(seeker, "seeker", comm=comm, deterministic=deterministic, seed=seed_base + c0 + 50000)
        all_rows += evaluate_batch(hr, sr, chunk, team_sizes=team_sizes, comm=comm, randomize=randomize,
                                   max_steps=max_steps)
    for r in all_rows:
        r["hider_policy"] = _clean_runner_name(hider)
        r["seeker_policy"] = _clean_runner_name(seeker)
    return all_rows


def mean_ci(values: list[float]) -> tuple[float, float]:
    """Mean and normal-approximation 95% half-width (0 when n < 2)."""
    if not values:
        return 0.0, 0.0
    m = float(np.mean(values))
    if len(values) < 2:
        return m, 0.0
    sd = float(np.std(values, ddof=1))
    return m, 1.96 * sd / math.sqrt(len(values))


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"episodes": 0}
    hw = [1.0 if r["winner"] == "hider" else 0.0 for r in rows]
    sw = [1.0 - v for v in hw]
    h_mean, h_ci = mean_ci(hw)
    out: dict[str, Any] = {
        "episodes": n,
        "hider_win_rate": h_mean,
        "hider_win_ci95": h_ci,
        "seeker_win_rate": 1.0 - h_mean,
        "seeker_win_ci95": h_ci,
        "mean_steps": float(np.mean([r["steps"] for r in rows])),
    }
    for key in ["captures", "alive_hiders", "hider_return", "seeker_return"] + STAT_KEYS:
        vals = [float(r.get(key, 0)) for r in rows]
        m, ci = mean_ci(vals)
        out[f"mean_{key}"] = m
        out[f"mean_{key}_ci95"] = ci
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hider", default="scripted")
    ap.add_argument("--seeker", default="scripted")
    ap.add_argument("--episodes", type=int, default=24)
    ap.add_argument("--seed-base", type=int, default=0)
    ap.add_argument("--team-sizes", default="5,5")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--no-comm", dest="comm", action="store_false", default=True)
    ap.add_argument("--stochastic", action="store_true", help="sample actions instead of argmax")
    ap.add_argument("--out", default="")
    ap.add_argument("--json-out", default="", help="write raw per-episode rows")
    ap.add_argument("--progress", action="store_true")
    args = ap.parse_args(argv)
    nh, ns = [int(v) for v in args.team_sizes.split(",")]
    t0 = time.time()
    rows = evaluate_chunked(args.hider, args.seeker, n_episodes=args.episodes, seed_base=args.seed_base,
                            team_sizes=(nh, ns), comm=args.comm, deterministic=not args.stochastic,
                            batch=args.batch, progress=args.progress)
    summary = summarize(rows)
    summary.update({"hider": _clean_runner_name(args.hider), "seeker": _clean_runner_name(args.seeker),
                    "team_sizes": [nh, ns], "comm": bool(args.comm), "seed_base": args.seed_base,
                    "stochastic": bool(args.stochastic), "seconds": round(time.time() - t0, 2)})
    text = json.dumps(summary, indent=2)
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    if args.json_out:
        p = Path(args.json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
