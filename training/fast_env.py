"""Vectorised batched environment for MAPPO training (no Webots needed).

Wraps N independent :class:`ArenaCore` episodes.  Auto-resets finished
episodes and exposes per-team observations, action masks and active flags.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / "lib"
if str(LIB) not in sys.path:
    sys.path.insert(0, str(LIB))

from arena_common import spec as S  # noqa: E402
from arena_common.core import ArenaCore  # noqa: E402

HEADS = ("move", "interact", "target", "msg")
HEAD_SIZES = {
    "move": S.NUM_MOVE_ACTIONS,
    "interact": S.NUM_INTERACT_ACTIONS,
    "target": S.NUM_TARGET_ACTIONS,
    "msg": S.NUM_MSG_TOKENS,
}
TEAM_BASE = {"hider": 0, "seeker": S.N_HIDERS}


class VecEnv:
    def __init__(self, n_envs: int = 16, seed: int = 0, comm: bool = True,
                 team_sizes: Sequence[tuple[int, int]] = ((3, 3), (4, 4), (5, 5)),
                 randomize: bool = True, max_steps: int = S.TOTAL_STEPS):
        self.n = int(n_envs)
        self.comm = bool(comm)
        if isinstance(team_sizes, tuple) and len(team_sizes) == 2 and all(isinstance(v, (int, np.integer)) for v in team_sizes):
            self.team_sizes = [(int(team_sizes[0]), int(team_sizes[1]))]
        else:
            self.team_sizes = [(int(a), int(b)) for a, b in team_sizes]
        self.randomize = bool(randomize)
        self.max_steps = int(max_steps)
        self._seed0 = int(seed)
        self.cores: list[ArenaCore] = []
        self.ep_seeds: list[int] = [0] * self.n
        self._ep_counter = 0
        self.obs: dict[str, np.ndarray] = {}
        self.masks: dict[str, dict[str, np.ndarray]] = {}
        self.can_act: dict[str, np.ndarray] = {}
        self.gs = np.zeros((self.n, S.GS_DIM), dtype=np.float32)
        self._reset_all(seed)

    # ------------------------------------------------------------ lifecycle
    def _new_episode(self, env_idx: int, seed: int) -> dict[str, Any]:
        sizes = self.team_sizes[self._ep_counter % len(self.team_sizes)] if len(self.team_sizes) > 1 else self.team_sizes[0]
        self._ep_counter += 1
        core = ArenaCore(seed=seed, comm=self.comm, randomize=self.randomize)
        core.reset(team_sizes=sizes, randomize=self.randomize)
        if env_idx < len(self.cores):
            self.cores[env_idx] = core
        else:
            self.cores.append(core)
        self.ep_seeds[env_idx] = seed
        return {"team_sizes": sizes, "seed": seed}

    def _reset_all(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        self._ep_seeds_rng = rng
        base = int(seed) * 100003 + 7
        for k in range(self.n):
            self._new_episode(k, base + k)

    def _current_seed(self) -> int:
        return int(self._ep_seeds_rng.integers(1, 2**31 - 1))

    # ------------------------------------------------------------- encoding
    def _encode(self) -> None:
        n = self.n
        obs_all = np.zeros((n, S.N_AGENTS, S.OBS_DIM), dtype=np.float32)
        mk = {h: np.zeros((n, S.N_AGENTS, sz), dtype=np.uint8) for h, sz in HEAD_SIZES.items()}
        can = np.zeros((n, S.N_AGENTS), dtype=np.float32)
        gs = np.zeros((n, S.GS_DIM), dtype=np.float32)
        for b, core in enumerate(self.cores):
            gs[b] = core.global_state()
            for i in range(S.N_AGENTS):
                if not core.alive[i]:
                    # dead slot: valid dummy masks (option 0 only) and can_act=0
                    mk["move"][b, i, 0] = 1
                    mk["interact"][b, i, 0] = 1
                    mk["target"][b, i, 0] = 1
                    mk["msg"][b, i, 0] = 1
                    continue
                o, mm, mi, mt, mg, ca = core.build_obs_masks(i)
                obs_all[b, i] = o
                mk["move"][b, i] = mm
                mk["interact"][b, i] = mi
                mk["target"][b, i] = mt
                mk["msg"][b, i] = mg
                can[b, i] = ca
        self._obs_all = obs_all
        self._mk_all = mk
        self._can_all = can
        self.gs = gs
        self.obs = {t: obs_all[:, TEAM_BASE[t]:TEAM_BASE[t] + 5] for t in S.TEAMS}
        self.masks = {t: {h: mk[h][:, TEAM_BASE[t]:TEAM_BASE[t] + 5] for h in HEADS} for t in S.TEAMS}
        self.can_act = {t: can[:, TEAM_BASE[t]:TEAM_BASE[t] + 5] for t in S.TEAMS}

    def reset(self) -> dict[str, Any]:
        self._reset_all(self._seed0)
        self._encode()
        return self.current()

    def current(self) -> dict[str, Any]:
        return {
            "obs": self.obs, "masks": self.masks, "can_act": self.can_act, "gs": self.gs,
            "obs_all": self._obs_all, "masks_all": self._mk_all, "can_all": self._can_all,
        }

    # ------------------------------------------------------------------ step
    def step(self, move: np.ndarray, interact: np.ndarray, target: np.ndarray, msg: np.ndarray):
        """Actions: int arrays (N, 10).  Returns (obs_next, rewards, dones, infos)."""
        move = np.asarray(move, dtype=np.int64)
        interact = np.asarray(interact, dtype=np.int64)
        target = np.asarray(target, dtype=np.int64)
        msg = np.asarray(msg, dtype=np.int64)
        if not self.comm:
            msg = np.zeros_like(msg)
        rewards = {t: np.zeros(self.n, dtype=np.float32) for t in S.TEAMS}
        dones = np.zeros(self.n, dtype=bool)
        infos: list[dict[str, Any]] = [{} for _ in range(self.n)]
        for b, core in enumerate(self.cores):
            # Safety: clamp actions to legal ranges (learned policies are masked,
            # but scripted/random opponents act through adapters too).
            r = core.step(move[b], interact[b], target[b], msg[b])
            rewards["seeker"][b] = r["rewards"]["seeker"]
            rewards["hider"][b] = r["rewards"]["hider"]
            if r["done"]:
                dones[b] = True
                infos[b] = {"episode": core.summary(), "seed": self.ep_seeds[b], "team_sizes": core.team_size,
                            "steps": int(core.step_idx), "truncated": bool(core.step_idx >= self.max_steps)}
                self._new_episode(b, self._current_seed())
        self._encode()
        return self.current(), rewards, dones, infos

