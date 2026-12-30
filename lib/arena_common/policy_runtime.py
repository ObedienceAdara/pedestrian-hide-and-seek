"""Pure-NumPy actor runtime (GRU + masked multi-discrete heads) and helpers.

This is the deployment/evaluation twin of ``training.models.ActorNet``.  It
does not import torch and is safe to use inside Webots controllers.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from . import spec as S

TEAM_SLOT = {"hider": 0, "seeker": S.N_HIDERS}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


def _softmax_masked(logits: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Masked log-softmax along last axis; returns (logp_full, probs)."""
    m = mask.astype(bool)
    any_valid = m.any(axis=-1, keepdims=True)
    first = np.zeros_like(m)
    first[..., 0] = True
    m = np.where(any_valid, m, first)
    masked = np.where(m, logits, -1e30)
    mx = masked.max(axis=-1, keepdims=True)
    ex = np.exp(masked - mx) * m
    s = ex.sum(axis=-1, keepdims=True)
    probs = ex / np.maximum(s, 1e-30)
    logp = np.where(m, masked - mx - np.log(np.maximum(s, 1e-30)), -1e30)
    return logp, probs


class NumpyActor:
    """Stateful batched GRU actor; weights come from an exported actor .npz."""

    def __init__(self, path: str | Path):
        with np.load(path, allow_pickle=False) as z:
            if str(z["format"]) != "gru_v1":
                raise ValueError(f"unsupported actor export format in {path}: {z['format']}")
            self.path = str(path)
            self.obs_dim = int(z["obs_dim"])
            self.hidden = int(z["hidden"])
            self.gru_hidden = int(z["gru_hidden"])
            self.enc_W = np.array(z["enc_W"], dtype=np.float64)
            self.enc_b = np.array(z["enc_b"], dtype=np.float64)
            self.gru_W_ih = np.array(z["gru_W_ih"], dtype=np.float64)
            self.gru_W_hh = np.array(z["gru_W_hh"], dtype=np.float64)
            self.gru_b_ih = np.array(z["gru_b_ih"], dtype=np.float64)
            self.gru_b_hh = np.array(z["gru_b_hh"], dtype=np.float64)
            self.heads: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for head in ("move", "interact", "target", "msg"):
                self.heads[head] = (
                    np.array(z[f"{head}_W"], dtype=np.float64),
                    np.array(z[f"{head}_b"], dtype=np.float64),
                )
            self.team = str(z["team"]) if "team" in z.files else None
            self.comm_enabled = bool(z["comm_enabled"]) if "comm_enabled" in z.files else True
            self.label = str(z["label"]) if "label" in z.files else Path(path).stem
            self.msg_bias_argmax = int(np.argmax(self.heads["msg"][1]))

    def init_hidden(self, batch: int, slots: int = 5) -> np.ndarray:
        return np.zeros((batch, slots, self.gru_hidden), dtype=np.float64)

    def _step(self, obs_flat: np.ndarray, h: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """obs_flat (N, D), h (N, H)."""
        x = np.clip(obs_flat, -5.0, 5.0).astype(np.float64)
        feat = np.tanh(x @ self.enc_W.T + self.enc_b)
        gi = feat @ self.gru_W_ih.T + self.gru_b_ih
        gh = h @ self.gru_W_hh.T + self.gru_b_hh
        H = self.gru_hidden
        r = _sigmoid(gi[:, :H] + gh[:, :H])
        z = _sigmoid(gi[:, H:2 * H] + gh[:, H:2 * H])
        n = np.tanh(gi[:, 2 * H:] + r * gh[:, 2 * H:])
        h_new = (1.0 - z) * n + z * h
        logits = {}
        for head, (W, b) in self.heads.items():
            logits[head] = h_new @ W.T + b
        return logits, h_new

    def act_batch(self, obs: np.ndarray, masks: dict[str, np.ndarray], h: np.ndarray,
                  comm: bool = True, deterministic: bool = True, rng: np.random.Generator | None = None):
        """obs (B,K,D); masks head -> (B,K,n) bool; h (B,K,H)."""
        B, K, D = obs.shape
        logits, h_new = self._step(obs.reshape(B * K, D), h.reshape(B * K, self.gru_hidden))
        use_msg = bool(comm and self.comm_enabled)
        actions: dict[str, np.ndarray] = {}
        logp = np.zeros(B * K)
        ent = np.zeros(B * K)
        for head in ("move", "interact", "target", "msg"):
            lg = logits[head]
            mk = masks[head].reshape(B * K, -1).astype(bool)
            if head == "msg" and not use_msg:
                actions[head] = np.zeros(B * K, dtype=np.int64)
                continue
            lp, probs = _softmax_masked(lg, mk)
            if deterministic:
                act = np.argmax(lp, axis=-1)
            else:
                if rng is None:
                    rng = np.random.default_rng()
                # sample per row from masked distribution
                act = np.empty(B * K, dtype=np.int64)
                for row in range(B * K):
                    p = probs[row]
                    s = p.sum()
                    act[row] = int(rng.choice(p.size, p=p / max(s, 1e-30)))
            logp += lp[np.arange(B * K), act]
            ent += -(probs * np.where(probs > 0, lp, 0.0)).sum(axis=-1)
            actions[head] = act.reshape(B, K)
        return actions, logp.reshape(B, K), ent.reshape(B, K), h_new.reshape(B, K, self.gru_hidden)


class NumpyPolicy:
    """Team policy wrapper around NumpyActor for evaluation / Webots."""

    def __init__(self, path: str | Path, role: str | None = None, comm: bool = True,
                 deterministic: bool = True, seed: int = 0):
        self.actor = NumpyActor(path)
        if role is None:
            role = self.actor.team
        if role not in S.TEAMS:
            raise ValueError(f"role required for {path}")
        self.role = role
        self.team = role
        self.comm = bool(comm)
        self.deterministic = bool(deterministic)
        self.rng = np.random.default_rng(seed)
        self.batch = 0
        self.h = np.zeros((0, 5, self.actor.gru_hidden), dtype=np.float64)
        self.name = self.actor.label

    def reset(self, batch: int | None = None) -> None:
        if batch is not None:
            self.batch = int(batch)
        self.h = self.actor.init_hidden(max(1, self.batch), 5)

    def ensure_batch(self, batch: int) -> None:
        if self.h.shape[0] != batch:
            self.batch = batch
            self.h = self.actor.init_hidden(batch, 5)

    def reset_env(self, env_idx: int, n_envs: int) -> None:
        self.ensure_batch(n_envs)
        self.h[env_idx] = 0.0

    def act_cores(self, cores: list[Any], indices: list[int] | None = None) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Act for a list of cores.  ``indices`` are this policy's env slots
        (used when only a subset of a batch is still active)."""
        B = len(cores)
        if B == 0:
            return []
        if indices is None:
            indices = list(range(B))
        need = max(indices) + 1
        if self.h.shape[0] < need:
            self.h = self.actor.init_hidden(need, 5)
        bs = S.N_HIDERS
        base = TEAM_SLOT[self.role]
        obs = np.zeros((B, 5, S.OBS_DIM), dtype=np.float32)
        mk = {h: np.zeros((B, 5, n), dtype=np.uint8) for h, n in (
            ("move", S.NUM_MOVE_ACTIONS), ("interact", S.NUM_INTERACT_ACTIONS),
            ("target", S.NUM_TARGET_ACTIONS), ("msg", S.NUM_MSG_TOKENS))}
        for b, core in enumerate(cores):
            for k in range(5):
                i = base + k
                o, mm, mi, mt, mg, _can = core.build_obs_masks(i)
                obs[b, k] = o
                mk["move"][b, k] = mm
                mk["interact"][b, k] = mi
                mk["target"][b, k] = mt
                mk["msg"][b, k] = mg
        h_in = np.ascontiguousarray(self.h[indices])
        acts, _lp, _ent, h_out = self.actor.act_batch(
            obs, {k: v.astype(bool) for k, v in mk.items()}, h_in,
            comm=self.comm, deterministic=self.deterministic, rng=self.rng)
        self.h[indices] = h_out
        out = []
        for b in range(B):
            move = np.zeros(S.N_AGENTS, dtype=np.int64)
            inter = np.zeros(S.N_AGENTS, dtype=np.int64)
            targ = np.zeros(S.N_AGENTS, dtype=np.int64)
            msg = np.zeros(S.N_AGENTS, dtype=np.int64)
            for k in range(5):
                i = base + k
                move[i] = acts["move"][b, k]
                inter[i] = acts["interact"][b, k]
                targ[i] = acts["target"][b, k]
                msg[i] = acts["msg"][b, k] if (self.comm and self.actor.comm_enabled) else 0
            out.append((move, inter, targ, msg))
        return out


def random_action(core: Any, i: int, rng: np.random.Generator, msg_prob: float = 0.0) -> tuple[int, int, int, int]:
    if not core.alive[i]:
        return 0, 0, 0, 0
    if i >= S.N_HIDERS and core.step_idx < S.PREP_STEPS:
        return 0, 0, 0, 0
    _o, mm, mi, mt, _mg, _can = core.build_obs_masks(i)
    move = int(rng.choice(int(mm.sum())))
    # convert compressed choice back to actual index
    move = int(np.flatnonzero(mm)[move])
    inter_choices = np.flatnonzero(mi)
    inter = int(rng.choice(inter_choices))
    # bias against permanent jumping/fidgeting? pure random stays uniform.
    targ = 0
    if inter in (S.INTERACT_GRAB, S.INTERACT_PUSH, S.INTERACT_MORTIFY) and mt.sum() > 1:
        tc = np.flatnonzero(mt)
        targ = int(rng.choice(tc))
    msg = int(rng.integers(1, S.NUM_MSG_TOKENS)) if rng.random() < msg_prob else 0
    return move, inter, targ, msg


def random_actions(core: Any, rng: np.random.Generator, msg_prob: float = 0.0):
    m = np.zeros(S.N_AGENTS, dtype=np.int64)
    it = np.zeros(S.N_AGENTS, dtype=np.int64)
    ta = np.zeros(S.N_AGENTS, dtype=np.int64)
    ms = np.zeros(S.N_AGENTS, dtype=np.int64)
    for i in range(S.N_AGENTS):
        m[i], it[i], ta[i], ms[i] = random_action(core, i, rng, msg_prob)
    return m, it, ta, ms


def load_policy(identifier: str, role: str | None = None, comm: bool = True, deterministic: bool = True,
                seed: int = 0):
    """Load an exported actor .npz; returns a NumpyPolicy."""
    path = Path(identifier)
    if not path.is_absolute():
        # relative to current working directory, then project root
        if not path.exists():
            root = Path(__file__).resolve().parents[2]
            cand = root / identifier
            if cand.exists():
                path = cand
    if not path.exists():
        raise FileNotFoundError(f"policy file not found: {identifier}")
    return NumpyPolicy(path, role=role, comm=comm, deterministic=deterministic, seed=seed)
