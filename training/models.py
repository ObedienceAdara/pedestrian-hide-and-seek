"""Torch GRU actor and centralized critic for MAPPO.

Actor (one shared network per team, weights shared across the team's 5 slots):
    obs(244) -> Linear(192) -> tanh -> GRU(128) -> 4 linear heads
    move(9), interact(7), target(7), msg(6)
The exported ``.npz`` format is executed bit-for-bit by
``arena_common.policy_runtime.NumpyActor`` (Webots supervisor + evaluations).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LIB_DIR = PROJECT_ROOT / "lib"
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

from arena_common import spec as S  # noqa: E402

CLIP_OBS = 5.0
HEADS = ("move", "interact", "target", "msg")
HEAD_SIZES = {
    "move": S.NUM_MOVE_ACTIONS,
    "interact": S.NUM_INTERACT_ACTIONS,
    "target": S.NUM_TARGET_ACTIONS,
    "msg": S.NUM_MSG_TOKENS,
}
torch.set_num_threads(max(1, min(4, torch.get_num_threads())))


def _masked_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.bool()
    any_valid = mask.any(dim=-1, keepdim=True)
    # Fallback to option 0 if a mask row is empty.
    first = torch.zeros_like(mask)
    first[..., 0] = True
    mask = torch.where(any_valid, mask, first)
    return logits.masked_fill(~mask, -1e9)


def masked_categorical_stats(logits: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (log_probs_full, entropy) for masked categorical rows."""
    ml = _masked_logits(logits, mask)
    logp = torch.log_softmax(ml, dim=-1)
    probs = torch.exp(logp)
    ent = -(probs * logp).sum(dim=-1)
    return logp, ent


class ActorNet(nn.Module):
    def __init__(self, obs_dim: int = S.OBS_DIM, hidden: int = 192, gru_hidden: int = 128, comm_head: bool = True):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.hidden = int(hidden)
        self.gru_hidden = int(gru_hidden)
        self.comm_head = bool(comm_head)
        self.encoder = nn.Linear(self.obs_dim, self.hidden)
        self.gru = nn.GRU(self.hidden, self.gru_hidden, batch_first=False)
        self.move_head = nn.Linear(self.gru_hidden, HEAD_SIZES["move"])
        self.interact_head = nn.Linear(self.gru_hidden, HEAD_SIZES["interact"])
        self.target_head = nn.Linear(self.gru_hidden, HEAD_SIZES["target"])
        self.msg_head = nn.Linear(self.gru_hidden, HEAD_SIZES["msg"])

    def _heads(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "move": self.move_head(x),
            "interact": self.interact_head(x),
            "target": self.target_head(x),
            "msg": self.msg_head(x),
        }

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        x = torch.clamp(obs, -CLIP_OBS, CLIP_OBS)
        return torch.tanh(self.encoder(x))

    def forward_seq(self, obs_seq: torch.Tensor, h0: torch.Tensor | None = None):
        """obs_seq: (T, B, D) -> logits dict each (T, B, n), h_last (1, B, H)."""
        T, B, D = obs_seq.shape
        feat = self.encode(obs_seq.reshape(T * B, D)).reshape(T, B, self.hidden)
        out, h_last = self.gru(feat, h0)
        logits = self._heads(out)
        return logits, h_last

    def forward_step(self, obs: torch.Tensor, h: torch.Tensor):
        """obs: (B, D); h: (B, H) -> logits dict each (B, n), h_new (B, H)."""
        feat = self.encode(obs)                       # (B, hidden)
        out, h_new = self.gru(feat.unsqueeze(0), h.unsqueeze(0).contiguous())
        logits = self._heads(out.squeeze(0))
        return logits, h_new.squeeze(0)

    def act_step(self, obs: torch.Tensor, masks: dict[str, torch.Tensor], h: torch.Tensor,
                 comm: bool = True, deterministic: bool = False):
        """obs (B,K,D), masks head -> (B,K,n) bool, h (B,K,H)."""
        B, K, D = obs.shape
        logits, h_new = self.forward_step(obs.reshape(B * K, D), h.reshape(B * K, self.gru_hidden))
        actions: dict[str, torch.Tensor] = {}
        logp = torch.zeros(B * K, device=obs.device)
        ent = torch.zeros(B * K, device=obs.device)
        for head in HEADS:
            lg = logits[head]
            mk = masks[head].reshape(B * K, -1)
            if head == "msg" and not comm:
                act = torch.zeros(B * K, dtype=torch.long, device=obs.device)
                actions[head] = act.reshape(B, K)
                continue
            lp_full, e = masked_categorical_stats(lg, mk)
            if deterministic:
                ml = _masked_logits(lg, mk)
                act = torch.argmax(ml, dim=-1)
            else:
                ml = _masked_logits(lg, mk)
                act = Categorical(logits=ml).sample()
            logp = logp + lp_full.gather(-1, act.unsqueeze(-1)).squeeze(-1)
            ent = ent + e
            actions[head] = act.reshape(B, K)
        return actions, logp.reshape(B, K), ent.reshape(B, K), h_new.reshape(B, K, self.gru_hidden)

    def evaluate_seq(self, obs_seq: torch.Tensor, h0: torch.Tensor, actions: dict[str, torch.Tensor],
                     masks: dict[str, torch.Tensor], comm: bool = True):
        """obs_seq (T,B,K,D), h0 (B,K,H), actions/masks (T,B,K[,n])."""
        T, B, K, D = obs_seq.shape
        obs_flat = obs_seq.reshape(T, B * K, D)
        h0_flat = h0.reshape(B * K, self.gru_hidden)
        logits, _ = self.forward_seq(obs_flat, h0_flat.unsqueeze(0))   # h0 (B*K,H) -> (1,B*K,H)
        logp = torch.zeros(T, B * K, device=obs_seq.device)
        ent = torch.zeros(T, B * K, device=obs_seq.device)
        for head in HEADS:
            if head == "msg" and not comm:
                continue
            lg = logits[head]
            mk = masks[head].reshape(T * B * K, -1)
            lp_full, e = masked_categorical_stats(lg.reshape(T * B * K, -1), mk)
            act = actions[head].reshape(T * B * K)
            logp = logp + lp_full.gather(-1, act.unsqueeze(-1)).squeeze(-1).reshape(T, B * K)
            ent = ent + e.reshape(T, B * K)
        return logp.reshape(T, B, K), ent.reshape(T, B, K)


class CriticNet(nn.Module):
    def __init__(self, in_dim: int = S.GS_DIM + 2 * S.OBS_DIM, hidden: int = 256):
        super().__init__()
        self.in_dim = int(in_dim)
        self.fc1 = nn.Linear(self.in_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.clamp(x, -CLIP_OBS, CLIP_OBS)
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        return self.fc3(x).squeeze(-1)


def team_central(obs_all: np.ndarray, gs: np.ndarray, team: str) -> np.ndarray:
    """Central features: [gs, mean own-team obs, mean opponent obs].

    obs_all: (..., 10, OBS_DIM), gs: (..., GS_DIM).  The mean is always over
    the 5 team slots (inactive slots are zero observations).
    """
    if team == "hider":
        own = obs_all[..., 0:5, :].mean(axis=-2)
        opp = obs_all[..., 5:10, :].mean(axis=-2)
    else:
        own = obs_all[..., 5:10, :].mean(axis=-2)
        opp = obs_all[..., 0:5, :].mean(axis=-2)
    return np.concatenate([gs, own, opp], axis=-1).astype(np.float32)


class TeamPolicy(nn.Module):
    def __init__(self, team: str, comm_head: bool = True, hidden: int = 192, gru_hidden: int = 128,
                 critic_hidden: int = 256):
        super().__init__()
        if team not in S.TEAMS:
            raise ValueError(team)
        self.team = team
        self.comm_head = bool(comm_head)
        self.actor = ActorNet(comm_head=comm_head, hidden=hidden, gru_hidden=gru_hidden)
        self.critic = CriticNet(hidden=critic_hidden)


# ------------------------------------------------------------------ export
def export_actor_npz(actor: ActorNet, path: str | Path, team: str | None = None,
                     comm_enabled: bool = True, label: str | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {
        "format": np.array("gru_v1"),
        "obs_dim": np.array(actor.obs_dim, dtype=np.int64),
        "hidden": np.array(actor.hidden, dtype=np.int64),
        "gru_hidden": np.array(actor.gru_hidden, dtype=np.int64),
        "enc_W": actor.encoder.weight.detach().cpu().numpy().astype(np.float64),
        "enc_b": actor.encoder.bias.detach().cpu().numpy().astype(np.float64),
        "gru_W_ih": actor.gru.weight_ih_l0.detach().cpu().numpy().astype(np.float64),
        "gru_W_hh": actor.gru.weight_hh_l0.detach().cpu().numpy().astype(np.float64),
        "gru_b_ih": actor.gru.bias_ih_l0.detach().cpu().numpy().astype(np.float64),
        "gru_b_hh": actor.gru.bias_hh_l0.detach().cpu().numpy().astype(np.float64),
    }
    for head in ("move", "interact", "target"):
        layer: nn.Linear = getattr(actor, f"{head}_head")
        data[f"{head}_W"] = layer.weight.detach().cpu().numpy().astype(np.float64)
        data[f"{head}_b"] = layer.bias.detach().cpu().numpy().astype(np.float64)
    if comm_enabled and actor.comm_head:
        data["msg_W"] = actor.msg_head.weight.detach().cpu().numpy().astype(np.float64)
        data["msg_b"] = actor.msg_head.bias.detach().cpu().numpy().astype(np.float64)
    else:
        data["msg_W"] = np.zeros_like(actor.msg_head.weight.detach().cpu().numpy(), dtype=np.float64)
        b = np.full(HEAD_SIZES["msg"], -10.0, dtype=np.float64)
        b[0] = 10.0
        data["msg_b"] = b
    if team is not None:
        data["team"] = np.array(str(team))
    data["comm_enabled"] = np.array(bool(comm_enabled))
    if label is not None:
        data["label"] = np.array(str(label))
    np.savez(path, **data)
    return path


def load_actor_into_npz(actor: ActorNet, path: str | Path) -> None:
    """Initialise a torch actor from an exported actor .npz."""
    with np.load(path, allow_pickle=False) as z:
        data = {k: np.array(z[k]) for k in z.files}
    with torch.no_grad():
        actor.encoder.weight.copy_(torch.from_numpy(data["enc_W"]))
        actor.encoder.bias.copy_(torch.from_numpy(data["enc_b"]))
        actor.gru.weight_ih_l0.copy_(torch.from_numpy(data["gru_W_ih"]))
        actor.gru.weight_hh_l0.copy_(torch.from_numpy(data["gru_W_hh"]))
        actor.gru.bias_ih_l0.copy_(torch.from_numpy(data["gru_b_ih"]))
        actor.gru.bias_hh_l0.copy_(torch.from_numpy(data["gru_b_hh"]))
        for head in ("move", "interact", "target", "msg"):
            layer = getattr(actor, f"{head}_head")
            layer.weight.copy_(torch.from_numpy(data[f"{head}_W"]))
            layer.bias.copy_(torch.from_numpy(data[f"{head}_b"]))
