"""MAPPO self-play / league / scripted-opponent training for the pedestrian arena.

Each team (hider slots 0..4, seeker slots 5..9) is a *separate training
stream*: its own shared GRU actor, its own centralized team critic, its own
rollout buffer, own optimizers, checkpoints and exports.  Rollouts are always
full 320-step (80 s) episodes in the batched fast environment; after each
rollout both learning teams run PPO on their own team reward with team-level
GAE (centralised critic on ``[global_state, mean own obs, mean opp obs]``).

Team modes (``--hider-mode`` / ``--seeker-mode``):
    learn     train this team's actor + critic with PPO
    scripted  this team is controlled by the scripted heuristic baseline
    frozen    this team acts with a frozen snapshot of its initial actor
    pool      this team samples an actor per episode from --pool-<team> DIR

Curriculum example (separate command per stage, each resumes the previous
stage's exports as initialisation)::

    # stage 1: seeker learns against scripted hiders; hider learns vs scripted seekers
    python training/train_mappo.py --run-name c1_seeker --seeker-mode learn --hider-mode scripted \
        --init-seeker data/policies/bc_seeker.npz --iters 10
    python training/train_mappo.py --run-name c1_hider --hider-mode learn --seeker-mode scripted \
        --init-hider data/policies/bc_hider.npz --iters 10
    # stage 2: league / self-play from those exports
    python training/train_mappo.py --run-name mappo_selfplay \
        --init-hider data/train/c1_hider/exports/final_hider.npz \
        --init-seeker data/train/c1_seeker/exports/final_seeker.npz --iters 20

Outputs under ``data/train/<run-name>/``:
    run_config.json, log.csv, log_hider.csv, log_seeker.csv, eval.csv,
    checkpoints/iter_XXX_{hider,seeker}.pt and final_{team}.pt (torch),
    exports/iter_XXX_{hider,seeker}.npz and final_{team}.npz (NumPy runtime).
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "lib", ROOT / "training", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from arena_common import spec as S  # noqa: E402
from arena_common.core import ArenaCore  # noqa: E402
from arena_common.policy_runtime import NumpyPolicy  # noqa: E402
from arena_common.scripted import ScriptedPolicy  # noqa: E402
from training.fast_env import HEADS, HEAD_SIZES, TEAM_BASE, VecEnv  # noqa: E402
from training.models import (ActorNet, CriticNet, TeamPolicy, export_actor_npz,  # noqa: E402
                             load_actor_into_npz, team_central)
from training.evaluate import evaluate_chunked, summarize  # noqa: E402

TEAM_IDX = {"hider": 0, "seeker": 1}
gen = torch.Generator()
SLOTS = {"hider": slice(0, 5), "seeker": slice(S.N_HIDERS, S.N_HIDERS + 5)}
CENTRAL_DIM = S.GS_DIM + 2 * S.OBS_DIM


# ---------------------------------------------------------------------------
# Rollout buffer (both teams share the raw env transition store; each team's
# PPO update reads only its own slice, its own rewards and its own GAE)
# ---------------------------------------------------------------------------
class RolloutBuffer:
    def __init__(self, T: int, B: int):
        self.T, self.B = int(T), int(B)
        N, D, G = S.N_AGENTS, S.OBS_DIM, S.GS_DIM
        self.obs = np.zeros((T + 1, B, N, D), dtype=np.float32)
        self.gs = np.zeros((T + 1, B, G), dtype=np.float32)
        self.masks = {h: np.zeros((T + 1, B, N, n), dtype=np.uint8) for h, n in HEAD_SIZES.items()}
        self.act = {h: np.zeros((T, B, N), dtype=np.int64) for h in HEADS}
        self.logp = np.zeros((T, B, N), dtype=np.float32)
        self.can = np.zeros((T, B, N), dtype=bool)
        self.can_after = np.zeros((T, B, N), dtype=bool)
        self.reward = np.zeros((T, B, 2), dtype=np.float32)
        self.done = np.zeros((T, B), dtype=bool)


class PoolRunner:
    """Per-env assignment over a pool of exported .npz actors (league opponents)."""

    def __init__(self, team: str, pool_dir: str | Path, comm: bool, seed: int):
        self.team = team
        self.base = TEAM_BASE[team]
        self.files = sorted(Path(pool_dir).glob("*.npz"))
        if not self.files:
            raise FileNotFoundError(f"no .npz actors in pool dir {pool_dir}")
        self.policies = [NumpyPolicy(f, role=team, comm=comm, deterministic=False, seed=seed + 17 * k)
                         for k, f in enumerate(self.files)]
        self.rng = np.random.default_rng(seed)
        self.assign = np.zeros(0, dtype=np.int64)
        self.B = 0

    def reset_batch(self, B: int) -> None:
        self.B = B
        self.assign = self.rng.integers(0, len(self.policies), size=B).astype(np.int64)
        for pol in self.policies:
            pol.reset(B)

    def reset_env(self, b: int) -> None:
        self.assign[b] = int(self.rng.integers(0, len(self.policies)))
        for pol in self.policies:
            pol.h[b] = 0.0

    def act(self, obs_all: np.ndarray, masks_all: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        B = obs_all.shape[0]
        acts = {h: np.zeros((B, 5), dtype=np.int64) for h in HEADS}
        a = self.base
        for pi, pol in enumerate(self.policies):
            idxs = np.flatnonzero(self.assign == pi)
            if idxs.size == 0:
                continue
            o = np.ascontiguousarray(obs_all[idxs, a:a + 5, :])
            mk = {h: np.ascontiguousarray(masks_all[h][idxs, a:a + 5, :]).astype(bool) for h in HEADS}
            out, _lp, _ent, h_out = pol.actor.act_batch(o, mk, pol.h[idxs], comm=pol.comm,
                                                         deterministic=False, rng=self.rng)
            pol.h[idxs] = h_out
            for h in HEADS:
                acts[h][idxs] = out[h]
        return acts


# ---------------------------------------------------------------------------
# Rollout collection
# ---------------------------------------------------------------------------
def collect_rollout(env: VecEnv, actors: dict[str, ActorNet], modes: dict[str, str],
                    pools: dict[str, PoolRunner], buf: RolloutBuffer, comm: bool):
    """Collect one full rollout of T control steps; returns completed episodes."""
    T, B = buf.T, buf.B
    cur = env.current()
    torch_teams = [t for t in S.TEAMS if modes[t] in ("learn", "frozen")]
    h_state = {t: torch.zeros(B, 5, actors[t].gru_hidden) for t in torch_teams}
    scripted = {t: [ScriptedPolicy(t) for _ in range(B)] for t in S.TEAMS if modes[t] == "scripted"}
    pool_pols = {t: pools[t] for t in S.TEAMS if modes[t] == "pool"}
    completed: list[dict[str, Any]] = []

    for t in range(T):
        buf.obs[t] = cur["obs_all"]
        buf.gs[t] = cur["gs"]
        for h in HEADS:
            buf.masks[h][t] = cur["masks_all"][h]
        obs_all = cur["obs_all"]
        masks_all = cur["masks_all"]
        can_all = cur["can_all"] > 0.5
        full = {h: np.zeros((B, S.N_AGENTS), dtype=np.int64) for h in HEADS}
        with torch.no_grad():
            for team in S.TEAMS:
                a = TEAM_BASE[team]
                b = a + 5
                mode = modes[team]
                buf.can[t, :, a:b] = can_all[:, a:b]
                if mode in ("learn", "frozen"):
                    o = torch.from_numpy(np.ascontiguousarray(obs_all[:, a:b, :]))
                    mk = {h: torch.from_numpy(np.ascontiguousarray(masks_all[h][:, a:b, :]).astype(bool)) for h in HEADS}
                    acts, lp, _ent, h_new = actors[team].act_step(o, mk, h_state[team], comm=comm, deterministic=False)
                    h_state[team] = h_new
                    for h in HEADS:
                        full[h][:, a:b] = acts[h].numpy()
                    buf.logp[t, :, a:b] = lp.numpy()
                elif mode == "scripted":
                    for e in range(B):
                        hm, hi, ht, hg = scripted[team][e].act(env.cores[e])
                        full["move"][e, a:b] = hm[a:b]
                        full["interact"][e, a:b] = hi[a:b]
                        full["target"][e, a:b] = ht[a:b]
                        full["msg"][e, a:b] = hg[a:b]
                elif mode == "pool":
                    acts = pool_pols[team].act(obs_all, masks_all)
                    for h in HEADS:
                        full[h][:, a:b] = acts[h]
                else:
                    raise ValueError(mode)
        for h in HEADS:
            buf.act[h][t] = full[h]
        cur, rewards, dones, infos = env.step(full["move"], full["interact"], full["target"], full["msg"])
        buf.reward[t, :, 0] = rewards["hider"]
        buf.reward[t, :, 1] = rewards["seeker"]
        buf.done[t] = dones
        buf.can_after[t] = cur["can_all"] > 0.5
        if dones.any():
            didx = np.flatnonzero(dones)
            for team in torch_teams:
                h_state[team][didx] = 0.0
            for e in didx:
                for team in scripted:
                    scripted[team][int(e)] = ScriptedPolicy(team)
                for team in pool_pols:
                    pool_pols[team].reset_env(int(e))
                inf = infos[int(e)]
                if inf:
                    rec = dict(inf.get("episode", {}))
                    rec.update({"seed": inf.get("seed"), "team_sizes": list(inf.get("team_sizes", (0, 0))),
                                "steps": inf.get("steps", T), "env": int(e)})
                    completed.append(rec)
    buf.obs[T] = cur["obs_all"]
    buf.gs[T] = cur["gs"]
    for h in HEADS:
        buf.masks[h][T] = cur["masks_all"][h]
    return completed


# ---------------------------------------------------------------------------
# Values / GAE / PPO
# ---------------------------------------------------------------------------
@torch.no_grad()
def team_values(critic: CriticNet, buf: RolloutBuffer, team: str, chunk: int = 4096) -> np.ndarray:
    T1, B = buf.T + 1, buf.B
    obs_all = buf.obs.reshape(T1 * B, S.N_AGENTS, S.OBS_DIM)
    gs_all = buf.gs.reshape(T1 * B, S.GS_DIM)
    feats = torch.from_numpy(team_central(obs_all, gs_all, team))
    vals = []
    for s in range(0, feats.shape[0], chunk):
        vals.append(critic(feats[s:s + chunk]).numpy())
    return np.concatenate(vals).reshape(T1, B).astype(np.float32)


def compute_team_gae(buf: RolloutBuffer, values: np.ndarray, team: str, gamma: float, lam: float):
    """Team-level GAE on the shared team reward.  Steps where no agent of the
    team can act (e.g. seeker during the 12 s prep phase) are skipped and do
    not leak into neighbouring steps."""
    T, B = buf.T, buf.B
    sl = SLOTS[team]
    alive = buf.can[:, :, sl].any(axis=-1)                  # (T,B)
    alive_after = buf.can_after[:, :, sl].any(axis=-1) & (~buf.done)
    rew = buf.reward[:, :, TEAM_IDX[team]].astype(np.float64)
    cont = alive_after.astype(np.float64)
    adv = np.zeros((T, B), dtype=np.float64)
    last = np.zeros(B, dtype=np.float64)
    for t in reversed(range(T)):
        delta = np.where(alive[t], rew[t] - values[t].astype(np.float64) + gamma * cont[t] * values[t + 1].astype(np.float64), 0.0)
        last = delta + gamma * lam * cont[t] * last
        adv[t] = last
    ret = adv + values[:T].astype(np.float64)
    return adv.astype(np.float32), ret.astype(np.float32), alive


def ppo_update(actor: ActorNet, critic: CriticNet, opt_actor, opt_critic, buf: RolloutBuffer,
               adv: np.ndarray, ret: np.ndarray, alive: np.ndarray, team: str, args) -> dict[str, float]:
    """PPO update for one team's stream.  Actor minibatches are over whole env
    sequences (each running its GRU over the full T steps) so the recurrent
    hidden state is always consistent with the rollout."""
    T, B = buf.T, buf.B
    sl = SLOTS[team]
    valid = buf.can[:, :, sl]                               # (T,B,5) bool
    if not valid.any():
        return {"actor_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0,
                "clip_frac": 0.0, "samples": 0, "epochs_run": 0}
    # Normalised advantage, broadcast over the 5 slots of the team.
    a = adv.astype(np.float64)
    am = alive
    mean = a[am].mean() if am.any() else 0.0
    std = a[am].std() if am.any() else 1.0
    adv_n = ((a - mean) / (std + 1e-8)).astype(np.float32)
    adv_v = torch.from_numpy(np.ascontiguousarray(adv_n))[:, :, None]           # (T,B,1)

    # Critic features for the whole batch (computed once).
    obs_all = buf.obs[:T].reshape(T * B, S.N_AGENTS, S.OBS_DIM)
    gs_all = buf.gs[:T].reshape(T * B, S.GS_DIM)
    feat_t = torch.from_numpy(np.ascontiguousarray(team_central(obs_all, gs_all, team)))
    ret_t = torch.from_numpy(np.ascontiguousarray(ret.reshape(T * B).astype(np.float32)))
    alive_t = torch.from_numpy(np.ascontiguousarray(alive.reshape(T * B).astype(np.float32)))
    alive_sum = max(1.0, float(alive_t.sum().item()))

    stats = {"actor_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0,
             "clip_frac": 0.0, "samples": int(valid.sum()), "epochs_run": 0}
    n_act = 0
    for _ep in range(int(args.epochs)):
        # ---- critic ----
        vpred = critic(feat_t)
        vloss = (((vpred - ret_t) ** 2) * alive_t).sum() / alive_sum
        opt_critic.zero_grad()
        vloss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), args.max_grad_norm)
        opt_critic.step()
        stats["value_loss"] += float(vloss.detach().item())

        # ---- actor over sequence minibatches of envs ----
        perm = torch.randperm(B, generator=gen).numpy()
        kl_this = []
        for s0 in range(0, B, int(args.minibatch_envs)):
            bi = perm[s0:s0 + int(args.minibatch_envs)]
            nb = len(bi)
            obs_seq = torch.from_numpy(np.ascontiguousarray(buf.obs[:T, bi][:, :, sl.start:sl.stop, :]))
            masks_seq = {h: torch.from_numpy(np.ascontiguousarray(buf.masks[h][:T, bi][:, :, sl.start:sl.stop, :]).astype(bool))
                         for h in HEADS}
            acts_seq = {h: torch.from_numpy(np.ascontiguousarray(buf.act[h][:T, bi][:, :, sl.start:sl.stop])) for h in HEADS}
            h0 = torch.zeros(nb, 5, actor.gru_hidden)
            new_logp, ent = actor.evaluate_seq(obs_seq, h0, acts_seq, masks_seq, comm=args.comm)
            old_logp = torch.from_numpy(np.ascontiguousarray(buf.logp[:T, bi][:, :, sl.start:sl.stop]))
            vmask = torch.from_numpy(np.ascontiguousarray(valid[:, bi]))            # (T,nb,5)
            vsum = vmask.float().sum().clamp(min=1.0)
            log_ratio = new_logp - old_logp
            ratio = torch.exp(log_ratio)
            g = adv_v[:, bi, :]                                                     # (T,nb,1)
            s1 = ratio * g
            s2 = torch.clamp(ratio, 1.0 - args.clip, 1.0 + args.clip) * g
            pg = -(torch.minimum(s1, s2) * vmask).sum() / vsum
            en = (ent * vmask).sum() / vsum
            loss = pg - args.ent_coef * en
            opt_actor.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), args.max_grad_norm)
            opt_actor.step()
            with torch.no_grad():
                kl = float((((ratio - 1.0) - log_ratio) * vmask).sum() / vsum)
                cf = float((((ratio - 1.0).abs() > args.clip) & vmask).sum() / vsum)
            stats["actor_loss"] += float(loss.detach().item())
            stats["entropy"] += float(en.detach().item())
            stats["approx_kl"] += kl
            stats["clip_frac"] += cf
            kl_this.append(kl)
            n_act += 1
        stats["epochs_run"] += 1
        if args.target_kl > 0 and kl_this and float(np.mean(kl_this)) > args.target_kl:
            break
    if n_act > 0:
        for k in ("actor_loss", "entropy", "approx_kl", "clip_frac"):
            stats[k] /= n_act
    stats["value_loss"] /= max(1, stats["epochs_run"])
    return stats


# ---------------------------------------------------------------------------
# Checkpointing / evaluation
# ---------------------------------------------------------------------------
def save_team_checkpoint(path: Path, team: str, it: int, actor: ActorNet, critic: CriticNet,
                         opt_actor, opt_critic, args) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format": "ped_mappo_v1", "team": team, "iter": int(it),
        "actor": actor.state_dict(), "critic": critic.state_dict(),
        "opt_actor": opt_actor.state_dict(), "opt_critic": opt_critic.state_dict(),
        "actor_cfg": {"obs_dim": actor.obs_dim, "hidden": actor.hidden, "gru_hidden": actor.gru_hidden,
                      "comm_head": actor.comm_head},
        "critic_cfg": {"in_dim": critic.in_dim},
        "args": {k: v for k, v in vars(args).items() if isinstance(v, (int, float, str, bool))},
    }, path)


def load_team_checkpoint(path: Path, team: str, actor: ActorNet, critic: CriticNet, opt_actor, opt_critic) -> int:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("team") != team:
        raise ValueError(f"checkpoint {path} is for team {ck.get('team')}, not {team}")
    actor.load_state_dict(ck["actor"])
    critic.load_state_dict(ck["critic"])
    opt_actor.load_state_dict(ck["opt_actor"])
    opt_critic.load_state_dict(ck["opt_critic"])
    return int(ck.get("iter", 0))


def quick_evaluate(run_dir: Path, it: int, ids: dict[str, str], args) -> dict[str, float]:
    out: dict[str, float] = {}
    jobs = [
        ("hider_vs_scripted", ids["hider"], "scripted"),
        ("seeker_vs_scripted", "scripted", ids["seeker"]),
        ("self_play", ids["hider"], ids["seeker"]),
    ]
    for name, hid, sid in jobs:
        try:
            rows = evaluate_chunked(hid, sid, n_episodes=args.eval_episodes, seed_base=5000 + it,
                                    team_sizes=(5, 5), comm=args.comm, deterministic=True,
                                    batch=min(args.eval_episodes, 4))
            sm = summarize(rows)
            if name == "self_play":
                out["selfplay_hider_win"] = sm["hider_win_rate"]
                out["selfplay_captures"] = sm["mean_captures"]
                out["selfplay_hider_ret"] = sm["mean_hider_return"]
            elif name == "hider_vs_scripted":
                out["hider_vs_scripted_win"] = sm["hider_win_rate"]
                out["hider_vs_scripted_ret"] = sm["mean_hider_return"]
            else:
                out["seeker_vs_scripted_win"] = sm["seeker_win_rate"]
                out["seeker_vs_scripted_ret"] = sm["mean_seeker_return"]
        except Exception as exc:  # keep training alive if an eval fails
            print(f"[train] eval {name} failed: {type(exc).__name__}: {exc}", flush=True)
    return out


def parse_team_pool(spec: str) -> list[tuple[int, int]]:
    spec = spec.strip()
    if not spec or spec == "random":
        return [(5, 5), (4, 4), (3, 3)]
    out = []
    for part in spec.split(";"):
        part = part.strip()
        if not part:
            continue
        a, b = part.split(",")
        out.append((int(a), int(b)))
    return out or [(5, 5)]


# ---------------------------------------------------------------------------
# Args / main
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", default="mappo_selfplay")
    ap.add_argument("--out-root", default="data/train")
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--team-sizes", default="5,5;4,4;3,3", help='"random" or pool "nh,ns;..." cycled across new episodes')
    ap.add_argument("--no-comm", dest="comm", action="store_false", default=True,
                    help="ablate radio: messages are masked and dropped")
    ap.add_argument("--hider-mode", choices=["learn", "scripted", "frozen", "pool"], default="learn")
    ap.add_argument("--seeker-mode", choices=["learn", "scripted", "frozen", "pool"], default="learn")
    ap.add_argument("--pool-hider", default="", help="directory of .npz actors for --hider-mode pool")
    ap.add_argument("--pool-seeker", default="", help="directory of .npz actors for --seeker-mode pool")
    ap.add_argument("--init-hider", default="", help=".npz or .pt actor/critic checkpoint warm start")
    ap.add_argument("--init-seeker", default="")
    ap.add_argument("--resume", default="", help="run directory to resume (loads checkpoints/final_<team>.pt or latest iter)")
    ap.add_argument("--lr-actor", type=float, default=3e-4)
    ap.add_argument("--lr-critic", type=float, default=1e-3)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch-envs", type=int, default=8,
                    help="actor minibatch = this many full episode sequences")
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--target-kl", type=float, default=0.03, help="stop actor epochs early above this KL (0 disables)")
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--hidden", type=int, default=192)
    ap.add_argument("--gru", type=int, default=128)
    ap.add_argument("--critic-hidden", type=int, default=256)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--eval-episodes", type=int, default=4)
    ap.add_argument("--save-every", type=int, default=5)
    ap.add_argument("--randomize", dest="randomize", action="store_true", default=True)
    return ap


def _init_team(team: str, policy: TeamPolicy, init: str, args, log_prefix: str) -> None:
    if not init:
        return
    p = Path(init)
    if not p.is_absolute():
        p = ROOT / init
    if p.suffix == ".pt":
        ck = torch.load(p, map_location="cpu", weights_only=False)
        policy.actor.load_state_dict(ck["actor"])
        if "critic" in ck:
            try:
                policy.critic.load_state_dict(ck["critic"])
            except Exception:
                pass
        print(f"[train] {log_prefix} {team} initialised from checkpoint {p.name}", flush=True)
    else:
        load_actor_into_npz(policy.actor, p)
        print(f"[train] {log_prefix} {team} actor initialised from {p.name}", flush=True)


def main(argv: list[str] | None = None) -> int:
    global gen
    args = build_parser().parse_args(argv)
    args.comm = bool(args.comm)
    run_dir = ROOT / args.out_root / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    (run_dir / "exports").mkdir(exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    gen.manual_seed(args.seed + 999)

    modes = {"hider": args.hider_mode, "seeker": args.seeker_mode}
    team_pool = parse_team_pool(args.team_sizes)
    env = VecEnv(n_envs=args.envs, seed=args.seed, team_sizes=team_pool, comm=args.comm,
                 randomize=args.randomize)
    env.reset()

    policies: dict[str, TeamPolicy] = {}
    actors: dict[str, ActorNet] = {}
    critics: dict[str, CriticNet] = {}
    opt_actor: dict[str, torch.optim.Optimizer] = {}
    opt_critic: dict[str, torch.optim.Optimizer] = {}
    frozen_actors: dict[str, ActorNet] = {}
    pools: dict[str, PoolRunner] = {}
    for team in S.TEAMS:
        pol = TeamPolicy(team, comm_head=True, hidden=args.hidden, gru_hidden=args.gru,
                         critic_hidden=args.critic_hidden)
        policies[team] = pol
        actors[team] = pol.actor
        critics[team] = pol.critic
        opt_actor[team] = torch.optim.Adam(pol.actor.parameters(), lr=args.lr_actor, eps=1e-5)
        opt_critic[team] = torch.optim.Adam(pol.critic.parameters(), lr=args.lr_critic, eps=1e-5)
        _init_team(team, pol, args.init_hider if team == "hider" else args.init_seeker, args, "init")
        if modes[team] == "pool":
            pool_dir = args.pool_hider if team == "hider" else args.pool_seeker
            if not pool_dir:
                raise SystemExit(f"--{team}-mode pool requires --pool-{team}")
            pools[team] = PoolRunner(team, ROOT / pool_dir if not Path(pool_dir).is_absolute() else pool_dir,
                                     comm=args.comm, seed=args.seed + (11 if team == "hider" else 23))
            pools[team].reset_batch(args.envs)
        if modes[team] == "frozen":
            frozen_actors[team] = copy.deepcopy(pol.actor).eval()
        actors[team].train()
    act_for_collect = {t: (frozen_actors[t] if modes[t] == "frozen" else actors[t]) for t in S.TEAMS}

    start_iter = 0
    if args.resume:
        rdir = ROOT / args.resume if not Path(args.resume).is_absolute() else Path(args.resume)
        for team in S.TEAMS:
            if modes[team] != "learn":
                continue
            final_ck = rdir / "checkpoints" / f"final_{team}.pt"
            cands = sorted((rdir / "checkpoints").glob(f"iter_*_{team}.pt"))
            ck_path = final_ck if final_ck.exists() else (cands[-1] if cands else None)
            if ck_path is None:
                raise SystemExit(f"no checkpoint for {team} under {rdir}")
            it_done = load_team_checkpoint(ck_path, team, actors[team], critics[team], opt_actor[team], opt_critic[team])
            start_iter = max(start_iter, it_done)
            print(f"[train] resumed {team} from {ck_path.name} at iter {it_done}", flush=True)
        if any(modes[t] == "frozen" for t in S.TEAMS):
            for t in S.TEAMS:
                if modes[t] == "frozen":
                    frozen_actors[t] = copy.deepcopy(actors[t]).eval()
        print(f"[train] resuming from iter {start_iter}", flush=True)

    cfg = vars(args).copy()
    cfg.update({
        "run_dir": str(run_dir.relative_to(ROOT)).replace("\\", "/"),
        "torch": torch.__version__, "obs_dim": S.OBS_DIM, "gs_dim": S.GS_DIM, "central_dim": CENTRAL_DIM,
        "dt_s": S.DT, "total_steps": S.TOTAL_STEPS, "prep_steps": S.PREP_STEPS,
        "heads": HEAD_SIZES, "team_sizes_pool": team_pool, "modes": modes,
        "streams": "separate per team: actor, critic, optimizers, buffers(slice), checkpoints, exports, logs",
    })
    (run_dir / "run_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------ logs
    fresh = (not (run_dir / "log.csv").exists()) or start_iter == 0
    log_fields = ["iter", "env_steps", "wall_s", "iter_s", "completed", "hider_wins", "seeker_wins",
                  "hider_ep_return", "seeker_ep_return", "mean_captures", "mean_mortify_casts",
                  "mean_blocked_attempts", "mean_deployments", "mean_stacks", "mean_ladder_climbs",
                  "hider_entropy", "seeker_entropy", "hider_vloss", "seeker_vloss",
                  "hider_kl", "seeker_kl", "hider_actor_loss", "seeker_actor_loss",
                  "hider_samples", "seeker_samples", "eval"]
    log_fh = open(run_dir / "log.csv", "w" if fresh else "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(log_fh, fieldnames=log_fields, extrasaction="ignore")
    if fresh:
        writer.writeheader()
    stream_fhs = {}
    stream_fields = ["iter", "team", "mode", "entropy", "value_loss", "approx_kl", "clip_frac",
                     "actor_loss", "samples", "epochs_run", "ret_mean", "adv_std", "value_mean", "seconds"]
    for team in S.TEAMS:
        p = run_dir / f"log_{team}.csv"
        mode = "w" if fresh else "a"
        fh = open(p, mode, newline="", encoding="utf-8")
        w = csv.DictWriter(fh, fieldnames=stream_fields, extrasaction="ignore")
        if fresh:
            w.writeheader()
        stream_fhs[team] = (fh, w)
    eval_fields = ["iter", "wall_s", "hider_vs_scripted_win", "hider_vs_scripted_ret",
                   "seeker_vs_scripted_win", "seeker_vs_scripted_ret",
                   "selfplay_hider_win", "selfplay_captures", "selfplay_hider_ret"]
    ep = run_dir / "eval.csv"
    eval_fresh = (not ep.exists()) or fresh
    eval_fh = open(ep, "w" if eval_fresh else "a", newline="", encoding="utf-8")
    eval_writer = csv.DictWriter(eval_fh, fieldnames=eval_fields, extrasaction="ignore")
    if eval_fresh:
        eval_writer.writeheader()
    for fh in [log_fh, eval_fh] + [f for f, _ in stream_fhs.values()]:
        fh.flush()

    buf = RolloutBuffer(S.TOTAL_STEPS, args.envs)
    total_env_steps = (start_iter * args.envs * S.TOTAL_STEPS)
    t_start = time.time()
    n_iters = int(args.iters)

    def eval_ids(it: int | None) -> dict[str, str]:
        ids = {}
        for team in S.TEAMS:
            if modes[team] in ("learn", "frozen"):
                if it is None:
                    ids[team] = str(run_dir / "exports" / f"final_{team}.npz")
                else:
                    ids[team] = str(run_dir / "exports" / f"iter_{it:03d}_{team}.npz")
            elif modes[team] == "pool":
                ids[team] = str(pools[team].files[0])
            else:
                ids[team] = "scripted"
        return ids

    for k in range(1, n_iters + 1):
        it = start_iter + k
        it_t0 = time.time()
        completed = collect_rollout(env, act_for_collect, modes, pools, buf, args.comm)
        total_env_steps += args.envs * S.TOTAL_STEPS

        team_stats: dict[str, dict[str, float]] = {}
        for team in S.TEAMS:
            ts = {"iter": it, "team": team, "mode": modes[team], "entropy": 0.0, "value_loss": 0.0,
                  "approx_kl": 0.0, "clip_frac": 0.0, "actor_loss": 0.0, "samples": 0, "epochs_run": 0,
                  "ret_mean": 0.0, "adv_std": 0.0, "value_mean": 0.0, "seconds": 0.0}
            if modes[team] == "learn":
                t0 = time.time()
                values = team_values(critics[team], buf, team)
                adv, ret, alive = compute_team_gae(buf, values, team, args.gamma, args.lam)
                st = ppo_update(actors[team], critics[team], opt_actor[team], opt_critic[team], buf,
                                adv, ret, alive, team, args)
                st.update({
                    "ret_mean": float(ret[alive].mean()) if alive.any() else 0.0,
                    "adv_std": float(adv[alive].std()) if alive.any() else 0.0,
                    "value_mean": float(values[:buf.T][alive].mean()) if alive.any() else 0.0,
                })
                ts.update({k2: st[k2] for k2 in st})
                ts["seconds"] = round(time.time() - t0, 2)
            team_stats[team] = ts
            _, w = stream_fhs[team]
            w.writerow({k2: (round(v, 5) if isinstance(v, float) else v) for k2, v in ts.items()})
            stream_fhs[team][0].flush()

        n = len(completed)
        if n:
            h_ret = float(np.mean([r["hider_return"] for r in completed]))
            s_ret = float(np.mean([r["seeker_return"] for r in completed]))
            h_wins = sum(1 for r in completed if r["winner"] == "hider")
            mean_caps = float(np.mean([r["captures"] for r in completed]))
            mean_mort = float(np.mean([r.get("mortify_casts", 0) for r in completed]))
            mean_blk = float(np.mean([r.get("seeker_blocked_attempts", 0) for r in completed]))
            mean_dep = float(np.mean([r.get("deployments", 0) for r in completed]))
            mean_st = float(np.mean([r.get("stacks", 0) for r in completed]))
            mean_lad = float(np.mean([r.get("ladder_climbs", 0) for r in completed]))
        else:
            h_ret = s_ret = 0.0
            h_wins = mean_caps = mean_mort = mean_blk = mean_dep = mean_st = mean_lad = 0.0

        row = {
            "iter": it, "env_steps": total_env_steps, "wall_s": round(time.time() - t_start, 1),
            "iter_s": round(time.time() - it_t0, 1), "completed": n, "hider_wins": h_wins, "seeker_wins": n - h_wins,
            "hider_ep_return": round(h_ret, 3), "seeker_ep_return": round(s_ret, 3),
            "mean_captures": round(mean_caps, 3), "mean_mortify_casts": round(mean_mort, 2),
            "mean_blocked_attempts": round(mean_blk, 2), "mean_deployments": round(mean_dep, 2),
            "mean_stacks": round(mean_st, 2), "mean_ladder_climbs": round(mean_lad, 2),
            "hider_entropy": round(team_stats["hider"]["entropy"], 4),
            "seeker_entropy": round(team_stats["seeker"]["entropy"], 4),
            "hider_vloss": round(team_stats["hider"]["value_loss"], 4),
            "seeker_vloss": round(team_stats["seeker"]["value_loss"], 4),
            "hider_kl": round(team_stats["hider"]["approx_kl"], 5),
            "seeker_kl": round(team_stats["seeker"]["approx_kl"], 5),
            "hider_actor_loss": round(team_stats["hider"]["actor_loss"], 5),
            "seeker_actor_loss": round(team_stats["seeker"]["actor_loss"], 5),
            "hider_samples": int(team_stats["hider"]["samples"]),
            "seeker_samples": int(team_stats["seeker"]["samples"]),
            "eval": 0,
        }

        # ---- checkpoints (separate per team) ----
        exported_now = False
        if args.save_every > 0 and (it % args.save_every == 0 or k == n_iters):
            for team in S.TEAMS:
                save_team_checkpoint(run_dir / "checkpoints" / f"iter_{it:03d}_{team}.pt", team, it,
                                     actors[team], critics[team], opt_actor[team], opt_critic[team], args)
                export_actor_npz(actors[team], run_dir / "exports" / f"iter_{it:03d}_{team}.npz", team=team,
                                 comm_enabled=args.comm, label=f"mappo_{args.run_name}_iter{it}")
            exported_now = True
        do_eval = args.eval_every > 0 and (it % args.eval_every == 0 or k == n_iters)
        if do_eval and not exported_now:
            for team in S.TEAMS:
                export_actor_npz(actors[team], run_dir / "exports" / f"iter_{it:03d}_{team}.npz", team=team,
                                 comm_enabled=args.comm, label=f"mappo_{args.run_name}_iter{it}")
            exported_now = True
        if do_eval:
            ev = quick_evaluate(run_dir, it, eval_ids(it), args)
            ev_row = {"iter": it, "wall_s": round(time.time() - t_start, 1)}
            ev_row.update({k2: (round(v, 4) if isinstance(v, float) else v) for k2, v in ev.items()})
            eval_writer.writerow(ev_row)
            eval_fh.flush()
            row["eval"] = 1
            print(f"[train] iter {it:03d} eval: " + ", ".join(f"{k2}={v:.3f}" for k2, v in ev.items()), flush=True)

        writer.writerow(row)
        log_fh.flush()
        print(f"[train] iter {it:03d}/{start_iter + n_iters} steps={total_env_steps} "
              f"done={n} hw={h_wins} caps={mean_caps:.2f} hret={h_ret:+.2f} sret={s_ret:+.2f} "
              f"ent_h={row['hider_entropy']:.3f} ent_s={row['seeker_entropy']:.3f} "
              f"vl_h={row['hider_vloss']:.3f} vl_s={row['seeker_vloss']:.3f} "
              f"t={row['iter_s']:.1f}s total={row['wall_s']:.0f}s", flush=True)

        if k == n_iters:
            for team in S.TEAMS:
                save_team_checkpoint(run_dir / "checkpoints" / f"final_{team}.pt", team, it,
                                     actors[team], critics[team], opt_actor[team], opt_critic[team], args)
                export_actor_npz(actors[team], run_dir / "exports" / f"final_{team}.npz", team=team,
                                 comm_enabled=args.comm, label=f"mappo_{args.run_name}_final")

    for fh, _ in stream_fhs.values():
        fh.close()
    log_fh.close()
    eval_fh.close()
    print(f"[train] done run_dir={run_dir} wall={time.time() - t_start:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
