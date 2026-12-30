"""Behaviour-cloning warm start for one team (hider or seeker) from scripted demos.

Collects full scripted-vs-scripted episodes, then supervised-trains the GRU
actor (shared across the team's 5 slots) on that team's observation stream.
Run once per team so the two training streams stay separate:

    python training/bc_warmstart.py --team hider  --episodes 40 --epochs 8
    python training/bc_warmstart.py --team seeker --episodes 40 --epochs 8
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib"))
sys.path.insert(0, str(ROOT))

from arena_common import spec as S  # noqa: E402
from arena_common.core import ArenaCore  # noqa: E402
from arena_common.scripted import ScriptedPolicy  # noqa: E402
from training.models import (ActorNet, HEADS, HEAD_SIZES, _masked_logits,  # noqa: E402
                             export_actor_npz)

TEAM_BASE = {"hider": 0, "seeker": S.N_HIDERS}
SIZES = [(3, 3), (4, 4), (5, 5)]


def sample_sizes(rng: np.random.Generator) -> tuple[int, int]:
    nh = int(rng.integers(S.TEAM_SIZE_MIN, S.TEAM_SIZE_MAX + 1))
    ns = int(rng.integers(S.TEAM_SIZE_MIN, S.TEAM_SIZE_MAX + 1))
    return nh, ns


def collect_episode(core: ArenaCore, team: str) -> dict:
    core.reset(team_sizes=core.team_size, randomize=True)
    hp, sp = ScriptedPolicy("hider"), ScriptedPolicy("seeker")
    base = TEAM_BASE[team]
    T = S.TOTAL_STEPS
    obs = np.zeros((T, 5, S.OBS_DIM), dtype=np.float32)
    masks = {h: np.zeros((T, 5, n), dtype=np.uint8) for h, n in HEAD_SIZES.items()}
    acts = {h: np.zeros((T, 5), dtype=np.int64) for h in HEADS}
    active = np.zeros((T, 5), dtype=np.float32)
    t = 0
    while not core.done and t < T:
        hm, hi, ht, hg = hp.act(core)
        sm, si, st, sg = sp.act(core)
        team_act = (hm, hi, ht, hg) if team == "hider" else (sm, si, st, sg)
        for k in range(5):
            i = base + k
            o, mm, mi, mt, mg, can = core.build_obs_masks(i)
            obs[t, k] = o
            masks["move"][t, k], masks["interact"][t, k], masks["target"][t, k], masks["msg"][t, k] = mm, mi, mt, mg
            if can < 0.5:
                continue
            active[t, k] = 1.0
            m_lab, i_lab, t_lab, g_lab = (int(team_act[0][i]), int(team_act[1][i]),
                                          int(team_act[2][i]), int(team_act[3][i]))
            for head, lab, mk in (("move", m_lab, mm), ("interact", i_lab, mi),
                                  ("target", t_lab, mt), ("msg", g_lab, mg)):
                # A demo label that the mask forbids would be a no-op in the
                # environment, so it is relabelled as the masked fallback.
                acts[head][t, k] = lab if (0 <= lab < len(mk) and mk[lab]) else 0
        moves = np.where(np.arange(10) < 5, hm, sm)
        inters = np.where(np.arange(10) < 5, hi, si)
        targs = np.where(np.arange(10) < 5, ht, st)
        msgs = np.where(np.arange(10) < 5, hg, sg)
        core.step(moves, inters, targs, msgs)
        t += 1
    return {"obs": obs[:t], "masks": {h: arr[:t] for h, arr in masks.items()},
            "acts": {h: arr[:t] for h, arr in acts.items()}, "active": active[:t], "T": t,
            "team_size": core.team_size, "winner": core.winner}


def train(team: str, args) -> dict:
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out_dir = ROOT / "data" / "train" / f"bc_{team}"
    out_dir.mkdir(parents=True, exist_ok=True)
    pol_dir = ROOT / "data" / "policies"
    pol_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------ collect
    t0 = time.time()
    episodes = []
    for e in range(args.episodes):
        size = SIZES[e % len(SIZES)] if args.fixed_sizes else sample_sizes(rng)
        core = ArenaCore(seed=args.seed * 1000 + e, comm=args.comm, randomize=True)
        core.reset(team_sizes=size, randomize=True)
        episodes.append(collect_episode(core, team))
    collect_s = time.time() - t0
    n_samples = int(sum(ep["active"].sum() for ep in episodes))
    n_steps = int(sum(ep["T"] for ep in episodes))
    print(f"[bc:{team}] collected {len(episodes)} episodes, {n_steps} control steps, "
          f"{int(n_samples)} active agent-samples in {collect_s:.1f}s", flush=True)

    # -------------------------------------------------------------- model
    actor = ActorNet(comm_head=args.comm, hidden=args.hidden, gru_hidden=args.gru)
    opt = torch.optim.Adam(actor.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
    log_path = out_dir / "bc_log.csv"
    with log_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "loss", "acc_move", "acc_interact", "acc_target", "acc_msg", "active_rate", "seconds"])
        f.flush()

        def run_epoch(ep_idx, train_mode):
            actor.train(train_mode)
            # Length-sorted batches keep padding low.
            order = sorted(ep_idx, key=lambda k: episodes[k]["T"])
            tot = {"loss": 0.0, "n": 1e-9}
            corr = {h: 0.0 for h in HEADS}
            cnt = {h: 0.0 for h in HEADS}
            act_sum, tok_sum = 0.0, 0.0
            for b0 in range(0, len(order), args.batch_episodes):
                batch = order[b0:b0 + args.batch_episodes]
                Tmax = max(episodes[k]["T"] for k in batch)
                B = len(batch)
                K = 5
                obs = np.zeros((Tmax, B, K, S.OBS_DIM), dtype=np.float32)
                masks = {h: np.zeros((Tmax, B, K, n), dtype=np.uint8) for h, n in HEAD_SIZES.items()}
                acts = {h: np.zeros((Tmax, B, K), dtype=np.int64) for h in HEADS}
                active = np.zeros((Tmax, B, K), dtype=np.float32)
                for bi, k in enumerate(batch):
                    ep = episodes[k]
                    T = ep["T"]
                    obs[:T, bi] = ep["obs"]
                    active[:T, bi] = ep["active"]
                    for h in HEADS:
                        masks[h][:T, bi] = ep["masks"][h]
                        acts[h][:T, bi] = ep["acts"][h]
                # Transpose to (T, B, K, ...) -> flatten B*K
                BF = B * K
                obs_t = torch.from_numpy(obs.reshape(Tmax, BF, S.OBS_DIM))
                h0 = torch.zeros(1, BF, actor.gru_hidden)
                feat = actor.encode(obs_t.reshape(Tmax * BF, -1)).reshape(Tmax, BF, -1)
                out, _ = actor.gru(feat, h0)
                logits = actor._heads(out)
                loss = 0.0
                act_flat = torch.from_numpy(active.reshape(Tmax * BF))
                for h, n in HEAD_SIZES.items():
                    mk = torch.from_numpy(masks[h].reshape(Tmax, BF, n).astype(bool)).reshape(Tmax * BF, n)
                    lg = logits[h].reshape(Tmax * BF, n)
                    ml = _masked_logits(lg, mk)
                    logp = torch.log_softmax(ml, dim=-1)
                    lab = torch.from_numpy(acts[h].reshape(Tmax * BF))
                    nll = -logp.gather(-1, lab.unsqueeze(-1)).squeeze(-1)
                    if h == "msg" and not args.comm:
                        h_loss = nll.mean() * 0.0
                        pred = torch.zeros_like(lab)
                    else:
                        h_loss = (nll * act_flat).sum() / act_flat.sum().clamp(min=1.0)
                        pred = ml.argmax(-1)
                    loss = loss + h_loss
                    with torch.no_grad():
                        valid = act_flat > 0.5
                        corr[h] += float(((pred == lab) & valid).sum())
                        cnt[h] += float(valid.sum())
                loss = loss / len(HEADS)
                if train_mode:
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
                    opt.step()
                tot["loss"] += float(loss.detach()) * BF * Tmax
                tot["n"] += BF * Tmax
            return {"loss": tot["loss"] / tot["n"],
                    **{f"acc_{h}": corr[h] / max(1.0, cnt[h]) for h in HEADS}}

        for ep in range(args.epochs):
            t1 = time.time()
            idx = list(range(len(episodes)))
            rng.shuffle(idx)
            res = run_epoch(idx, True)
            sched.step()
            w.writerow([ep + 1, round(res["loss"], 5), round(res["acc_move"], 4), round(res["acc_interact"], 4),
                        round(res["acc_target"], 4), round(res["acc_msg"], 4),
                        round(n_samples / max(1, n_steps * 5), 4), round(time.time() - t1, 2)])
            f.flush()
            print(f"[bc:{team}] epoch {ep + 1}/{args.epochs} loss={res['loss']:.4f} "
                  f"acc move={res['acc_move']:.3f} interact={res['acc_interact']:.3f} "
                  f"target={res['acc_target']:.3f} msg={res['acc_msg']:.3f} ({time.time() - t1:.1f}s)", flush=True)

    actor.eval()
    torch.save({"state_dict": actor.state_dict(), "team": team, "comm": args.comm,
                "hidden": args.hidden, "gru_hidden": args.gru, "obs_dim": S.OBS_DIM,
                "args": vars(args)}, out_dir / "bc_actor.pt")
    npz_path = pol_dir / f"bc_{team}.npz"
    export_actor_npz(actor, npz_path, team=team, comm_enabled=args.comm, label=f"bc_{team}")
    meta = {
        "team": team, "episodes": len(episodes), "control_steps": n_steps, "active_samples": n_samples,
        "epochs": args.epochs, "seed": args.seed, "comm": bool(args.comm), "hidden": args.hidden,
        "gru_hidden": args.gru, "collect_seconds": round(collect_s, 2), "export": str(npz_path.relative_to(ROOT)),
        "winners": {"hider": int(sum(1 for ep in episodes if ep["winner"] == S.WINNER_HIDER)),
                    "seeker": int(sum(1 for ep in episodes if ep["winner"] == S.WINNER_SEEKER))},
    }
    (out_dir / "bc_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[bc:{team}] exported {npz_path}", flush=True)
    return meta


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", choices=["hider", "seeker"], required=True)
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-episodes", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=192)
    ap.add_argument("--gru", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--comm", dest="comm", action="store_true", default=True)
    ap.add_argument("--no-comm", dest="comm", action="store_false")
    ap.add_argument("--fixed-sizes", action="store_true")
    return ap.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    train(args.team, args)



