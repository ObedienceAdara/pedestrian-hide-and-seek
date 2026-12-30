"""Build report figures and a single metrics summary from the generated artifacts.

Reads (skipping any that are missing, with a warning):
  data/train/{c1_hider,c1_seeker,sp_comm}/{log.csv,eval.csv,run_config.json}
  data/train/bc_{hider,seeker}/bc_meta.json
  data/eval/final_matrix.json, data/eval/final_matrix_nocomm.json
  data/tournaments/main/tournament.json, ratings.csv
  data/webots_runs/final_showcase/{summary.json,episodes.csv,datasets/...}
  data/analysis/roles/roles_*.json, data/analysis/creativity.json

Writes:
  report/figures/training_curves.png
  report/figures/eval_matrix.png                (comm-on cross-play heatmaps)
  report/figures/eval_matrix_nocomm.png         (radio-disabled ablation heatmaps)
  report/figures/eval_comm_ablation.png         (comm on vs off, shared pairings)
  report/figures/elo_ratings.png
  report/figures/webots_trajectories.png
  report/figures/webots_episodes.png
  report/metrics_summary.json                   (every number quoted in REPORT.md)

Usage:  python training/make_report.py
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "lib") not in sys.path:
    sys.path.insert(0, str(ROOT / "lib"))

from arena_common import spec as S  # noqa: E402

TRAIN_DIR = ROOT / "data" / "train"
EVAL_DIR = ROOT / "data" / "eval"
TOURN_DIR = ROOT / "data" / "tournaments" / "main"
WEBOTS_DIR = ROOT / "data" / "webots_runs" / "final_showcase"
ROLES_DIR = ROOT / "data" / "analysis" / "roles"
FIG_DIR = ROOT / "report" / "figures"
HIDER_COLOR = "#e8781e"
SEEKER_COLOR = "#1697c9"
NEUTRAL = "#4a5568"


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _f(v, default=float("nan")) -> float:
    try:
        return float(v)
    except Exception:
        return default


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


# --------------------------------------------------------------------------- figures
def fig_training_curves(summary: dict) -> None:
    plt = _plt()
    runs = [("c1_hider", "Stage 1 - hider learns vs scripted seeker"),
            ("c1_seeker", "Stage 1 - seeker learns vs scripted hider"),
            ("sp_comm", "Stage 2 - self-play (both learn)")]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2), dpi=130)
    ax_w, ax_c = axes[0]
    ax_e, ax_v = axes[1]
    plotted = False
    for name, label in runs:
        rows = _read_csv(TRAIN_DIR / name / "log.csv")
        if not rows:
            continue
        plotted = True
        it = [int(float(r["iter"])) for r in rows]
        comp = [max(1.0, _f(r["completed"])) for r in rows]
        hw = [_f(r["hider_wins"]) / c for r, c in zip(rows, comp)]
        caps = [_f(r["mean_captures"]) for r in rows]
        ax_w.plot(it, hw, marker="o", ms=3.5, lw=1.6, label=label)
        ax_c.plot(it, caps, marker="o", ms=3.5, lw=1.6, label=label)
        if name == "sp_comm":
            ax_e.plot(it, [_f(r["hider_entropy"]) for r in rows], marker="o", ms=3.5, lw=1.6, color=HIDER_COLOR,
                      label="hider entropy (sp_comm)")
            ax_e.plot(it, [_f(r["seeker_entropy"]) for r in rows], marker="s", ms=3.5, lw=1.6, color=SEEKER_COLOR,
                      label="seeker entropy (sp_comm)")
            ax_v.plot(it, [_f(r["hider_vloss"]) for r in rows], marker="o", ms=3.5, lw=1.6, color=HIDER_COLOR,
                      label="hider critic loss")
            ax_v.plot(it, [_f(r["seeker_vloss"]) for r in rows], marker="s", ms=3.5, lw=1.6, color=SEEKER_COLOR,
                      label="seeker critic loss")
    if not plotted:
        plt.close(fig)
        return
    ax_w.set_title("Rollout hider win rate (training episodes)")
    ax_w.set_xlabel("iteration"); ax_w.set_ylabel("hider wins / completed"); ax_w.set_ylim(-0.03, 1.03)
    ax_w.grid(alpha=0.25); ax_w.legend(fontsize=6.6, frameon=False)
    ax_c.set_title("Rollout mean captures per episode (stochastic actions)")
    ax_c.set_xlabel("iteration"); ax_c.set_ylabel("captures / episode")
    ax_c.grid(alpha=0.25); ax_c.legend(fontsize=6.6, frameon=False)
    ax_e.set_title("sp_comm policy entropy (sum over 4 heads)")
    ax_e.set_xlabel("iteration"); ax_e.set_ylabel("entropy (nats)")
    ax_e.grid(alpha=0.25); ax_e.legend(fontsize=6.6, frameon=False)
    ax_v.set_title("sp_comm critic value loss")
    ax_v.set_xlabel("iteration"); ax_v.set_ylabel("value MSE"); ax_v.set_yscale("log")
    ax_v.grid(alpha=0.25); ax_v.legend(fontsize=6.6, frameon=False)
    fig.suptitle("PPO / MAPPO training curves (CPU, 16 envs, 5v5/4v4/3v3 pool)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "training_curves.png")
    plt.close(fig)


def _matrix_arrays(m: dict):
    hn, sn = m["hider_names"], m["seeker_names"]
    win = np.array([[m["hider_win_rate"].get(h, {}).get(s, np.nan) for s in sn] for h in hn], dtype=float)
    caps = np.array([[m["mean_captures"].get(h, {}).get(s, np.nan) for s in sn] for h in hn], dtype=float)
    ci = [[m["hider_win_ci95"].get(h, {}).get(s, np.nan) for s in sn] for h in hn]
    return hn, sn, win, caps, ci


def _heat(ax, arr, hn, sn, title, fmt, cmap, vmin=0.0, vmax=1.0):
    im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(sn)), sn, rotation=20, ha="right", fontsize=8)
    ax.set_yticks(range(len(hn)), hn, fontsize=8)
    ax.set_xlabel("seeker policy"); ax.set_ylabel("hider policy")
    ax.set_title(title, fontsize=9.5)
    for i in range(len(hn)):
        for j in range(len(sn)):
            v = arr[i, j]
            if np.isfinite(v):
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=7.6,
                        color="white" if (v - vmin) / max(1e-9, vmax - vmin) > 0.6 else "black")
    return im


def fig_eval_matrix(matrix_path: Path, out_name: str, label: str, summary: dict) -> None:
    m = _read_json(matrix_path)
    if not m:
        return
    plt = _plt()
    hn, sn, win, caps, ci = _matrix_arrays(m)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.2, 4.7), dpi=130)
    im1 = _heat(a1, win, hn, sn, f"{label}: hider win rate (16 eps/cell)", "{:.2f}", "YlGnBu", 0.0, 1.0)
    fig.colorbar(im1, ax=a1, fraction=0.046, pad=0.04)
    vmax = max(1.0, float(np.nanmax(caps)) if np.isfinite(caps).any() else 5.0)
    im2 = _heat(a2, caps, hn, sn, f"{label}: mean captures / episode (of 5 hiders)", "{:.2f}", "OrRd", 0.0, vmax)
    fig.colorbar(im2, ax=a2, fraction=0.046, pad=0.04)
    fig.suptitle(f"Deterministic cross-play matrix ({label}, team sizes 5v5, randomized prop jitter)", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / out_name)
    plt.close(fig)
    summary.setdefault("eval_matrix", {})[os_stem(matrix_path)] = {
        "hider_names": hn, "seeker_names": sn,
        "hider_win_rate": np.round(win, 4).tolist(),
        "hider_win_ci95": [[round(float(x), 4) if x is not None else None for x in row] for row in ci],
        "mean_captures": np.round(caps, 4).tolist(),
        "config": m.get("config"), "policies": m.get("policies"),
        "cells": {f"{r['hider_name']} vs {r['seeker_name']}": {
            "episodes": r["summary"]["episodes"],
            "hider_win_rate": round(r["summary"]["hider_win_rate"], 4),
            "hider_win_ci95": round(r["summary"]["hider_win_ci95"], 4),
            "mean_captures": round(r["summary"]["mean_captures"], 4),
            "mean_captures_ci95": round(r["summary"]["mean_captures_ci95"], 4),
            "mean_mortify_casts": round(r["summary"]["mean_mortify_casts"], 3),
            "mean_stacks": round(r["summary"]["mean_stacks"], 3),
            "mean_deployments": round(r["summary"]["mean_deployments"], 3),
            "mean_ladder_climbs": round(r["summary"]["mean_ladder_climbs"], 3),
            "mean_jumps": round(r["summary"]["mean_jumps"], 3),
            "mean_ramp_jumps": round(r["summary"]["mean_ramp_jumps"], 3),
            "mean_messages_sent": round(r["summary"]["mean_messages_sent"], 2),
            "mean_messages_delivered": round(r["summary"]["mean_messages_delivered"], 2),
            "mean_conceal_steps": round(r["summary"]["mean_conceal_steps"], 1),
            "wall_seconds": r.get("wall_seconds"),
        } for r in m["results"]},
        "wall_seconds": m.get("wall_seconds"),
    }


def os_stem(path: Path) -> str:
    return path.stem


def fig_comm_ablation(comm: dict | None, nocomm: dict | None, summary: dict) -> None:
    if not comm or not nocomm:
        return
    plt = _plt()
    hn, sn, w_on, c_on, _ = _matrix_arrays(comm)
    hn2, sn2, w_off, c_off, _ = _matrix_arrays(nocomm)
    if hn != hn2 or sn != sn2:
        return
    labels, won, woff, con, coff = [], [], [], [], []
    for i, h in enumerate(hn):
        for j, s in enumerate(sn):
            if np.isfinite(w_on[i, j]) and np.isfinite(w_off[i, j]):
                labels.append(f"{h}\nvs\n{s}")
                won.append(w_on[i, j]); woff.append(w_off[i, j]); con.append(c_on[i, j]); coff.append(c_off[i, j])
    if not labels:
        return
    x = np.arange(len(labels))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(max(8.5, 0.62 * len(labels) + 2), 6.4), dpi=130, sharex=True)
    w = 0.38
    a1.bar(x - w / 2, won, w, color="#2b6cb0", label="radio on")
    a1.bar(x + w / 2, woff, w, color="#a0aec0", label="radio off (--no-comm)")
    a1.set_ylabel("hider win rate"); a1.set_ylim(0, 1.08); a1.grid(alpha=0.25, axis="y")
    a1.legend(fontsize=8, frameon=False); a1.set_title("Radio ablation on identical pairings and seeds")
    a2.bar(x - w / 2, con, w, color=HIDER_COLOR, label="radio on")
    a2.bar(x + w / 2, coff, w, color="#cbd5e0", label="radio off (--no-comm)")
    a2.set_ylabel("mean captures / episode"); a2.grid(alpha=0.25, axis="y")
    a2.set_xticks(x, labels, fontsize=6.5)
    a2.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "eval_comm_ablation.png")
    plt.close(fig)
    summary["comm_ablation"] = {
        "pairings": [l.replace("\n", " ") for l in labels],
        "hider_win_rate_comm_on": [round(float(v), 4) for v in won],
        "hider_win_rate_comm_off": [round(float(v), 4) for v in woff],
        "mean_captures_comm_on": [round(float(v), 4) for v in con],
        "mean_captures_comm_off": [round(float(v), 4) for v in coff],
    }


def fig_elo(tourn: dict | None, summary: dict) -> None:
    if not tourn:
        return
    ratings = tourn.get("ratings", [])
    if not ratings:
        return
    plt = _plt()
    for role in ("hider", "seeker"):
        sub = sorted([r for r in ratings if r["role"] == role], key=lambda r: r["elo"])
        if not sub:
            continue
        fig, ax = plt.subplots(figsize=(6.8, 0.45 * len(sub) + 1.6), dpi=130)
        colors = [HIDER_COLOR if role == "hider" else SEEKER_COLOR] * len(sub)
        y = np.arange(len(sub))
        ax.barh(y, [r["elo"] for r in sub], color=colors, alpha=0.9)
        ax.set_yticks(y, [f"{r['name']}  ({r['wins']}-{r['losses']})" for r in sub], fontsize=8.5)
        lo = min(r["elo"] for r in sub) - 60
        hi = max(r["elo"] for r in sub) + 60
        ax.set_xlim(lo, hi)
        for yi, r in zip(y, sub):
            ax.text(r["elo"] + 6, yi, f"{r['elo']:.0f}", va="center", fontsize=8)
        ax.axvline(1500.0, color=NEUTRAL, lw=0.8, ls="--")
        ax.set_xlabel("ELO (start 1500, K=24, 40 decay sweeps)")
        ax.set_title(f"ELO tournament - {role} entrants ({tourn['config']['episodes']} eps per pairing)")
        ax.grid(alpha=0.25, axis="x")
        fig.tight_layout()
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG_DIR / ("elo_ratings.png" if role == "hider" else "elo_ratings_seeker.png"))
        plt.close(fig)
    summary["tournament"] = {
        "config": tourn.get("config"),
        "ratings": [{"entity": r["entity"], "elo": r["elo"], "games": r["games"], "wins": r["wins"],
                     "losses": r["losses"], "win_rate": r["win_rate"]} for r in ratings],
        "matches": [{"hider": m["hider_name"], "seeker": m["seeker_name"], "episodes": m["episodes"],
                     "hider_wins": m["hider_wins"], "seeker_wins": m["seeker_wins"],
                     "hider_win_rate": m["hider_win_rate"], "hider_win_ci95": m["hider_win_ci95"],
                     "mean_captures": m["mean_captures"]} for m in tourn.get("matches", [])],
        "wall_seconds": tourn.get("wall_seconds"),
    }


def _load_episode_gs(team: str, ep: int):
    path = WEBOTS_DIR / "datasets" / team / f"ep_{ep:03d}.npz"
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as z:
        return np.asarray(z["gs"], dtype=np.float64)


def fig_webots(summary: dict) -> None:
    ep_rows = _read_csv(WEBOTS_DIR / "episodes.csv")
    if not ep_rows:
        return
    plt = _plt()
    from matplotlib.patches import Circle, Rectangle
    # ---- trajectories from the Webots datasets --------------------------------
    eps = [int(float(r["episode_id"])) for r in ep_rows]
    shown = []
    for ep in eps:
        gh = _load_episode_gs("hider", ep)
        gs = _load_episode_gs("seeker", ep)
        if gh is not None and gs is not None:
            shown.append((ep, gh, gs))
        if len(shown) >= 3:
            break
    if shown:
        fig, axes = plt.subplots(1, len(shown), figsize=(5.0 * len(shown), 5.2), dpi=130)
        if len(shown) == 1:
            axes = [axes]
        for ax, (ep, gh, gs) in zip(axes, shown):
            g = gh if gh.shape[0] >= gs.shape[0] else gs
            T = min(gh.shape[0], gs.shape[0])
            # props at the first recorded step
            for j in range(S.N_PROPS):
                o = 120 + j * 10
                px, py = g[0, o] * S.HALF, g[0, o + 1] * S.HALF
                ptype = int(round(g[0, o + 5] * 7.0 - 1.0))
                ptype = min(max(ptype, 0), S.N_PROP_TYPES - 1)
                ax.add_patch(Rectangle((px - 0.2, py - 0.2), 0.4, 0.4,
                                       color=np.array(S.PROP_TYPES[ptype]["color"]) * 0.9, alpha=0.55, zorder=2))
            for name, cx, cy, sx, sy, h, blocks in S.FIXED_OBSTACLES:
                ax.add_patch(Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, facecolor="#2d3748" if name != "loft" else "#d6c3a1",
                                       edgecolor="#1a202c", alpha=0.85 if name != "loft" else 0.35, lw=0.6, zorder=3))
            for name, zx, zy, zl, zr in S.HIDING_ZONES:
                ax.add_patch(Circle((zx, zy), zr, fill=False, ls="--", lw=0.9,
                                    edgecolor="#b7791f" if zl == 0 else "#7b6a3a", zorder=3))
            for i in range(S.N_AGENTS):
                hider = i < S.N_HIDERS
                src = gh if hider else gs
                k = i if hider else i - S.N_HIDERS
                x = src[:T, i * 12] * S.HALF
                y = src[:T, i * 12 + 1] * S.HALF
                alive = src[:T, i * 12 + 4] > 0.5
                col = HIDER_COLOR if hider else SEEKER_COLOR
                ax.plot(x[alive], y[alive], color=col, lw=1.4 if hider else 1.2, alpha=0.85, zorder=4)
                ax.scatter([x[0]], [y[0]], color=col, s=26, marker="o", edgecolor="white", lw=0.6, zorder=5)
                last_alive = np.flatnonzero(alive)
                if len(last_alive):
                    la = last_alive[-1]
                    if not alive[-1]:  # captured -> X at the position before capture
                        ax.scatter([x[la]], [y[la]], color=col, s=55, marker="X", edgecolor="black", lw=0.6, zorder=6)
                    else:
                        ax.scatter([x[la]], [y[la]], color=col, s=40, marker="s", edgecolor="white", lw=0.6, zorder=6)
            ax.set_xlim(-4.7, 4.7); ax.set_ylim(-4.7, 4.7); ax.set_aspect("equal")
            ax.set_title(f"Webots run ep {ep} (hiders orange, seekers cyan)", fontsize=9)
            ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
            ax.grid(alpha=0.15)
        fig.tight_layout()
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG_DIR / "webots_trajectories.png")
        plt.close(fig)
    # ---- episode bars -----------------------------------------------------------
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.4, 3.7), dpi=130)
    x = np.arange(len(ep_rows))
    a1.bar(x - 0.2, [_f(r["hider_return"]) for r in ep_rows], 0.4, color=HIDER_COLOR, label="hider return")
    a1.bar(x + 0.2, [_f(r["seeker_return"]) for r in ep_rows], 0.4, color=SEEKER_COLOR, label="seeker return")
    a1.axhline(0, color=NEUTRAL, lw=0.8)
    a1.set_xticks(x, [f"ep{int(_f(r['episode_id']))}\n{int(_f(r['hiders']))}v{int(_f(r['seekers']))}" for r in ep_rows],
                 fontsize=7.5)
    a1.set_ylabel("team return"); a1.set_title("Webots showcase episodes - zero-sum team return")
    a1.grid(alpha=0.25, axis="y"); a1.legend(fontsize=7.5, frameon=False)
    a2.bar(x - 0.2, [_f(r["captures"]) for r in ep_rows], 0.4, color=SEEKER_COLOR, label="captures")
    a2.bar(x + 0.2, [_f(r["alive_hiders"]) for r in ep_rows], 0.4, color=HIDER_COLOR, label="surviving hiders")
    a2.set_xticks(x, [f"ep{int(_f(r['episode_id']))}" for r in ep_rows], fontsize=7.5)
    a2.set_ylabel("count"); a2.set_title("Captures and surviving hiders per episode")
    a2.grid(alpha=0.25, axis="y"); a2.legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "webots_episodes.png")
    plt.close(fig)
    ws = _read_json(WEBOTS_DIR / "summary.json") or {}
    summary["webots"] = {
        "ok": ws.get("ok"), "mode": ws.get("mode"),
        "policies": ws.get("run", {}).get("policies"), "aggregate": ws.get("run", {}).get("aggregate"),
        "timing": ws.get("run", {}).get("timing"), "world_checks": ws.get("run", {}).get("world_checks"),
        "missing_actions": ws.get("run", {}).get("missing_actions"),
        "warnings": ws.get("run", {}).get("warnings"),
        "dataset_file_count": len(ws.get("run", {}).get("dataset_files", [])),
        "episodes": [{"episode_id": int(_f(r["episode_id"])), "hiders": int(_f(r["hiders"])),
                      "seekers": int(_f(r["seekers"])), "winner": r["winner"], "steps": int(_f(r["steps"])),
                      "captures": int(_f(r["captures"])), "alive_hiders": int(_f(r["alive_hiders"])),
                      "hider_return": round(_f(r["hider_return"]), 4), "seeker_return": round(_f(r["seeker_return"]), 4),
                      "mortify_casts": int(_f(r.get("mortify_casts", 0))), "stacks": int(_f(r.get("stacks", 0))),
                      "deployments": int(_f(r.get("deployments", 0))), "ladder_climbs": int(_f(r.get("ladder_climbs", 0))),
                      "jumps": int(_f(r.get("jumps", 0))), "ramp_jumps": int(_f(r.get("ramp_jumps", 0))),
                      "messages_sent": int(_f(r.get("messages_sent", 0))),
                      "messages_delivered": int(_f(r.get("messages_delivered", 0))),
                      "wall_seconds": _f(r.get("wall_seconds"))} for r in ep_rows],
    }


def collect_training(summary: dict) -> None:
    tr = {}
    for name in ("c1_hider", "c1_seeker", "sp_comm"):
        rows = _read_csv(TRAIN_DIR / name / "log.csv")
        if not rows:
            continue
        cfg = _read_json(TRAIN_DIR / name / "run_config.json") or {}
        ev = _read_csv(TRAIN_DIR / name / "eval.csv")

        def _stats(r):
            comp = max(1.0, _f(r["completed"]))
            return {
                "iter": int(_f(r["iter"])), "completed": int(_f(r["completed"])),
                "hider_win_rate": round(_f(r["hider_wins"]) / comp, 4),
                "mean_captures": round(_f(r["mean_captures"]), 3),
                "hider_ep_return": round(_f(r["hider_ep_return"]), 4),
                "seeker_ep_return": round(_f(r["seeker_ep_return"]), 4),
                "hider_entropy": round(_f(r["hider_entropy"]), 4),
                "seeker_entropy": round(_f(r["seeker_entropy"]), 4),
                "iter_s": round(_f(r["iter_s"]), 1),
            }
        comp = [max(1.0, _f(r["completed"])) for r in rows]
        tr[name] = {
            "iters": len(rows),
            "envs": cfg.get("envs"), "seed": cfg.get("seed"),
            "modes": cfg.get("modes"), "comm": cfg.get("comm"), "team_sizes_pool": cfg.get("team_sizes_pool"),
            "init_hider": cfg.get("init_hider"), "init_seeker": cfg.get("init_seeker"),
            # log column env_steps is cumulative; the last row is the run total
            "total_env_steps": int(_f(rows[-1]["env_steps"])),
            "wall_seconds": round(_f(rows[-1]["wall_s"]), 1),
            "mean_iter_s": round(float(np.mean([_f(r["iter_s"]) for r in rows])), 1),
            "first": _stats(rows[0]), "last": _stats(rows[-1]),
            "pooled_rollout_hider_win_rate": round(float(sum(_f(r["hider_wins"]) for r in rows) / sum(comp)), 4),
            "pooled_rollout_mean_captures": round(float(np.mean([_f(r["mean_captures"]) for r in rows])), 3),
            "max_rollout_hider_win_rate": round(float(max(_f(r["hider_wins"]) / c for r, c in zip(rows, comp))), 4),
            "min_rollout_hider_win_rate": round(float(min(_f(r["hider_wins"]) / c for r, c in zip(rows, comp))), 4),
            "eval": [{"iter": int(_f(r["iter"])), "wall_s": round(_f(r["wall_s"]), 1),
                      "hider_vs_scripted_win": _f(r["hider_vs_scripted_win"]),
                      "hider_vs_scripted_ret": round(_f(r["hider_vs_scripted_ret"]), 4),
                      "seeker_vs_scripted_win": _f(r["seeker_vs_scripted_win"]),
                      "seeker_vs_scripted_ret": round(_f(r["seeker_vs_scripted_ret"]), 4),
                      "selfplay_hider_win": _f(r["selfplay_hider_win"]),
                      "selfplay_captures": _f(r["selfplay_captures"]),
                      "selfplay_hider_ret": round(_f(r["selfplay_hider_ret"]), 4)} for r in ev],
            "per_iter": [_stats(r) for r in rows],
        }
    summary["training"] = tr
    bc = {}
    for team in ("hider", "seeker"):
        meta = _read_json(TRAIN_DIR / f"bc_{team}" / "bc_meta.json")
        if meta:
            bc[team] = meta
    summary["bc"] = bc


def collect_roles(summary: dict) -> None:
    """Collect every roles_*.json under data/analysis/roles (tag -> run summary)."""
    out: dict = {}
    if not ROLES_DIR.exists():
        return
    for path in sorted(ROLES_DIR.glob("roles_*.json")):
        roles = _read_json(path)
        if not roles:
            continue
        tag = path.stem.replace("roles_", "")
        entry = {"tag": tag, "run_dir": roles.get("run_dir"), "episodes": roles.get("episodes"), "teams": {}}
        for team, res in roles.get("teams", {}).items():
            if not res.get("assignments"):
                continue
            entry["teams"][team] = {
                "n_agents": res.get("n_agents"), "k": res.get("k"), "silhouette": res.get("silhouette"),
                "label_counts": res.get("label_counts"),
                "clusters": [{"cluster": c["cluster"], "label": c["label"], "n": c["n"],
                              "centroid": c["centroid"], "z": c["z"]} for c in res.get("clusters", [])],
                "slot_label_distribution": res.get("slot_label_distribution"),
            }
        out[tag] = entry
    if out:
        summary["roles"] = out
    creat = _read_json(ROOT / "data" / "analysis" / "creativity.json")
    if creat:
        summary["creativity"] = creat


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict = {"schema": "pedestrian_report_metrics_v1"}
    collect_training(summary)
    fig_training_curves(summary)
    comm = _read_json(EVAL_DIR / "final_matrix.json")
    nocomm = _read_json(EVAL_DIR / "final_matrix_nocomm.json")
    fig_eval_matrix(EVAL_DIR / "final_matrix.json", "eval_matrix.png", "radio ON", summary)
    fig_eval_matrix(EVAL_DIR / "final_matrix_nocomm.json", "eval_matrix_nocomm.png", "radio OFF", summary)
    fig_comm_ablation(comm, nocomm, summary)
    fig_elo(_read_json(TOURN_DIR / "tournament.json"), summary)
    fig_webots(summary)
    collect_roles(summary)
    out = ROOT / "report" / "metrics_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    figs = sorted(p.name for p in FIG_DIR.glob("*.png"))
    print(f"wrote {out}")
    print("figures:", ", ".join(figs))
    missing = [k for k in ("training", "eval_matrix", "tournament", "webots", "roles") if not summary.get(k)]
    if missing:
        print("sections missing (artifacts not generated yet):", ", ".join(missing))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
