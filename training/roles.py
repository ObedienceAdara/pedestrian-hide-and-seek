"""Post-hoc emergent-role analysis from Webots per-team episode datasets.

Reads the datasets written by ``controllers/arena_supervisor`` for a Webots
run directory (``datasets/hider/ep_*.npz``, ``datasets/seeker/ep_*.npz`` plus
``datasets/hider/steps.jsonl`` for game events and ``episodes.csv``):

* every ``.npz`` holds the per-control-step global state vector ``gs`` (agent
  positions, layers, carry state, zone flags, prop state, phase) together with
  the two teams' masked actions and team rewards, so behaviour metrics can be
  derived without re-simulating;
* per (episode, agent) we compute motion / prop-interaction / hiding / radio
  metrics, then cluster agents *within each team* with KMeans on standardized
  features and attach human-readable role labels post hoc from the cluster
  centroids relative to the team mean (z-scores).  Labels describe observed
  behaviour only; no role is assigned during play.

Outputs (under ``--out``):
  roles[_<tag>].json              centroids, labels, silhouette, slot-label distributions
  agent_metrics[_<tag>].csv       one row per (episode, agent) with features + cluster/label
  roles[_<tag>]_hider.png / _seeker.png   PCA scatter of agents coloured by cluster

Labels are heuristic descriptions of cluster centroids (raw thresholds, with
team z-scores as secondary evidence).  They are assigned after clustering and
never used during play.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "lib") not in sys.path:
    sys.path.insert(0, str(ROOT / "lib"))

from arena_common import spec as S  # noqa: E402

AGENT_STRIDE = 12
PROP_BASE = S.N_AGENTS * AGENT_STRIDE
GLOBAL_BASE = PROP_BASE + S.N_PROPS * 10
TEAM_BASE = {"hider": 0, "seeker": S.N_HIDERS}

HIDER_FEATURES = ["path_len", "mean_speed", "still_frac", "zone_frac", "loft_frac", "carry_frac",
                  "prop_ops", "mortify", "jumps", "climbs", "msg_rate", "close_frac"]
SEEKER_FEATURES = ["path_len", "mean_speed", "still_frac", "zone_frac", "loft_frac", "carry_frac",
                   "prop_ops", "blocked", "jumps", "ramp_jumps", "climbs", "msg_rate", "close_frac",
                   "captures"]
FEATURES = {"hider": HIDER_FEATURES, "seeker": SEEKER_FEATURES}


def _events_by_step(jsonl_path: Path) -> dict[tuple[int, int], list[dict]]:
    out: dict[tuple[int, int], list[dict]] = {}
    if not jsonl_path.exists():
        return out
    with open(jsonl_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            key = (int(row["ep"]), int(row["step"]))
            if key not in out:
                out[key] = row.get("events", [])
    return out


def _team_sizes(episodes_csv: Path) -> dict[int, tuple[int, int]]:
    out: dict[int, tuple[int, int]] = {}
    if not episodes_csv.exists():
        return out
    with open(episodes_csv, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            out[int(float(row["episode_id"]))] = (int(float(row["hiders"])), int(float(row["seekers"])))
    return out


def compute_team_metrics(run_dir: Path, team: str, sizes: dict[int, tuple[int, int]],
                         events: dict[tuple[int, int], list[dict]]) -> list[dict]:
    ds_dir = run_dir / "datasets" / team
    files = sorted(ds_dir.glob("ep_*.npz"))
    base = TEAM_BASE[team]
    opp_base = TEAM_BASE["seeker" if team == "hider" else "hider"]
    rows: list[dict] = []
    for f in files:
        ep = int(f.stem.split("_")[1])
        with np.load(f, allow_pickle=False) as z:
            gs = np.asarray(z["gs"], dtype=np.float64)
            actions = np.asarray(z["actions"], dtype=np.int64)
        T = gs.shape[0]
        if T == 0:
            continue
        nh, ns = sizes.get(ep, (S.N_HIDERS, S.N_SEEKERS))
        count = nh if team == "hider" else ns
        opp_count = ns if team == "hider" else nh
        # Events attributed to agents (events are identical in both teams' JSONL).
        per_agent_ev: dict[int, dict[str, int]] = {}
        for step in range(T):
            for ev in events.get((ep, step), []):
                typ = str(ev.get("type", ""))
                if typ == "capture":
                    # capture(hider, seeker): count for the seeker, and mark the hider as captured.
                    sk = ev.get("seeker")
                    if sk is not None and 0 <= int(sk) < S.N_AGENTS:
                        per_agent_ev.setdefault(int(sk), {}).setdefault("capture", 0)
                        per_agent_ev[int(sk)]["capture"] += 1
                    continue
                ag = ev.get("agent")
                if ag is None or not (0 <= int(ag) < S.N_AGENTS):
                    continue
                d = per_agent_ev.setdefault(int(ag), {})
                d[typ] = d.get(typ, 0) + 1
        for k in range(count):
            i = base + k
            ag = gs[:, i * AGENT_STRIDE:(i + 1) * AGENT_STRIDE]
            x = ag[:, 0] * S.HALF
            y = ag[:, 1] * S.HALF
            alive = ag[:, 4] > 0.5
            layer = ag[:, 5] > 0.5
            carry = ag[:, 6] > 0.0
            jump = ag[:, 9] > 0.0
            climb = ag[:, 10] > 0.0
            in_zone = ag[:, 11] > 0.5
            if alive.sum() == 0:
                continue
            dx = np.diff(x)
            dy = np.diff(y)
            layer_change = layer[1:] != layer[:-1]
            disp = np.where(layer_change, 0.0, np.hypot(dx, dy))
            # Displacement counts as walking only while alive at both ends.
            walk_ok = alive[1:] & alive[:-1]
            disp = np.where(walk_ok, disp, 0.0)
            path_len = float(disp.sum())
            active_steps = int(alive.sum())
            # Opponent distance per step (nearest alive opponent, same layer preferred).
            opp_d = np.full(T, np.nan)
            for s in range(T):
                best = None
                for j in range(opp_count):
                    oj = opp_base + j
                    if gs[s, oj * AGENT_STRIDE + 4] < 0.5:
                        continue
                    if abs(gs[s, oj * AGENT_STRIDE + 5] - ag[s, 5]) > 0.5:
                        continue
                    d = np.hypot(gs[s, oj * AGENT_STRIDE] * S.HALF - x[s],
                                 gs[s, oj * AGENT_STRIDE + 1] * S.HALF - y[s])
                    if best is None or d < best:
                        best = d
                if best is not None:
                    opp_d[s] = best
            close = (opp_d <= 0.65) & alive
            a = actions[:, k, :]
            ev_a = per_agent_ev.get(i, {})
            grabs = ev_a.get("grab", 0)
            drops = ev_a.get("drop", 0)
            deploys = ev_a.get("deploy", 0)
            stacks = ev_a.get("stack", 0)
            pushes = ev_a.get("push", 0)
            climbs = ev_a.get("ladder_climb", 0)
            ramp_jumps = ev_a.get("ramp_jump", 0)
            mortify = ev_a.get("mortify", 0)
            blocked = ev_a.get("blocked_attempt", 0)
            captures = ev_a.get("capture", 0) if team == "seeker" else 0
            captured = 1.0 if (team == "hider" and (not alive[-1])) else 0.0
            row = {
                "episode": ep, "team": team, "slot": k, "agent": i,
                "name": f"{team}_{k + 1}",
                "alive_steps": active_steps,
                "path_len": round(path_len, 3),
                "mean_speed": round(path_len / max(1e-9, active_steps * S.DT), 4),
                "still_frac": round(float((disp <= 0.02).sum() / max(1, len(disp))), 4),
                "zone_frac": round(float((in_zone & alive).sum() / active_steps), 4),
                "loft_frac": round(float((layer & alive).sum() / active_steps), 4),
                "carry_frac": round(float((carry & alive).sum() / active_steps), 4),
                "jump_frac": round(float((jump & alive).sum() / active_steps), 4),
                "jumps": int(jump.sum() > 0) + int(ramp_jumps),
                "raw_jump_steps": int(jump.sum()),
                "climb_steps": int(climb.sum()),
                "prop_ops": int(grabs + drops + stacks + pushes),
                "grabs": int(grabs), "drops": int(drops), "deploys": int(deploys), "stacks": int(stacks),
                "pushes": int(pushes), "blocked": int(blocked), "mortify": int(mortify),
                "climbs": int(climbs), "ramp_jumps": int(ramp_jumps), "captures": int(captures),
                "captured": int(captured),
                "msg_rate": round(float((a[:, 3] != 0).mean()), 4),
                "interact_rate": round(float((a[:, 1] != 0).mean()), 4),
                "close_frac": round(float(close.sum() / active_steps), 4),
                "mean_opp_dist": round(float(np.nanmean(opp_d)) if np.isfinite(opp_d).any() else 9.0, 3),
            }
            rows.append(row)
    return rows


def _label_hider(z: dict[str, float], c: dict[str, float]) -> str:
    """Post-hoc label from the cluster centroid (raw values c, team z-scores z)."""
    if c["loft_frac"] >= 0.2 or c["climbs"] >= 1.0:
        return "loft_denizen"
    if c["prop_ops"] >= 3.0 and c["carry_frac"] >= 0.15:
        return "fortifier"
    if c["mortify"] >= 2.0 or (z["mortify"] >= 0.8 and c["mortify"] >= 1.0):
        return "mortifier"
    if c["zone_frac"] >= 0.25 and c["mean_speed"] <= 0.06 and c["path_len"] < 6.0:
        return "corner_camper"
    if z["path_len"] >= 0.8 or c["path_len"] >= 6.0:
        return "runner"
    if c["zone_frac"] >= 0.25:
        return "zone_holder"
    return "wanderer"


def _label_seeker(z: dict[str, float], c: dict[str, float]) -> str:
    if c["loft_frac"] >= 0.2 or c["climbs"] >= 1.0:
        return "climber"
    if c["blocked"] >= 0.5 or (c["prop_ops"] >= 3.0 and z["prop_ops"] >= 0.5 and z["path_len"] < 0.9):
        return "breacher"
    if c["captures"] >= 0.4 and c["close_frac"] >= 0.2:
        return "chaser"
    if c["captures"] >= 0.5:
        return "closer"
    if z["path_len"] >= 0.6:
        return "sweeper"
    if c["prop_ops"] >= 2.0:
        return "prop_handler"
    if c["mean_speed"] <= 0.045:
        return "loiterer"
    return "patroller"


LABELERS = {"hider": _label_hider, "seeker": _label_seeker}


def cluster_team(rows: list[dict], team: str, k: int, seed: int) -> dict:
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    feats = FEATURES[team]
    X = np.array([[float(r[f]) for f in feats] for r in rows], dtype=np.float64)
    n = X.shape[0]
    k_eff = int(max(1, min(k, n)))
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X) if n > 1 else X * 0.0
    if k_eff == 1:
        labels = np.zeros(n, dtype=int)
        centers_s = np.zeros((1, len(feats)))
    else:
        km = KMeans(n_clusters=k_eff, n_init=10, random_state=seed)
        labels = km.fit_predict(Xs)
        centers_s = km.cluster_centers_
    sil = None
    if k_eff > 1 and k_eff < n:
        try:
            sil = round(float(silhouette_score(Xs, labels)), 4)
        except Exception:
            sil = None
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std_safe = np.where(std > 1e-9, std, 1.0)
    clusters = []
    used_labels: dict[str, int] = {}
    cluster_label: dict[int, str] = {}
    for c in range(k_eff):
        mask = labels == c
        if not mask.any():
            continue
        centroid = {f: round(float(v), 4) for f, v in zip(feats, X[mask].mean(axis=0))}
        z = {f: round(float((X[mask, j].mean() - mean[j]) / std_safe[j]), 3) for j, f in enumerate(feats)}
        raw = LABELERS[team](z, centroid)
        cnt = used_labels.get(raw, 0) + 1
        used_labels[raw] = cnt
        label = raw if cnt == 1 else f"{raw}_{cnt}"
        cluster_label[c] = label
        clusters.append({"cluster": int(c), "label": label, "n": int(mask.sum()),
                         "centroid": centroid, "z": z})
    # PCA coordinates (2-D) for plotting.
    if n >= 2:
        pca = PCA(n_components=2, random_state=0)
        coords = pca.fit_transform(Xs)
        var = [round(float(v), 4) for v in pca.explained_variance_ratio_]
    else:
        coords = np.zeros((n, 2))
        var = [0.0, 0.0]
    assign = []
    for i, r in enumerate(rows):
        a = dict(r)
        a["cluster"] = int(labels[i])
        a["label"] = cluster_label.get(int(labels[i]), "unclustered")
        a["pca_x"] = round(float(coords[i, 0]), 4)
        a["pca_y"] = round(float(coords[i, 1]), 4)
        assign.append(a)
    label_counts: dict[str, int] = {}
    for a in assign:
        label_counts[a["label"]] = label_counts.get(a["label"], 0) + 1
    return {
        "team": team, "features": feats, "n_agents": int(n), "k": int(k_eff), "silhouette": sil,
        "pca_explained_variance": var, "feature_mean": {f: round(float(v), 4) for f, v in zip(feats, mean)},
        "feature_std": {f: round(float(v), 4) for f, v in zip(feats, std)},
        "clusters": clusters, "label_counts": label_counts,
        "slot_label_distribution": _slot_distribution(assign),
        "assignments": assign,
    }


def _slot_distribution(assignments: list[dict]) -> dict:
    out: dict[str, dict[str, int]] = {}
    for a in assignments:
        key = a["name"]
        d = out.setdefault(key, {})
        d[a["label"]] = d.get(a["label"], 0) + 1
    return {k: dict(sorted(v.items(), key=lambda kv: -kv[1])) for k, v in sorted(out.items())}


def plot_team(team_res: dict, path: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False
    asg = team_res["assignments"]
    if not asg:
        return False
    labels = sorted({a["label"] for a in asg})
    colors = plt.cm.tab10(np.linspace(0, 1, max(10, len(labels))))[:len(labels)]
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=130)
    for lab, col in zip(labels, colors):
        pts = [a for a in asg if a["label"] == lab]
        ax.scatter([p["pca_x"] for p in pts], [p["pca_y"] for p in pts], s=42, color=col, alpha=0.8,
                   edgecolor="white", linewidth=0.5, label=f"{lab} (n={len(pts)})")
    var = team_res["pca_explained_variance"]
    ax.set_xlabel(f"PC1 ({var[0] * 100:.0f}% var)")
    ax.set_ylabel(f"PC2 ({var[1] * 100:.0f}% var)")
    ax.set_title(f"{team_res['team']} post-hoc roles (KMeans k={team_res['k']}, silhouette={team_res['silhouette']})")
    ax.legend(fontsize=7, loc="best", frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", default="data/webots_runs/final_showcase")
    ap.add_argument("--out", default="data/analysis/roles")
    ap.add_argument("--tag", default="", help="suffix for roles_<tag>.json / agent_metrics_<tag>.csv / roles_<tag>_<team>.png")
    ap.add_argument("--k-hider", type=int, default=3)
    ap.add_argument("--k-seeker", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--figures", default="report/figures")
    args = ap.parse_args(argv)

    run_dir = Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = ROOT / run_dir
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    events = _events_by_step(run_dir / "datasets" / "hider" / "steps.jsonl")
    sizes = _team_sizes(run_dir / "episodes.csv")
    result: dict = {"schema": "pedestrian_roles_v1", "run_dir": str(run_dir), "teams": {}}
    all_rows: list[dict] = []
    for team, k in (("hider", args.k_hider), ("seeker", args.k_seeker)):
        rows = compute_team_metrics(run_dir, team, sizes, events)
        if not rows:
            print(f"[roles] no dataset rows for team {team} under {run_dir}")
            result["teams"][team] = {"team": team, "n_agents": 0, "assignments": [], "clusters": [],
                                     "label_counts": {}, "slot_label_distribution": {}}
            continue
        res = cluster_team(rows, team, k, args.seed)
        result["teams"][team] = res
        all_rows.extend(res["assignments"])
        suffix = f"_{args.tag}" if args.tag else ""
        plot_team(res, (Path(args.figures) if Path(args.figures).is_absolute() else ROOT / args.figures)
                  / f"roles{suffix}_{team}.png")
        print(f"[roles] {team}: n={res['n_agents']} k={res['k']} silhouette={res['silhouette']} "
              f"labels={res['label_counts']}", flush=True)
        for c in res["clusters"]:
            print(f"   cluster {c['cluster']} -> {c['label']:<16} n={c['n']:3d} "
                  + " ".join(f"{f}={c['centroid'][f]:.2f}" for f in res["features"][:7]), flush=True)
    result["episodes"] = sorted({r["episode"] for r in all_rows})
    json_name = f"roles_{args.tag}.json" if args.tag else "roles.json"
    csv_name = f"agent_metrics_{args.tag}.csv" if args.tag else "agent_metrics.csv"
    result["tag"] = args.tag
    (out_dir / json_name).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if all_rows:
        cols = ["episode", "team", "slot", "agent", "name", "cluster", "label", "pca_x", "pca_y",
                "alive_steps", "path_len", "mean_speed", "still_frac", "zone_frac", "loft_frac", "carry_frac",
                "jump_frac", "jumps", "climb_steps", "prop_ops", "grabs", "drops", "deploys", "stacks",
                "pushes", "blocked", "mortify", "climbs", "ramp_jumps", "captures", "captured",
                "msg_rate", "interact_rate", "close_frac", "mean_opp_dist"]
        with open(out_dir / csv_name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(all_rows)
    print(f"[roles] wrote {out_dir / json_name} ({len(all_rows)} agent-episodes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
