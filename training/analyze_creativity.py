"""Creativity / tool-use statistics from the generated artifacts.

"Creativity" here is measured behaviourally as the team's *build and tool-use
repertoire*: how often and how diversely the agents use the environment's
constructive affordances (mortify blocks, stack props, deploy ramps/ladders,
climb ladders, jump ramps/obstacles, push/grab/drop props, send radio
messages).  Nothing is hand-coded per agent: every number is counted from
events, actions or the per-episode counters written by the rules engine.

Sources (missing sources are skipped with a warning):
  data/webots_runs/*/datasets/{hider,seeker}/steps.jsonl + episodes.csv
  data/datasets/*/episodes.csv + meta.json
  data/eval/final_matrix.json, data/eval/final_matrix_nocomm.json

Writes data/analysis/creativity.json.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "lib") not in sys.path:
    sys.path.insert(0, str(ROOT / "lib"))

from arena_common import spec as S  # noqa: E402

EVENT_TYPES = ["mortify", "deploy", "stack", "push", "grab", "drop", "ramp_jump", "ladder_climb",
               "blocked_attempt", "capture"]
PROP_EVENTS = ["mortify", "deploy", "stack", "push", "grab", "drop"]
EP_COUNTERS = ["mortify_casts", "stacks", "deployments", "ladder_climbs", "jumps", "ramp_jumps",
               "messages_sent", "messages_delivered"]


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _f(v, default=0.0):
    try:
        return float(v)
    except Exception:
        return default


def _mean(rows: list[dict], key: str):
    vals = [_f(r.get(key)) for r in rows if key in r]
    return round(float(np.mean(vals)), 4) if vals else None


def webots_section() -> dict:
    out: dict = {}
    runs_root = ROOT / "data" / "webots_runs"
    if not runs_root.exists():
        return out
    for run in sorted(p for p in runs_root.iterdir() if p.is_dir()):
        ep_csv = run / "episodes.csv"
        summary = run / "summary.json"
        if not ep_csv.exists() or not summary.exists():
            continue
        s = json.loads(summary.read_text(encoding="utf-8"))
        eps = _read_csv(ep_csv)
        # Count events and distinct prop types / prop indices per event type from the seeker JSONL
        # (both teams' JSONL rows carry the same events; use one to avoid double counting).
        jsonl = run / "datasets" / "hider" / "steps.jsonl"
        counts = {k: 0 for k in EVENT_TYPES}
        prop_types: dict[str, set] = {k: set() for k in PROP_EVENTS}
        prop_ids: dict[str, set] = {k: set() for k in PROP_EVENTS}
        steps_rows = 0
        if jsonl.exists():
            with open(jsonl, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    steps_rows += 1
                    row = json.loads(line)
                    for ev in row.get("events", []):
                        typ = ev.get("type")
                        if typ in counts:
                            counts[typ] += 1
                        if typ in prop_types:
                            if ev.get("prop_type") is not None:
                                prop_types[typ].add(str(ev["prop_type"]))
                            if ev.get("prop") is not None:
                                prop_ids[typ].add(int(ev["prop"]))
        n_ep = len(eps)
        out[run.name] = {
            "schema": s.get("schema"),
            "ok": s.get("ok"),
            "policies": {k: v.get("resolved") for k, v in (s.get("run", {}).get("policies") or {}).items()},
            "seed": (s.get("run", {}).get("seed")),
            "episodes": n_ep,
            "hider_wins": int(sum(1 for r in eps if r.get("winner") == "hider")),
            "seeker_wins": int(sum(1 for r in eps if r.get("winner") == "seeker")),
            "steps_rows": steps_rows,
            "event_totals": counts,
            "event_per_episode": {k: round(v / max(1, n_ep), 3) for k, v in counts.items()},
            "episode_counter_means": {k: _mean(eps, k) for k in EP_COUNTERS},
            "distinct_props_by_event": {k: len(v) for k, v in prop_ids.items()},
            "distinct_prop_types_by_event": {k: sorted(v) for k, v in prop_types.items() if v},
            "all_distinct_prop_types_touched": len(set().union(*prop_types.values())) if prop_types else 0,
        }
    return out


def fastenv_section() -> dict:
    out: dict = {}
    root = ROOT / "data" / "datasets"
    if not root.exists():
        return out
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        meta_p = d / "meta.json"
        eps = _read_csv(d / "episodes.csv")
        if not meta_p.exists() or not eps:
            continue
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        out[d.name] = {
            "schema": meta.get("schema"),
            "policies": {k: v.get("resolved") for k, v in meta.get("policies", {}).items()},
            "config": meta.get("config"),
            "episodes": len(eps),
            "hider_wins": int(sum(1 for r in eps if r.get("winner") == "hider")),
            "seeker_wins": int(sum(1 for r in eps if r.get("winner") == "seeker")),
            "decision_steps_per_team": meta.get("decision_steps"),
            "counter_means": {
                "captures": _mean(eps, "captures"),
                "mortify_casts": _mean(eps, "mortify_casts"),
                "stacks": _mean(eps, "stacks"),
                "deployments": _mean(eps, "deployments"),
                "ladder_climbs": _mean(eps, "ladder_climbs"),
                "jumps": _mean(eps, "jumps"),
                "ramp_jumps": _mean(eps, "ramp_jumps"),
                "messages_sent": _mean(eps, "messages_sent"),
                "messages_delivered": _mean(eps, "messages_delivered"),
            },
            "episodes_with_mortify": int(sum(1 for r in eps if _f(r.get("mortify_casts")) > 0)),
            "episodes_with_deploy": int(sum(1 for r in eps if _f(r.get("deployments")) > 0)),
            "episodes_with_stack": int(sum(1 for r in eps if _f(r.get("stacks")) > 0)),
            "episodes_with_ladder_climb": int(sum(1 for r in eps if _f(r.get("ladder_climbs")) > 0)),
            "episodes_with_ramp_jump": int(sum(1 for r in eps if _f(r.get("ramp_jumps")) > 0)),
            "episodes_with_messages": int(sum(1 for r in eps if _f(r.get("messages_sent")) > 0)),
        }
    return out


def matrix_section() -> dict:
    out: dict = {}
    for tag, name in (("comm", "final_matrix.json"), ("nocomm", "final_matrix_nocomm.json")):
        p = ROOT / "data" / "eval" / name
        if not p.exists():
            continue
        m = json.loads(p.read_text(encoding="utf-8"))
        rows = []
        for r in m.get("results", []):
            sm = r["summary"]
            rows.append({
                "hider": r["hider_name"], "seeker": r["seeker_name"],
                "episodes": sm.get("episodes"),
                "hider_win_rate": round(sm.get("hider_win_rate", 0.0), 4),
                "mean_captures": round(sm.get("mean_captures", 0.0), 4),
                "mean_mortify_casts": round(sm.get("mean_mortify_casts", 0.0), 4),
                "mean_stacks": round(sm.get("mean_stacks", 0.0), 4),
                "mean_deployments": round(sm.get("mean_deployments", 0.0), 4),
                "mean_ladder_climbs": round(sm.get("mean_ladder_climbs", 0.0), 4),
                "mean_jumps": round(sm.get("mean_jumps", 0.0), 4),
                "mean_ramp_jumps": round(sm.get("mean_ramp_jumps", 0.0), 4),
                "mean_messages_sent": round(sm.get("mean_messages_sent", 0.0), 4),
                "mean_messages_delivered": round(sm.get("mean_messages_delivered", 0.0), 4),
                "mean_seeker_blocked_attempts": round(sm.get("mean_seeker_blocked_attempts", 0.0), 4),
                "mean_conceal_steps": round(sm.get("mean_conceal_steps", 0.0), 4),
            })
        out[tag] = {"config": m.get("config"), "cells": rows}
    return out


def main() -> int:
    payload = {
        "schema": "pedestrian_creativity_v1",
        "definition": "Behavioural build/tool-use repertoire counted from rules-engine events and per-episode counters; no hand-coded roles or bonuses.",
        "webots": webots_section(),
        "fastenv": fastenv_section(),
        "eval_matrix": matrix_section(),
    }
    out = ROOT / "data" / "analysis" / "creativity.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[creativity] wrote {out}")
    for name, w in payload["webots"].items():
        print(f"  webots/{name}: eps={w['episodes']} hw={w['hider_wins']} events/ep={ {k: v for k, v in w['event_per_episode'].items() if v} }")
    for name, f in payload["fastenv"].items():
        print(f"  fastenv/{name}: eps={f['episodes']} hw={f['hider_wins']} counters={ {k: v for k, v in f['counter_means'].items() if v} }")
    for tag, m in payload["eval_matrix"].items():
        for c in m["cells"]:
            if c["hider"] in ("bc", "ppo_stage1", "ppo_sp") or c["seeker"] in ("bc", "ppo_stage1", "ppo_sp"):
                if c["mean_mortify_casts"] or c["mean_stacks"] or c["mean_deployments"] or c["mean_jumps"] or c["mean_messages_sent"]:
                    pass
        print(f"  matrix/{tag}: {len(m['cells'])} cells")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
