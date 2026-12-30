"""Pedestrian hide-seek-build-breach arena supervisor (Webots visual front-end).

Physics-lite design
-------------------
All game rules (movement, collisions, grabbing / dropping / stacking / pushing
props, ramp jumps, ladder climbs, mortify locks, line-of-sight, capture,
partial observability, radio range) live in the shared deterministic 2D
``arena_common.core.ArenaCore`` that is also used by the vectorised training
environment.  This supervisor is a *visual / dataset front-end*:

* it verifies the loaded world (5 hiders + 5 seekers, 16 props, fixed walls),
* runs one ``ArenaCore`` instance and the two team policies (``scripted``,
  ``random``, ``passive`` or an exported NumPy GRU actor ``.npz``),
* teleports the ten stock ``Pedestrian`` PROTO instances every 25 ms basic
  step (root translation / rotation and the 13 hidden joint-angle fields,
  interpolated between control steps so limbs and roots move smoothly),
* moves the 16 prop solids the same way (carry hover handled by the core),
* writes per-team datasets (``hider`` and ``seeker`` kept separate: JSONL
  step logs plus per-episode ``.npz`` tensors) and a ``summary.json``.

Environment configuration (all optional):
  ARENA_RUN_DIR            output directory (default <project>/data/webots_runs/<timestamp>)
  ARENA_EPISODES           number of episodes to play (default 1; 0 = smoke/idle)
  ARENA_SEED               base RNG seed (default 0)
  ARENA_TEAM_SIZES         "5,5" | "random" | "nh,ns;nh,ns;..." cycled per episode (default "5,5")
  ARENA_HIDER_POLICY       "scripted" | "random" | "mixed_random" | "passive" | path / id of .npz
  ARENA_SEEKER_POLICY      same vocabulary (default "scripted")
  ARENA_COMM               "1" (default) or "0" (radio disabled for both teams)
  ARENA_DETERMINISTIC      "1" (default, argmax) or "0" (sample actions)
  ARENA_RANDOMIZE          "1" (default) or "0" (no spawn / prop jitter)
  ARENA_MAX_STEPS          control steps per episode (default 320 = 80 s)
  ARENA_SMOOTH             "1" (default) interpolate poses over the 10 basic steps
  ARENA_SAVE_DATASETS      "1" (default) or "0"
  ARENA_SAVE_NPZ           "1" (default) or "0" per-episode observation tensors
  ARENA_SMOKE_SECONDS      smoke duration in simulated seconds (no full episodes)
  ARENA_SMOKE_REPORT       JSON summary path for smoke mode (default <run_dir>/summary.json)
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from controller import Supervisor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LIB_DIR = PROJECT_ROOT / "lib"
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

from arena_common import spec as S  # noqa: E402
from arena_common.core import ArenaCore, wrap_angle  # noqa: E402
from arena_common.policy_runtime import NumpyPolicy, random_action  # noqa: E402
from arena_common.scripted import ScriptedPolicy  # noqa: E402

SCHEMA = "pedestrian_arena_webots_run_v1"
ROOT_Z = 1.27                       # stock Pedestrian root height (pelvis) above its floor
HIDDEN_Z = -8.0                     # unused slots are parked under the floor
CYCLE_DISTANCE = 0.22               # metres walked per 1/8 gait cycle (stock controller)
JOINT_NAMES = [
    "leftArmAngle", "leftLowerArmAngle", "leftHandAngle",
    "rightArmAngle", "rightLowerArmAngle", "rightHandAngle",
    "leftLegAngle", "leftLowerLegAngle", "leftFootAngle",
    "rightLegAngle", "rightLowerLegAngle", "rightFootAngle",
    "headAngle",
]
# Empirical walking gait copied from Webots' stock pedestrian controller.
WALK_ANGLES = np.array([
    [-0.52, -0.15, 0.58, 0.7, 0.52, 0.17, -0.36, -0.74],
    [0.0, -0.16, -0.7, -0.38, -0.47, -0.3, -0.58, -0.21],
    [0.12, 0.0, 0.12, 0.2, 0.0, -0.17, -0.25, 0.0],
    [0.52, 0.17, -0.36, -0.74, -0.52, -0.15, 0.58, 0.7],
    [-0.47, -0.3, -0.58, -0.21, 0.0, -0.16, -0.7, -0.38],
    [0.0, -0.17, -0.25, 0.0, 0.12, 0.0, 0.12, 0.2],
    [-0.55, -0.85, -1.14, -0.7, -0.56, 0.12, 0.24, 0.4],
    [1.4, 1.58, 1.71, 0.49, 0.84, 0.0, 0.14, 0.26],
    [0.07, 0.07, -0.07, -0.36, 0.0, 0.0, 0.32, -0.07],
    [-0.56, 0.12, 0.24, 0.4, -0.55, -0.85, -1.14, -0.7],
    [0.84, 0.0, 0.14, 0.26, 1.4, 1.58, 1.71, 0.49],
    [0.0, 0.0, 0.42, -0.07, 0.07, 0.07, -0.07, -0.36],
    [0.18, 0.09, 0.0, 0.09, 0.18, 0.09, 0.0, 0.09],
], dtype=float)
HEIGHT_OFFSETS = np.array([-0.02, 0.04, 0.08, -0.03, -0.02, 0.04, 0.08, -0.03], dtype=float)
MASK_SIZES = {"move": S.NUM_MOVE_ACTIONS, "interact": S.NUM_INTERACT_ACTIONS,
              "target": S.NUM_TARGET_ACTIONS, "msg": S.NUM_MSG_TOKENS}
ROBOT_RE = re.compile(r"^(hider|seeker)_\d+$")
TEAM_BASE = {"hider": 0, "seeker": S.N_HIDERS}


# --------------------------------------------------------------------------- helpers
def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(float(raw))
    except ValueError:
        return default


def _node_name(node) -> str | None:
    try:
        field = node.getField("name")
        if field is not None:
            return str(field.getSFString())
    except Exception:
        pass
    try:
        return node.getDef()
    except Exception:
        return None


def _resolve_run_dir(raw: str) -> Path:
    raw = (raw or "").strip()
    if not raw:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        return PROJECT_ROOT / "data" / "webots_runs" / f"run_{stamp}"
    path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def parse_team_sizes(raw: str):
    raw = (raw or "").strip().lower()
    if raw in ("", "random"):
        return "random"
    out: list[tuple[int, int]] = []
    for part in raw.split(";"):
        part = part.strip()
        if not part:
            continue
        a, b = part.split(",")
        nh, ns = int(a), int(b)
        if not (S.TEAM_SIZE_MIN <= nh <= S.TEAM_SIZE_MAX and S.TEAM_SIZE_MIN <= ns <= S.TEAM_SIZE_MAX):
            raise ValueError(f"team sizes out of range: {part!r}")
        out.append((nh, ns))
    if not out:
        return "random"
    return out


def lerp_angle(a: float, b: float, t: float) -> float:
    d = wrap_angle(b - a)
    return a + d * t


# --------------------------------------------------------------------------- team policy
class TeamPolicy:
    """One team's action source: scripted / random / passive / mixed_random / neural .npz."""

    def __init__(self, role: str, identifier: str, comm: bool = True, deterministic: bool = True, seed: int = 0):
        self.role = role
        self.identifier = str(identifier).strip()
        self.comm = bool(comm)
        self.deterministic = bool(deterministic)
        self.seed = int(seed)
        self.base = TEAM_BASE[role]
        self.path: str | None = None
        self.error: str | None = None
        self.model: NumpyPolicy | None = None
        if self.identifier in ("scripted", "random", "mixed_random", "passive"):
            self.kind = self.identifier
        else:
            self.kind = "neural"
            try:
                self.path = self._resolve(self.identifier)
                self.model = NumpyPolicy(self.path, role=role, comm=comm, deterministic=deterministic,
                                         seed=seed * 9176 + (1 if role == "hider" else 2))
            except Exception as exc:  # fall back to passive, surfaced in summary warnings
                self.error = f"{type(exc).__name__}: {exc}"
                self.kind = "passive"
                self.model = None
        self.label = self._label()
        self.scripted: ScriptedPolicy | None = None
        self.rng = np.random.default_rng(seed)
        self.reset(0)

    @staticmethod
    def _resolve(ident: str) -> str:
        candidates = [Path(ident), PROJECT_ROOT / ident,
                      PROJECT_ROOT / "data" / "policies" / ident,
                      PROJECT_ROOT / "data" / "policies" / (ident + ".npz"),
                      PROJECT_ROOT / ident if ident.endswith(".npz") else PROJECT_ROOT / (ident + ".npz")]
        for c in candidates:
            if c.exists() and c.is_file():
                return str(c.resolve())
        raise FileNotFoundError(f"policy not found: {ident}")

    def _label(self) -> str:
        if self.kind == "neural" and self.model is not None:
            return f"neural:{self.model.name}:{Path(self.path).name}"
        if self.error:
            return f"passive(fallback:{self.identifier})"
        return self.kind

    def reset(self, ep: int) -> None:
        self.ep = int(ep)
        seed = self.seed * 1000003 + ep * 7919 + (11 if self.role == "hider" else 29)
        if self.kind == "scripted":
            self.scripted = ScriptedPolicy(self.role)
        elif self.kind in ("random", "mixed_random"):
            self.rng = np.random.default_rng(seed)
        elif self.kind == "neural" and self.model is not None:
            self.model.reset(1)
            self.model.rng = np.random.default_rng(seed)

    def act(self, core: ArenaCore):
        zeros = lambda: np.zeros(S.N_AGENTS, dtype=np.int64)  # noqa: E731
        if self.kind == "passive":
            return zeros(), zeros(), zeros(), zeros()
        if self.kind == "scripted":
            m, it, ta, ms = self.scripted.act(core)
            return (np.asarray(m, dtype=np.int64), np.asarray(it, dtype=np.int64),
                    np.asarray(ta, dtype=np.int64), np.asarray(ms, dtype=np.int64))
        if self.kind in ("random", "mixed_random"):
            m, it, ta, ms = zeros(), zeros(), zeros(), zeros()
            if self.kind == "mixed_random" and self.rng.random() > 0.35:
                return m, it, ta, ms
            count = core.team_size[0] if self.role == "hider" else core.team_size[1]
            for k in range(count):
                i = self.base + k
                m[i], it[i], ta[i], ms[i] = random_action(core, i, self.rng,
                                                          msg_prob=0.2 if self.role == "hider" else 0.1)
            return m, it, ta, ms
        # neural
        self.model.ensure_batch(1)
        m, it, ta, ms = self.model.act_cores([core])[0]
        return (np.asarray(m, dtype=np.int64), np.asarray(it, dtype=np.int64),
                np.asarray(ta, dtype=np.int64), np.asarray(ms, dtype=np.int64))


# --------------------------------------------------------------------------- recorder
class EpisodeRecorder:
    """Separate per-team dataset capture for one episode."""

    def __init__(self, run_dir: Path, ep: int, seed: int, save_npz: bool, jsonl_handles: dict):
        self.ep = ep
        self.seed = seed
        self.save_npz = save_npz
        self.jsonl = jsonl_handles
        self.data: dict[str, dict] = {}
        for team in S.TEAMS:
            self.data[team] = {
                "obs": [], "move": [], "interact": [], "target": [], "msg": [],
                "can_act": [], "actions": [], "reward": [], "gs": [],
            }

    def add_state(self, core: ArenaCore) -> None:
        gs = core.global_state()
        for team in S.TEAMS:
            base = TEAM_BASE[team]
            d = self.data[team]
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
            d["obs"].append(obs)
            for h in MASK_SIZES:
                d[h].append(masks[h])
            d["can_act"].append(can)
            d["gs"].append(gs)

    def add_result(self, core: ArenaCore, res: dict) -> None:
        move, interact, target, msg = core._last_actions
        step = int(res["step"])
        events = res.get("events", [])
        for team in S.TEAMS:
            base = TEAM_BASE[team]
            d = self.data[team]
            acts = np.zeros((5, 4), dtype=np.int16)
            compact = []
            for k in range(5):
                i = base + k
                acts[k] = (int(move[i]), int(interact[i]), int(target[i]), int(msg[i]))
                compact.append([int(move[i]), int(interact[i]), int(target[i]), int(msg[i])])
            d["actions"].append(acts)
            d["reward"].append(float(res["rewards"][team]))
            fh = self.jsonl.get(team)
            if fh is not None:
                row = {"ep": self.ep, "seed": self.seed, "step": step,
                       "phase": "prepare" if step < S.PREP_STEPS else "seek",
                       "team": team, "actions": compact,
                       "reward": {"hider": float(res["rewards"]["hider"]), "seeker": float(res["rewards"]["seeker"])},
                       "events": events}
                fh.write(json.dumps(row, separators=(",", ":")) + "\n")

    def finalize(self, core: ArenaCore, out_dir: Path | None) -> list[str]:
        files: list[str] = []
        # Pad to a fixed T so tensors always have identical time length.
        T = len(self.data["hider"]["obs"])
        for team in S.TEAMS:
            d = self.data[team]
            for fh in [self.jsonl.get(team)]:
                if fh is not None:
                    fh.flush()
            if out_dir is None or not self.save_npz or T == 0:
                continue
            out = out_dir / team
            out.mkdir(parents=True, exist_ok=True)
            path = out / f"ep_{self.ep:03d}.npz"
            np.savez(
                path,
                obs=np.stack(d["obs"]).astype(np.float32),
                move=np.stack(d["move"]).astype(np.uint8),
                interact=np.stack(d["interact"]).astype(np.uint8),
                target=np.stack(d["target"]).astype(np.uint8),
                msg=np.stack(d["msg"]).astype(np.uint8),
                can_act=np.stack(d["can_act"]).astype(bool),
                actions=np.stack(d["actions"]).astype(np.int16),
                reward=np.asarray(d["reward"], dtype=np.float32),
                gs=np.stack(d["gs"]).astype(np.float32),
                team=np.asarray(team),
            )
            files.append(str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else str(path))
        return files


# --------------------------------------------------------------------------- supervisor
class ArenaSupervisor:
    def __init__(self, supervisor: Supervisor):
        self.sv = supervisor
        self.timestep = int(self.sv.getBasicTimeStep())
        self.wall_start = time.time()
        self.start_time = float(self.sv.getTime() or 0.0)
        self.warnings: list[str] = []
        self.missing_actions = 0
        self.episode_records: list[dict] = []
        self.basic_steps_total = 0
        self.control_steps_total = 0
        self.dataset_files: list[str] = []

        # ---- configuration -------------------------------------------------
        self.episodes = _env_int("ARENA_EPISODES", 1)
        self.smoke_seconds = _env_float("ARENA_SMOKE_SECONDS", 0.0)
        self.smoke_report = os.environ.get("ARENA_SMOKE_REPORT", "").strip()
        self.seed = _env_int("ARENA_SEED", S.DEFAULT_SEED)
        self.team_size_mode = parse_team_sizes(os.environ.get("ARENA_TEAM_SIZES", "5,5"))
        self.hider_id = os.environ.get("ARENA_HIDER_POLICY", "scripted").strip() or "scripted"
        self.seeker_id = os.environ.get("ARENA_SEEKER_POLICY", "scripted").strip() or "scripted"
        self.comm = _env_bool("ARENA_COMM", True)
        self.deterministic = _env_bool("ARENA_DETERMINISTIC", True)
        self.randomize = _env_bool("ARENA_RANDOMIZE", True)
        self.max_steps = max(1, min(S.TOTAL_STEPS, _env_int("ARENA_MAX_STEPS", S.TOTAL_STEPS)))
        self.smooth = _env_bool("ARENA_SMOOTH", True)
        self.save_datasets = _env_bool("ARENA_SAVE_DATASETS", True)
        self.save_npz = _env_bool("ARENA_SAVE_NPZ", True)
        self.run_dir = _resolve_run_dir(os.environ.get("ARENA_RUN_DIR", ""))
        self.run_dir.mkdir(parents=True, exist_ok=True)

        # ---- per-episode team sizes ---------------------------------------
        self.team_sizes_ep: list[tuple[int, int]] = []
        if self.team_size_mode == "random":
            rng = np.random.default_rng(self.seed * 100003 + 17)
            for _ in range(max(1, self.episodes)):
                self.team_sizes_ep.append((int(rng.integers(S.TEAM_SIZE_MIN, S.TEAM_SIZE_MAX + 1)),
                                           int(rng.integers(S.TEAM_SIZE_MIN, S.TEAM_SIZE_MAX + 1))))
        else:
            for ep in range(max(1, self.episodes)):
                self.team_sizes_ep.append(self.team_size_mode[ep % len(self.team_size_mode)])

        # ---- policies ------------------------------------------------------
        self.hider_policy = TeamPolicy("hider", self.hider_id, comm=self.comm, deterministic=self.deterministic,
                                       seed=self.seed)
        self.seeker_policy = TeamPolicy("seeker", self.seeker_id, comm=self.comm, deterministic=self.deterministic,
                                        seed=self.seed)
        for pol in (self.hider_policy, self.seeker_policy):
            if pol.error:
                self.warnings.append(f"{pol.role} policy '{pol.identifier}' failed to load ({pol.error}); using passive")
        if not self.comm:
            self.warnings.append("radio/comm disabled for both teams (--no-comm)")
        if self.max_steps < S.TOTAL_STEPS:
            self.warnings.append(f"ARENA_MAX_STEPS={self.max_steps} < {S.TOTAL_STEPS}: episodes are truncated")

        # ---- core / world --------------------------------------------------
        self.core = ArenaCore(seed=self.seed, comm=self.comm, randomize=self.randomize)
        self.world = self._scan_world()
        self.world_ok = bool(self.world.get("ok"))
        self._bind_nodes()
        self.walk_phase = np.zeros(S.N_AGENTS, dtype=float)
        self.last_core_xy = [(float(self.core.x[i]), float(self.core.y[i])) for i in range(S.N_AGENTS)]
        self.last_core_layer = [int(self.core.layer[i]) for i in range(S.N_AGENTS)]
        self.prev_snapshot = None
        self.captured_joints = np.zeros(13, dtype=float)
        self.captured_joints[0] = -2.4
        self.captured_joints[3] = -2.4
        self.carry_joints = np.zeros(13, dtype=float)
        self.carry_joints[0] = -1.05
        self.carry_joints[1] = -0.45
        self.carry_joints[3] = -1.05
        self.carry_joints[4] = -0.45
        self.jump_joints = np.zeros(13, dtype=float)
        self.jump_joints[0] = -2.2
        self.jump_joints[3] = -2.2
        self.jump_joints[6] = -0.9
        self.jump_joints[7] = 1.2
        self.jump_joints[9] = 0.5
        self.jump_joints[10] = 0.6

    # ------------------------------------------------------------- world scan
    def _scan_world(self) -> dict:
        out: dict = {"schema": "pedestrian_world_scan_v1"}
        try:
            root = self.sv.getRoot()
            children = root.getField("children")
            names: list[str] = []
            for i in range(children.getCount()):
                try:
                    node = children.getMFNode(i)
                except Exception:
                    continue
                name = _node_name(node)
                if name:
                    names.append(name)
            robots = sorted(n for n in names if ROBOT_RE.match(n))
            out.update({
                "names": names,
                "pedestrians": robots,
                "hiders": [n for n in robots if n.startswith("hider_")],
                "seekers": [n for n in robots if n.startswith("seeker_")],
                "props": sorted(n for n in names if n.startswith("prop_")),
                "fixed_obstacles": sorted(n for n in names if n.startswith("env_")),
                "markers": sorted(n for n in names if n.startswith("marker_")),
                "hiding_zone_markers": sorted(n for n in names if n.startswith("marker_hiding_zone_")),
                "pedestrian_root_ok": 0,
                "pedestrian_joint_fields": {},
                "prop_nodes": [],
                "missing_prop_defs": [],
            })
            # Probe the PROTO handles the supervisor is going to drive.
            root_ok = 0
            joints: dict[str, list[str]] = {}
            for name in robots:
                node = self.sv.getFromDef(name.upper())
                if node is None:
                    joints[name] = []
                    continue
                has_root = node.getField("translation") is not None and node.getField("rotation") is not None
                if has_root:
                    root_ok += 1
                found = [jn for jn in JOINT_NAMES if node.getField(jn) is not None]
                joints[name] = found
            out["pedestrian_root_ok"] = root_ok
            out["pedestrian_joint_fields"] = {k: len(v) for k, v in joints.items()}
            self._joint_field_owners = joints
            prop_nodes: list[str] = []
            missing: list[str] = []
            for i in range(S.N_PROPS):
                d = f"P{i:02d}"
                node = self.sv.getFromDef(d)
                if node is not None and node.getField("translation") is not None:
                    prop_nodes.append(d)
                else:
                    missing.append(d)
            out["prop_nodes"] = prop_nodes
            out["missing_prop_defs"] = missing
            out["ok"] = bool(
                len(out["hiders"]) == S.N_HIDERS and len(out["seekers"]) == S.N_SEEKERS
                and len(out["props"]) == S.N_PROPS and root_ok == S.N_AGENTS
                and len(prop_nodes) == S.N_PROPS and len(out["hiding_zone_markers"]) == S.N_ZONES
            )
        except Exception as exc:
            out["ok"] = False
            out["error"] = f"{type(exc).__name__}: {exc}"
            out["traceback"] = traceback.format_exc()[-1200:]
        return out

    def _bind_nodes(self) -> None:
        self.agent_nodes = []
        for i in range(S.N_AGENTS):
            name = f"hider_{i + 1}" if i < S.N_HIDERS else f"seeker_{i - S.N_HIDERS + 1}"
            node = self.sv.getFromDef(name.upper())
            if node is None:
                raise RuntimeError(f"pedestrian DEF {name.upper()} not found in world")
            joints = []
            for jn in JOINT_NAMES:
                f = node.getField(jn)
                joints.append(f)
            self.agent_nodes.append({
                "translation": node.getField("translation"),
                "rotation": node.getField("rotation"),
                "joints": joints if all(f is not None for f in joints) else None,
            })
        self.prop_nodes = []
        for i in range(S.N_PROPS):
            node = self.sv.getFromDef(f"P{i:02d}")
            if node is None:
                raise RuntimeError(f"prop DEF P{i:02d} not found in world")
            self.prop_nodes.append({"translation": node.getField("translation"),
                                    "rotation": node.getField("rotation")})
        self.joints_ok = all(a["joints"] is not None for a in self.agent_nodes)
        if not self.joints_ok:
            self.warnings.append("hidden joint-angle fields not reachable on at least one Pedestrian; limbs stay at rest pose")
        self.world["joints_driven"] = bool(self.joints_ok)

    # --------------------------------------------------------------- snapshots
    def _gait(self, i: int) -> np.ndarray:
        ph = float(self.walk_phase[i]) % 8.0
        s = int(ph) % 8
        r = ph - int(ph)
        return WALK_ANGLES[:, s] * (1.0 - r) + WALK_ANGLES[:, (s + 1) % 8] * r

    def _snapshot(self, core: ArenaCore):
        nh, ns = core.team_size
        agents = []
        for i in range(S.N_AGENTS):
            hider = i < S.N_HIDERS
            k = i if hider else i - S.N_HIDERS
            active = k < (nh if hider else ns)
            if not active:
                px = -3.0 + 1.5 * k
                py = -7.5 if hider else 7.5
                agents.append((px, py, HIDDEN_Z, 0.0, None, "parked"))
                continue
            x, y, yaw, layer = float(core.x[i]), float(core.y[i]), float(core.yaw[i]), int(core.layer[i])
            if not core.alive[i]:
                z = 0.55 + (S.LOFT_HEIGHT if layer == 1 else 0.0)
                agents.append((x, y, z, yaw, self.captured_joints, "captured"))
                continue
            z = ROOT_Z + (S.LOFT_HEIGHT if layer == 1 else 0.0)
            kind = "active"
            joints = None
            moving = False
            if core.climb_timer[i] > 0:
                frac = (S.CLIMB_STEPS - core.climb_timer[i]) / float(S.CLIMB_STEPS)
                sx, sy, sl = core.climb_start[i]
                tl, tx, ty = core.climb_to[i]
                x = sx + (tx - sx) * frac
                y = sy + (ty - sy) * frac
                z = ROOT_Z + S.LOFT_HEIGHT * (sl + (tl - sl) * frac)
                kind = "climb"
                joints = WALK_ANGLES[:, 2] if frac < 0.5 else WALK_ANGLES[:, 6]
            elif core.jump_timer[i] > 0:
                frac = (S.JUMP_STEPS - core.jump_timer[i] + 0.5) / float(S.JUMP_STEPS)
                z += 0.42 * math.sin(math.pi * frac)
                kind = "jump"
                joints = self.jump_joints
            elif core.carry[i] >= 0:
                kind = "carry"
            # Gait / body bob from the distance actually walked since the last snapshot.
            if self.walk_phase[i] > 1e-6:
                moving = True
                ph = float(self.walk_phase[i]) % 8.0
                s = int(ph) % 8
                r = ph - int(ph)
                bob = HEIGHT_OFFSETS[s] * (1.0 - r) + HEIGHT_OFFSETS[(s + 1) % 8] * r
                z += bob
                if joints is None and kind in ("active", "carry", "captured"):
                    if kind == "carry":
                        joints = self.carry_joints.copy()
                        legs = self._gait(i)
                        joints[6:] = 0.7 * legs[6:]
                    else:
                        joints = self._gait(i)
            if joints is None:
                joints = self.carry_joints if kind == "carry" else np.zeros(13, dtype=float)
            if not moving and kind in ("active", "carry"):
                joints = self.carry_joints if kind == "carry" else np.zeros(13, dtype=float)
            agents.append((x, y, z, yaw, joints, kind))

        props = []
        for p in core.props:
            x, y, yaw = float(p.x), float(p.y), float(p.yaw)
            z = float(p.z)
            if p.carrier >= 0:
                z += 0.55
            props.append((x, y, z, yaw))
        return agents, props

    def _apply(self, agents, props, prev, alpha: float) -> None:
        for i, a in enumerate(agents):
            pa = prev[0][i] if prev is not None else None
            if pa is not None and alpha < 1.0:
                x = pa[0] + (a[0] - pa[0]) * alpha
                y = pa[1] + (a[1] - pa[1]) * alpha
                z = pa[2] + (a[2] - pa[2]) * alpha
                yaw = lerp_angle(pa[3], a[3], alpha)
                jn = (pa[4] * (1.0 - alpha) + a[4] * alpha) if (pa[4] is not None and a[4] is not None) else a[4]
            else:
                x, y, z, yaw, jn = a[0], a[1], a[2], a[3], a[4]
            self.agent_nodes[i]["translation"].setSFVec3f([float(x), float(y), float(z)])
            self.agent_nodes[i]["rotation"].setSFRotation([0.0, 0.0, 1.0, float(yaw)])
            jf = self.agent_nodes[i]["joints"]
            if jf is not None and jn is not None:
                for f, ang in zip(jf, jn):
                    f.setSFFloat(float(ang))
        for i, p in enumerate(props):
            pp = prev[1][i] if prev is not None else None
            if pp is not None and alpha < 1.0:
                x = pp[0] + (p[0] - pp[0]) * alpha
                y = pp[1] + (p[1] - pp[1]) * alpha
                z = pp[2] + (p[2] - pp[2]) * alpha
                yaw = lerp_angle(pp[3], p[3], alpha)
            else:
                x, y, z, yaw = p
            self.prop_nodes[i]["translation"].setSFVec3f([float(x), float(y), float(z)])
            self.prop_nodes[i]["rotation"].setSFRotation([0.0, 0.0, 1.0, float(yaw)])

    def _reset_visual_state(self, core: ArenaCore) -> tuple:
        self.walk_phase[:] = 0.0
        for i in range(S.N_AGENTS):
            self.last_core_xy[i] = (float(core.x[i]), float(core.y[i]))
            self.last_core_layer[i] = int(core.layer[i])
        snap = self._snapshot(core)
        self._apply(snap[0], snap[1], None, 1.0)
        return snap

    def _update_walk_phase(self, core: ArenaCore) -> None:
        for i in range(S.N_AGENTS):
            x, y = float(core.x[i]), float(core.y[i])
            lx, ly = self.last_core_xy[i]
            moved = math.hypot(x - lx, y - ly)
            same_layer = int(core.layer[i]) == self.last_core_layer[i]
            if (not core.alive[i]) or core.climb_timer[i] > 0 or core.jump_timer[i] > 0 or not same_layer:
                self.walk_phase[i] = 0.0
            elif moved > 1e-4:
                self.walk_phase[i] = (self.walk_phase[i] + moved / CYCLE_DISTANCE) % 8.0
            else:
                self.walk_phase[i] = 0.0  # neutral standing pose when not moving
            self.last_core_xy[i] = (x, y)
            self.last_core_layer[i] = int(core.layer[i])

    # ------------------------------------------------------------- one episode
    def _act_safe(self, name: str, policy: TeamPolicy, core: ArenaCore):
        try:
            acts = policy.act(core)
            ok = all(np.all(np.isfinite(a)) for a in acts)
            if not ok:
                raise ValueError("non-finite action")
            return acts
        except Exception as exc:
            self.missing_actions += 1
            if len(self.warnings) < 50:
                self.warnings.append(f"{name} policy action failed at step {core.step_idx}: {type(exc).__name__}: {exc}")
            z = np.zeros(S.N_AGENTS, dtype=np.int64)
            return z, z.copy(), z.copy(), z.copy()

    def _play_episode(self, ep: int, team_sizes: tuple[int, int], max_steps: int | None = None,
                      save: bool = True, jsonl_handles: dict | None = None) -> dict:
        core = self.core
        max_steps = int(max_steps or self.max_steps)
        ep_seed = self.seed + ep
        core.rng = np.random.default_rng(ep_seed)
        core.reset(team_sizes=team_sizes, randomize=self.randomize)
        self.hider_policy.reset(ep)
        self.seeker_policy.reset(ep)
        prev = self._reset_visual_state(core)
        rec = EpisodeRecorder(self.run_dir, ep, ep_seed, self.save_npz and save,
                              jsonl_handles or {}) if (save and self.save_datasets) else None
        ep_wall = time.time()
        ep_basic = 0
        ep_decisions = 0
        while not core.done and core.step_idx < max_steps:
            if rec is not None:
                rec.add_state(core)
            hm, hi, ht, hg = self._act_safe("hider", self.hider_policy, core)
            sm, si, st, sg = self._act_safe("seeker", self.seeker_policy, core)
            is_h = np.arange(S.N_AGENTS) < S.N_HIDERS
            move = np.where(is_h, hm, sm)
            inter = np.where(is_h, hi, si)
            targ = np.where(is_h, ht, st)
            msg = np.where(is_h, hg, sg)
            res = core.step(move.astype(np.int64), inter.astype(np.int64), targ.astype(np.int64), msg.astype(np.int64))
            ep_decisions += 1
            if rec is not None:
                rec.add_result(core, res)
            self._update_walk_phase(core)
            nxt = self._snapshot(core)
            if self.smooth:
                for sub in range(1, S.CONTROL_BASIC_STEPS + 1):
                    self._apply(nxt[0], nxt[1], prev, sub / float(S.CONTROL_BASIC_STEPS))
                    if self.sv.step(S.BASIC_TIMESTEP_MS) == -1:
                        return self._finish_episode(ep, ep_seed, team_sizes, core, rec, ep_wall, ep_decisions, ep_basic)
                    ep_basic += 1
                    self.basic_steps_total += 1
            else:
                self._apply(nxt[0], nxt[1], None, 1.0)
                self.basic_steps_total += 1
                ep_basic += 1
                if self.sv.step(S.BASIC_TIMESTEP_MS) == -1:
                    return self._finish_episode(ep, ep_seed, team_sizes, core, rec, ep_wall, ep_decisions, ep_basic)
            prev = nxt
        return self._finish_episode(ep, ep_seed, team_sizes, core, rec, ep_wall, ep_decisions, ep_basic)

    def _finish_episode(self, ep: int, ep_seed: int, team_sizes: tuple[int, int], core: ArenaCore,
                        rec: EpisodeRecorder | None, ep_wall: float, decisions: int, basic: int) -> dict:
        self.control_steps_total += int(decisions)
        sm = core.summary()
        alive_h = int(sum(1 for h in range(S.N_HIDERS) if core.alive[h]))
        winner = "hider" if core.winner == S.WINNER_HIDER else "seeker"
        if core.winner is None:  # truncated (ARENA_MAX_STEPS < 320)
            winner = "hider" if alive_h > 0 else "seeker"
        files = rec.finalize(core, self.run_dir / "datasets") if rec is not None else []
        self.dataset_files.extend(files)
        r = {
            "episode_id": int(ep), "episode_seed": int(ep_seed),
            "hiders": int(team_sizes[0]), "seekers": int(team_sizes[1]),
            "hider_policy": self.hider_policy.label, "seeker_policy": self.seeker_policy.label,
            "winner": winner, "steps": int(core.step_idx), "captures": int(sm["captures"]),
            "alive_hiders": alive_h, "hider_return": float(sm["hider_return"]),
            "seeker_return": float(sm["seeker_return"]),
            "completed": bool(core.done), "truncated": bool(not core.done),
            "wall_seconds": round(time.time() - ep_wall, 3),
            "control_steps": int(decisions), "basic_steps": int(basic),
        }
        for k, v in sm.items():
            if k in ("winner", "steps", "captures", "hider_return", "seeker_return", "alive_hiders"):
                continue
            r[k] = int(v)
        return r

    # ------------------------------------------------------------------- run
    def _write_json(self, path: Path, payload: dict) -> None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        except Exception as exc:  # pragma: no cover
            print(f"[arena_supervisor] failed to write {path}: {exc}", flush=True)

    def _base_summary(self, mode: str) -> dict:
        return {
            "schema": SCHEMA,
            "mode": mode,
            "ok": False,
            "world": self.world,
            "policies": {"hider": {"requested": self.hider_id, "resolved": self.hider_policy.label},
                         "seeker": {"requested": self.seeker_id, "resolved": self.seeker_policy.label}},
            "config": {"seed": self.seed, "comm": self.comm, "deterministic": self.deterministic,
                       "randomize": self.randomize, "team_sizes": self.team_size_mode,
                       "max_steps": self.max_steps, "smooth": self.smooth,
                       "episodes": self.episodes},
        }

    def run(self) -> int:
        mode = "episodes" if self.episodes > 0 else ("smoke" if self.smoke_seconds > 0 else "idle")
        print(f"[arena_supervisor] mode={mode} world_ok={self.world_ok} joints={self.joints_ok} "
              f"hiders={len(self.world.get('hiders', []))} seekers={len(self.world.get('seekers', []))} "
              f"props={len(self.world.get('props', []))} run_dir={self.run_dir}", flush=True)
        # Let Webots finish loading before the first decision.
        if self.sv.step(self.timestep) == -1:
            return 0
        self.basic_steps_total += 1
        if mode == "idle":
            self._write_json(self.run_dir / "summary.json", self._base_summary("idle"))
            while self.sv.step(self.timestep) != -1:
                pass
            return 0
        if mode == "smoke":
            return self._run_smoke()
        return self._run_episodes()

    def _open_jsonl(self) -> dict:
        handles = {}
        if self.save_datasets:
            for team in S.TEAMS:
                d = self.run_dir / "datasets" / team
                d.mkdir(parents=True, exist_ok=True)
                # Start fresh per run.
                fh = open(d / "steps.jsonl", "w", encoding="utf-8")
                handles[team] = fh
        return handles

    def _run_episodes(self) -> int:
        self._write_json(self.run_dir / "run_config.json", {
            **self._base_summary("episodes"),
            "run_dir": str(self.run_dir),
        })
        handles = self._open_jsonl()
        ok = self.world_ok
        try:
            for ep in range(self.episodes):
                ts = self.team_sizes_ep[ep]
                rec = self._play_episode(ep, ts, save=True, jsonl_handles=handles)
                self.episode_records.append(rec)
                print(f"[arena_supervisor] ep={ep} {rec['hiders']}v{rec['seekers']} winner={rec['winner']} "
                      f"steps={rec['steps']} captures={rec['captures']} hret={rec['hider_return']:+.3f} "
                      f"sret={rec['seeker_return']:+.3f} wall={rec['wall_seconds']:.2f}s", flush=True)
        except Exception as exc:
            ok = False
            self.warnings.append(f"episode loop failed: {type(exc).__name__}: {exc}")
            print(f"[arena_supervisor] ERROR {traceback.format_exc()}", flush=True)
        finally:
            for fh in handles.values():
                try:
                    fh.close()
                except Exception:
                    pass
        complete = len([r for r in self.episode_records if r.get("completed")]) >= self.episodes
        ok = bool(ok and complete and self.missing_actions == 0 and self.control_steps_total > 0)
        self._write_episode_csv()
        self._finalize(ok, "episodes", self.run_dir / "summary.json")
        return 0 if ok else 1

    def _run_smoke(self) -> int:
        n_steps = max(1, int(round(self.smoke_seconds / S.DT)))
        n_steps = min(n_steps, S.TOTAL_STEPS)
        ok = self.world_ok
        try:
            rec = self._play_episode(0, self.team_sizes_ep[0], max_steps=n_steps, save=False)
            self.episode_records.append(rec)
            print(f"[arena_supervisor] smoke steps={rec['control_steps']} basic={rec['basic_steps']} "
                  f"wall={rec['wall_seconds']:.2f}s captures={rec['captures']}", flush=True)
        except Exception as exc:
            ok = False
            self.warnings.append(f"smoke loop failed: {type(exc).__name__}: {exc}")
            print(f"[arena_supervisor] ERROR {traceback.format_exc()}", flush=True)
        ok = bool(ok and self.missing_actions == 0 and self.episode_records
                  and self.episode_records[0]["control_steps"] > 0)
        target = Path(self.smoke_report) if self.smoke_report else (self.run_dir / "summary.json")
        if not target.is_absolute():
            target = PROJECT_ROOT / target
        self._finalize(ok, "smoke", target)
        if target != self.run_dir / "summary.json":
            self._write_json(self.run_dir / "summary.json", json.loads(target.read_text(encoding="utf-8")))
        return 0 if ok else 1

    def _write_episode_csv(self) -> None:
        if not self.episode_records:
            return
        cols = ["episode_id", "episode_seed", "hiders", "seekers", "hider_policy", "seeker_policy", "winner",
                "steps", "captures", "alive_hiders", "hider_return", "seeker_return", "completed", "truncated",
                "wall_seconds", "control_steps", "basic_steps"]
        extra = [k for k in self.episode_records[0] if k not in cols]
        with open(self.run_dir / "episodes.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols + extra, extrasaction="ignore")
            w.writeheader()
            w.writerows(self.episode_records)

    def _finalize(self, ok: bool, mode: str, summary_path: Path) -> None:
        recs = self.episode_records
        agg: dict = {"episodes_completed": int(sum(1 for r in recs if r.get("completed"))),
                     "episodes_requested": int(self.episodes if mode == "episodes" else 0)}
        if recs:
            agg.update({
                "hider_wins": int(sum(1 for r in recs if r["winner"] == "hider")),
                "seeker_wins": int(sum(1 for r in recs if r["winner"] == "seeker")),
                "mean_steps": float(np.mean([r["steps"] for r in recs])),
                "mean_captures": float(np.mean([r["captures"] for r in recs])),
                "mean_alive_hiders": float(np.mean([r["alive_hiders"] for r in recs])),
                "mean_hider_return": float(np.mean([r["hider_return"] for r in recs])),
                "mean_seeker_return": float(np.mean([r["seeker_return"] for r in recs])),
                "total_mortify_casts": int(sum(r.get("mortify_casts", 0) for r in recs)),
                "total_stacks": int(sum(r.get("stacks", 0) for r in recs)),
                "total_deployments": int(sum(r.get("deployments", 0) for r in recs)),
                "total_ladder_climbs": int(sum(r.get("ladder_climbs", 0) for r in recs)),
                "total_jumps": int(sum(r.get("jumps", 0) for r in recs)),
                "total_ramp_jumps": int(sum(r.get("ramp_jumps", 0) for r in recs)),
                "total_messages_sent": int(sum(r.get("messages_sent", 0) for r in recs)),
                "total_messages_delivered": int(sum(r.get("messages_delivered", 0) for r in recs)),
                "total_seeker_blocked_attempts": int(sum(r.get("seeker_blocked_attempts", 0) for r in recs)),
            })
        sim_end = float(self.sv.getTime() or 0.0)
        wall = time.time() - self.wall_start
        timing = {
            "wall_seconds": round(wall, 3),
            "sim_time_start_s": round(self.start_time, 3),
            "sim_time_end_s": round(sim_end, 3),
            "sim_seconds": round(sim_end - self.start_time, 3),
            "wall_per_sim_second": round(wall / max(1e-6, sim_end - self.start_time), 4),
            "control_steps_total": int(self.control_steps_total if mode == "episodes" else sum(r["control_steps"] for r in recs)),
            "basic_steps_total": int(self.basic_steps_total),
            "basic_timestep_ms": int(S.BASIC_TIMESTEP_MS),
            "control_basic_steps": int(S.CONTROL_BASIC_STEPS),
        }
        dataset_files = list(self.dataset_files)
        if mode == "episodes" and self.save_datasets:
            for team in S.TEAMS:
                rel = f"datasets/{team}/steps.jsonl"
                if (self.run_dir / rel).exists():
                    dataset_files.append(rel)
        out = self._base_summary(mode)
        out["ok"] = bool(ok)
        out["run"] = {
            "mode": mode, "run_dir": str(self.run_dir),
            "policies": out["policies"], "seed": self.seed, "comm": self.comm,
            "deterministic": self.deterministic, "randomize": self.randomize,
            "aggregate": agg, "missing_actions": int(self.missing_actions),
            "warnings": list(self.warnings), "episodes": recs,
            "dataset_files": dataset_files, "timing": timing,
            "world_checks": {"ok": self.world_ok, "joints_driven": bool(self.joints_ok)},
        }
        out["timing"] = timing
        self._write_json(summary_path, out)
        print(f"[arena_supervisor] finished mode={mode} ok={out['ok']} episodes={len(recs)} "
              f"missing_actions={self.missing_actions} warnings={len(self.warnings)} "
              f"wall={wall:.2f}s summary={summary_path}", flush=True)
        try:
            self.sv.simulationQuit(0 if out["ok"] else 1)
        except Exception:
            pass


def main() -> None:
    sv = Supervisor()
    ctrl = None
    try:
        ctrl = ArenaSupervisor(sv)
        code = ctrl.run()
    except Exception as exc:
        print(f"[arena_supervisor] FATAL {type(exc).__name__}: {exc}\n{traceback.format_exc()}", flush=True)
        try:
            run_dir = _resolve_run_dir(os.environ.get("ARENA_RUN_DIR", ""))
            run_dir.mkdir(parents=True, exist_ok=True)
            payload = {"schema": SCHEMA, "ok": False, "mode": "error",
                       "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-4000:]}
            report = os.environ.get("ARENA_SMOKE_REPORT", "").strip()
            target = Path(report) if report else (run_dir / "summary.json")
            if not target.is_absolute():
                target = PROJECT_ROOT / target
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        except Exception:
            pass
        code = 1
        try:
            sv.simulationQuit(code)
        except Exception:
            pass


if __name__ == "__main__":
    main()
