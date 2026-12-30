"""Deterministic generator for the pedestrian hide-seek-build-breach arena world.

Writes:
  worlds/hide_and_seek_arena.wbt   Webots R2027a world, 10 stock Pedestrians + 16 props
  worlds/arena_layout.json         machine-readable layout/spawn metadata

The Webots world is the *visual / dataset front-end*.  All rules are executed
by the shared deterministic 2D core (``lib/arena_common/core.py``) inside the
supervisor controller, which teleports the ten stock ``Pedestrian`` PROTO
instances (rigid-baked hidden hinge joints, ``controller "<none>"``, non-empty
``controllerArgs`` so the PROTO builds HingeJoints and exposes its hidden
joint-angle fields) and the 16 prop solids every control step.

Layout numbers are imported from ``arena_common.spec`` so the world and the
RL environment cannot drift apart.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "lib") not in sys.path:
    sys.path.insert(0, str(ROOT / "lib"))

from arena_common import spec as S  # noqa: E402

WORLDS_DIR = ROOT / "worlds"
WORLD_PATH = WORLDS_DIR / "hide_and_seek_arena.wbt"
LAYOUT_PATH = WORLDS_DIR / "arena_layout.json"

BASIC_TIMESTEP_MS = S.BASIC_TIMESTEP_MS
FLOOR_EXTENT = 9.6                          # 9.0 m playable + 0.3 m margin each side
FLOOR_TILE = 1.0
PEDESTRIAN_ROOT_Z = 1.27                    # pelvis height used by the stock PROTO
LOFT_TOP = S.LOFT_HEIGHT

TEAM_COLORS = {
    "hider": {"name": "orange", "shirt": (1.0, 0.45, 0.05), "pants": (0.25, 0.16, 0.10),
              "shoes": (0.15, 0.10, 0.08), "skin": (0.98, 0.76, 0.62)},
    "seeker": {"name": "cyan", "shirt": (0.08, 0.62, 0.92), "pants": (0.08, 0.12, 0.26),
               "shoes": (0.08, 0.08, 0.10), "skin": (0.92, 0.74, 0.64)},
}
FIXED_COLORS = {
    "west_wall": (0.16, 0.22, 0.32), "east_wall": (0.16, 0.22, 0.32),
    "nw_wall": (0.16, 0.22, 0.32), "ne_wall": (0.16, 0.22, 0.32),
    "center_block": (0.50, 0.30, 0.18), "sw_cover": (0.32, 0.38, 0.44),
    "se_cover": (0.32, 0.38, 0.44), "loft": (0.62, 0.52, 0.38),
}
PROP_COLORS = {
    S.HEAVY: (0.55, 0.38, 0.22), S.LIGHT: (0.80, 0.62, 0.35), S.RAMP: (0.66, 0.68, 0.74),
    S.LADDER: (0.82, 0.74, 0.30), S.BARREL: (0.25, 0.45, 0.65), S.CONE: (0.95, 0.35, 0.10),
}

PEDESTRIAN_EXTERN = ("https://raw.githubusercontent.com/cyberbotics/webots/R2027a/"
                     "projects/humans/pedestrian/protos/Pedestrian.proto")
BG_EXTERN = ("https://raw.githubusercontent.com/cyberbotics/webots/R2027a/"
             "projects/objects/backgrounds/protos/TexturedBackground.proto")
BGLIGHT_EXTERN = ("https://raw.githubusercontent.com/cyberbotics/webots/R2027a/"
                  "projects/objects/backgrounds/protos/TexturedBackgroundLight.proto")
ARENA_EXTERN = ("https://raw.githubusercontent.com/cyberbotics/webots/R2027a/"
                "projects/objects/floors/protos/RectangleArena.proto")


def _fmt(vals) -> str:
    return " ".join(f"{float(v):.6g}" for v in vals)


def _pbr(color, roughness=0.7, metalness=0.02) -> str:
    return (f"PBRAppearance {{ baseColor {_fmt(color)} roughness {roughness} metalness {metalness} }}")


def _look_at_orientation(pos, target):
    """Axis-angle rotating the default camera (looking along -Z) toward target."""
    dx, dy, dz = target[0] - pos[0], target[1] - pos[1], target[2] - pos[2]
    n = math.sqrt(dx * dx + dy * dy + dz * dz)
    dx, dy, dz = dx / n, dy / n, dz / n
    # rotation from a=(0,0,-1) to d
    ax, ay, az = (0.0, 0.0, -1.0)
    cx, cy, cz = ay * dz - az * dy, az * dx - ax * dz, ax * dy - ay * dx
    dot = ax * dx + ay * dy + az * dz
    s = math.sqrt(cx * cx + cy * cy + cz * cz)
    if s < 1e-9:
        return [0.0, 0.0, 1.0, 0.0]
    ang = math.atan2(s, dot)
    return [cx / s, cy / s, cz / s, ang]


def _box_solid(name: str, cx: float, cy: float, cz: float, sx: float, sy: float, sz: float,
               color, rotation: str | None = None, roughness=0.75) -> str:
    rot = f"  rotation {rotation}\n" if rotation else ""
    return f"""Solid {{
  translation {_fmt((cx, cy, cz))}
{rot}  name "{name}"
  children [
    Shape {{
      appearance {_pbr(color, roughness)}
      geometry Box {{ size {_fmt((sx, sy, sz))} }}
    }}
  ]
}}
"""


def _floor_disc(name: str, cx: float, cy: float, z: float, radius: float, color, height: float = 0.004) -> str:
    return f"""Solid {{
  translation {_fmt((cx, cy, z))}
  name "{name}"
  children [
    Shape {{
      appearance {_pbr(color, 0.95, 0.0)}
      geometry Cylinder {{ height {height} radius {radius} }}
    }}
  ]
}}
"""


def _floor_rect(name: str, cx: float, cy: float, z: float, sx: float, sy: float, color, height: float = 0.004) -> str:
    return f"""Solid {{
  translation {_fmt((cx, cy, z))}
  name "{name}"
  children [
    Shape {{
      appearance {_pbr(color, 0.95, 0.0)}
      geometry Box {{ size {_fmt((sx, sy, height))} }}
    }}
  ]
}}
"""


def _prop_geometry(ptype: int) -> str:
    """Shape (child Pose shifts geometry so the Solid origin is at the base)."""
    t = S.PROP_TYPES[ptype]
    color = PROP_COLORS[ptype]
    h, r = float(t["h"]), float(t["r"])
    app = _pbr(color, 0.6, 0.05)
    if ptype == S.HEAVY:
        return f"""    Pose {{ translation 0 0 0.5 children [ Shape {{ appearance {app} geometry Box {{ size 0.66 0.66 1.0 }} }} ] }}"""
    if ptype == S.LIGHT:
        return f"""    Pose {{ translation 0 0 0.25 children [ Shape {{ appearance {app} geometry Box {{ size 0.46 0.46 0.5 }} }} ] }}"""
    if ptype == S.RAMP:
        return f"""    Pose {{ translation 0 0 0.04 children [ Shape {{ appearance {app} geometry Box {{ size 0.70 0.90 0.08 }} }} ] }}"""
    if ptype == S.LADDER:
        return f"""    Pose {{ translation 0 0 0.03 children [ Shape {{ appearance {app} geometry Box {{ size 0.50 0.74 0.06 }} }} ] }}"""
    if ptype == S.BARREL:
        return f"""    Pose {{ translation 0 0 0.45 children [ Shape {{ appearance {app} geometry Cylinder {{ height 0.9 radius 0.22 }} }} ] }}"""
    # cone
    return f"""    Pose {{ translation 0 0 0.175 children [ Shape {{ appearance {app} geometry Cone {{ height 0.35 bottomRadius 0.16 }} }} ] }}"""


def _prop_solid(i: int, ptype: int, x: float, y: float, yaw_deg: float) -> str:
    tname = S.PROP_TYPES[ptype]["name"]
    return f"""DEF P{i:02d} Solid {{
  translation {_fmt((x, y, 0))}
  rotation 0 0 1 {math.radians(yaw_deg):.6g}
  name "prop_{i:02d}_{tname}"
  children [
{_prop_geometry(ptype)}
  ]
}}
"""


def _pedestrian(name: str, team: str, slot: int, x: float, y: float, yaw: float) -> str:
    c = TEAM_COLORS[team]
    # Slightly vary shirt brightness per slot so individuals are distinguishable.
    k = 1.0 - 0.09 * slot
    shirt = tuple(min(1.0, v * k) for v in c["shirt"])
    return f"""DEF {name.upper()} Pedestrian {{
  translation {_fmt((x, y, PEDESTRIAN_ROOT_Z))}
  rotation 0 0 1 {yaw:.6g}
  name "{name}"
  controller "<none>"
  controllerArgs [ "supervisor_driven" ]
  shirtColor {_fmt(shirt)}
  pantsColor {_fmt(c['pants'])}
  shoesColor {_fmt(c['shoes'])}
  skinColor {_fmt(c['skin'])}
  enableBoundingObject FALSE
}}
"""


def spawn_positions() -> dict[str, list[tuple[str, str, int, float, float, float]]]:
    out: dict[str, list[tuple[str, str, int, float, float, float]]] = {"hider": [], "seeker": []}
    for k in range(S.N_HIDERS):
        x, y, _layer = S.HIDER_SPAWNS[k]
        # Face the arena centre.
        yaw = math.atan2(-y, -x)
        out["hider"].append((f"hider_{k + 1}", "hider", k, x, y, yaw))
    for k in range(S.N_SEEKERS):
        out["seeker"].append((f"seeker_{k + 1}", "seeker", k, S.SEEKER_SPAWN_X[k], S.SEEKER_SPAWN_Y, math.pi / 2))
    return out


def build_world_text() -> str:
    parts: list[str] = []
    cam_pos = (8.6, -11.5, 9.2)
    cam_rot = _look_at_orientation(cam_pos, (0.0, 0.2, 0.6))
    parts.append(f"""#VRML_SIM R2027a utf8
# Generated deterministically by tools/generate_arena_world.py - do not hand-edit.
# Pedestrian hide-seek-build-breach arena: 9 m x 9 m, 10 stock Pedestrians
# (5 hiders orange, 5 seekers cyan), 16 movable props, fixed walls and a 1.2 m loft.
# Rules run in the supervisor controller (lib/arena_common/core.py).  The
# Pedestrians are visual avatars driven by the supervisor (no embedded brain).

EXTERNPROTO "{BG_EXTERN}"
EXTERNPROTO "{BGLIGHT_EXTERN}"
EXTERNPROTO "{ARENA_EXTERN}"
EXTERNPROTO "{PEDESTRIAN_EXTERN}"

WorldInfo {{
  info [
    "Pedestrian hide-seek-build-breach arena (RL benchmark visual front-end)"
    "9.0 m x 9.0 m enclosed floor, 1.8 m walls, 16 movable props (crates, ramps, ladders, barrels, cones)."
    "5 hiders (orange shirts) build shelters/lofts and mortify props for 10 s; 5 seekers (cyan shirts) breach."
    "All logic is executed by the arena_supervisor controller using lib/arena_common/core.py."
  ]
  title "Pedestrian Hide-and-Seek Arena"
  basicTimeStep {BASIC_TIMESTEP_MS}
}}
Viewpoint {{
  orientation {_fmt(cam_rot)}
  position {_fmt(cam_pos)}
  fieldOfView 0.85
}}
TexturedBackground {{
}}
TexturedBackgroundLight {{
}}
RectangleArena {{
  name "arena_floor"
  floorSize {FLOOR_EXTENT} {FLOOR_EXTENT}
  floorTileSize {FLOOR_TILE} {FLOOR_TILE}
  floorAppearance PBRAppearance {{
    baseColor 0.62 0.65 0.68
    roughness 0.95
    metalness 0
  }}
  wallThickness {S.WALL_THICKNESS}
  wallHeight {S.WALL_HEIGHT}
  wallAppearance PBRAppearance {{
    baseColor 0.10 0.14 0.20
    roughness 0.6
    metalness 0.05
  }}
}}

# ---------------------------------------------------------------- floor markers
""")
    zone_colors = {
        0: (0.95, 0.55, 0.10), 1: (0.95, 0.55, 0.10), 2: (0.95, 0.55, 0.10), 3: (0.95, 0.55, 0.10),
        4: (0.98, 0.72, 0.20),
    }
    for zi, (zname, zx, zy, zlayer, zr) in enumerate(S.HIDING_ZONES):
        z = (LOFT_TOP if zlayer == 1 else 0.0) + 0.006
        parts.append(_floor_disc(f"marker_{zname}", zx, zy, z, zr, zone_colors[zi]))
    parts.append(_floor_rect("marker_seeker_spawn_pad", 0.0, S.SEEKER_SPAWN_Y, 0.006, 4.6, 0.7, (0.08, 0.45, 0.85)))
    for k, (hx, hy, _layer) in enumerate(S.HIDER_SPAWNS):
        parts.append(_floor_disc(f"marker_hider_{k + 1}_spawn", hx, hy, 0.006, 0.28, (0.98, 0.60, 0.15)))
    # Loft access strip (south edge of the loft where ramps/ladders snap).
    parts.append(_floor_rect("marker_loft_access", 0.0, S.LOFT_EDGE_SNAP_Y, 0.006, 3.4, 0.5, (0.92, 0.86, 0.62)))

    parts.append("\n# ---------------------------------------------------------------- fixed obstacles\n")
    for name, cx, cy, sx, sy, h, _blocks in S.FIXED_OBSTACLES:
        color = FIXED_COLORS.get(name, (0.4, 0.4, 0.45))
        parts.append(_box_solid(f"env_{name}", cx, cy, h / 2.0, sx, sy, h, color))
    # Loft supports (visual only).
    for sx in (-1.7, 1.7):
        for sy in (3.15, 4.1):
            parts.append(_box_solid(f"env_loft_leg_{'w' if sx < 0 else 'e'}_{'s' if sy < 3.6 else 'n'}",
                                    sx, sy, (LOFT_TOP - 0.1) / 2.0, 0.12, 0.12, LOFT_TOP - 0.1, (0.30, 0.25, 0.20)))

    parts.append("\n# ---------------------------------------------------------------- movable props\n")
    prop_names = []
    for i, (ptype, px, py, pyaw) in enumerate(S.PROP_SPAWNS):
        tname = S.PROP_TYPES[ptype]["name"]
        prop_names.append(f"prop_{i:02d}_{tname}")
        parts.append(_prop_solid(i, ptype, px, py, pyaw))

    sp = spawn_positions()
    parts.append("\n# ---------------------------------------------------------------- pedestrians\n")
    for team in ("hider", "seeker"):
        for name, _team, slot, x, y, yaw in sp[team]:
            parts.append(_pedestrian(name, team, slot, x, y, yaw))

    parts.append(f"""
# ---------------------------------------------------------------- supervisor
Robot {{
  translation 0 0 12
  name "arena_supervisor"
  controller "arena_supervisor"
  supervisor TRUE
  window "<none>"
}}
""")
    return "\n".join(parts).rstrip() + "\n"


def build_layout_dict(world_sha256: str) -> dict:
    sp = spawn_positions()
    return {
        "schema": "pedestrian_arena_layout_v1",
        "generated_by": "tools/generate_arena_world.py",
        "world_file": "worlds/hide_and_seek_arena.wbt",
        "world_sha256": world_sha256,
        "arena": {
            "floor_size_m": [2 * S.HALF, 2 * S.HALF],
            "bounds_xy_m": [-S.HALF, -S.HALF, S.HALF, S.HALF],
            "wall_height_m": S.WALL_HEIGHT, "wall_thickness_m": S.WALL_THICKNESS,
            "rectangle_arena_floor_size_m": FLOOR_EXTENT,
            "basic_time_step_ms": BASIC_TIMESTEP_MS, "control_basic_steps": S.CONTROL_BASIC_STEPS,
            "control_dt_s": S.DT, "prep_steps": S.PREP_STEPS, "seek_steps": S.SEEK_STEPS,
            "total_steps": S.TOTAL_STEPS, "episode_s": S.TOTAL_STEPS * S.DT,
        },
        "pedestrians": {
            "proto": "Pedestrian (stock Webots R2027a PROTO)",
            "proto_url": PEDESTRIAN_EXTERN,
            "count": S.N_AGENTS, "root_height_m": PEDESTRIAN_ROOT_Z,
            "controller": "<none>", "controller_args": ["supervisor_driven"],
            "note": "Non-empty controllerArgs makes the PROTO build 13 HingeJoints and expose its hidden "
                    "joint-angle fields; controller '<none>' disables the stock gait controller so the "
                    "supervisor moves the roots and poses the joints directly.",
            "team_colors": {k: {"name": v["name"], "shirt": list(v["shirt"])} for k, v in TEAM_COLORS.items()},
            "spawns": {team: [{"name": n, "slot": s, "x": x, "y": y, "yaw_rad": yaw} for n, _, s, x, y, yaw in sp[team]]
                       for team in ("hider", "seeker")},
        },
        "loft": {"xmin": S.LOFT_XMIN, "xmax": S.LOFT_XMAX, "ymin": S.LOFT_YMIN, "ymax": S.LOFT_YMAX,
                 "height_m": S.LOFT_HEIGHT, "edge_snap_y": S.LOFT_EDGE_SNAP_Y,
                 "climb_inset_m": S.LOFT_CLIMB_INSET, "zone": "hiding_zone_loft"},
        "fixed_obstacles": [{"name": n, "center_xy": [cx, cy], "size_xy": [sx, sy], "height_m": h,
                             "blocks_los": bool(b)} for n, cx, cy, sx, sy, h, b in S.FIXED_OBSTACLES],
        "props": [{"index": i, "def": f"P{i:02d}", "name": f"prop_{i:02d}_{S.PROP_TYPES[t]['name']}", "type": S.PROP_TYPES[t]["name"],
                   "spawn_xy": [x, y], "spawn_yaw_deg": yaw, "height_m": S.PROP_TYPES[t]["h"],
                   "radius_m": S.PROP_TYPES[t]["r"], "stackable": S.PROP_TYPES[t]["stackable"]}
                  for i, (t, x, y, yaw) in enumerate(S.PROP_SPAWNS)],
        "hiding_zones": [{"name": n, "center_xy": [x, y], "layer": l, "radius_m": r} for n, x, y, l, r in S.HIDING_ZONES],
        "rules": {
            "dt_s": S.DT, "prep_steps": S.PREP_STEPS, "seek_steps": S.SEEK_STEPS,
            "mortify_lock_s": S.MORTIFY_LOCK_STEPS * S.DT, "mortify_cooldown_s": S.MORTIFY_COOLDOWN_STEPS * S.DT,
            "mortify_charges": S.MORTIFY_CHARGES, "radio_range_m": S.RADIO_RANGE,
            "capture_radius_m": S.CAPTURE_RADIUS, "jump_clear_plain_m": S.JUMP_CLEAR_PLAIN,
            "jump_clear_ramp_m": S.JUMP_CLEAR_RAMP, "stack_max_top_m": S.STACK_MAX_TOP,
        },
    }


def main() -> int:
    WORLDS_DIR.mkdir(parents=True, exist_ok=True)
    text = build_world_text()
    WORLD_PATH.write_text(text, encoding="utf-8", newline="\n")
    digest = hashlib.sha256(WORLD_PATH.read_bytes()).hexdigest()
    layout = build_layout_dict(digest)
    LAYOUT_PATH.write_text(json.dumps(layout, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {WORLD_PATH} ({len(text)} bytes, sha256={digest[:16]}...)")
    print(f"wrote {LAYOUT_PATH}")
    print(f"arena {2 * S.HALF:.1f} m x {2 * S.HALF:.1f} m, {len(S.FIXED_OBSTACLES)} fixed obstacles, "
          f"{S.N_PROPS} props, {S.N_AGENTS} pedestrians, {len(S.HIDING_ZONES)} hiding zones")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
