"""Deterministic rules core for the pedestrian Hide-Build-Breach game.

One pure-Python single-episode simulator; the same code drives the vectorised
RL environment and the Webots supervisor (physics-lite character controller).
Coordinates are metres, angles radians, control step 0.25 s.
"""
from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np

from . import spec as S

TWO_PI = 2.0 * math.pi
SQRT2 = math.sqrt(0.5)


def wrap_angle(a: float) -> float:
    while a > math.pi:
        a -= TWO_PI
    while a < -math.pi:
        a += TWO_PI
    return a


def _seg_rect_intersect(x1, y1, x2, y2, rx0, ry0, rx1, ry1) -> bool:
    """Liang-Barsky: does segment (x1,y1)-(x2,y2) intersect axis-aligned rect?"""
    dx = x2 - x1
    dy = y2 - y1
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x1 - rx0), (dx, rx1 - x1), (-dy, y1 - ry0), (dy, ry1 - y1)):
        if abs(p) < 1e-12:
            if q < 0.0:
                return False
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return False
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return False
                if r < t1:
                    t1 = r
    return t0 <= t1


def _seg_circle_dist(x1, y1, x2, y2, cx, cy) -> float:
    """Squared distance from circle centre to segment."""
    dx = x2 - x1
    dy = y2 - y1
    l2 = dx * dx + dy * dy
    if l2 < 1e-12:
        return (cx - x1) ** 2 + (cy - y1) ** 2
    t = ((cx - x1) * dx + (cy - y1) * dy) / l2
    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    px = x1 + t * dx
    py = y1 + t * dy
    return (cx - px) ** 2 + (cy - py) ** 2


# Precompute fixed obstacle bounds (x0, y0, x1, y1, height, blocks_los).
_FIXED = []
for _name, _cx, _cy, _sx, _sy, _h, _los in S.FIXED_OBSTACLES:
    if _name == "loft":
        _FIXED.append((S.LOFT_XMIN, S.LOFT_YMIN, S.LOFT_XMAX, S.LOFT_YMAX, _h, True, True))
    else:
        _FIXED.append((_cx - _sx / 2, _cy - _sy / 2, _cx + _sx / 2, _cy + _sy / 2, _h, _los, False))
_GROUND_FIXED = [f for f in _FIXED if f[6] or True]  # all fixed boxes including loft footprint


class Prop:
    __slots__ = ("idx", "type", "x", "y", "yaw", "z", "carrier", "deployed",
                 "lock_until", "init_x", "init_y", "init_yaw")

    def __init__(self, idx: int, type_id: int, x: float, y: float, yaw: float):
        self.idx = idx
        self.type = type_id
        self.x = float(x)
        self.y = float(y)
        self.yaw = float(yaw)
        self.z = 0.0
        self.carrier = -1
        self.deployed = False
        self.lock_until = -1
        self.init_x = float(x)
        self.init_y = float(y)
        self.init_yaw = float(yaw)

    @property
    def h(self) -> float:
        return S.PROP_TYPES[self.type]["h"]

    @property
    def r(self) -> float:
        return S.PROP_TYPES[self.type]["r"]

    @property
    def top(self) -> float:
        return self.z + self.h

    @property
    def name(self) -> str:
        return S.PROP_TYPES[self.type]["name"]

    def copy(self) -> "Prop":
        p = Prop(self.idx, self.type, self.x, self.y, self.yaw)
        p.z = self.z
        p.carrier = self.carrier
        p.deployed = self.deployed
        p.lock_until = self.lock_until
        return p


class ArenaCore:
    """Single-episode rules engine.  Use :meth:`reset` before each episode."""

    def __init__(self, seed: int = 0, comm: bool = True, randomize: bool = True):
        self.rng = np.random.default_rng(int(seed))
        self.comm = bool(comm)
        self.randomize = bool(randomize)
        self.props = [Prop(i, t, x, y, math.radians(yaw)) for i, (t, x, y, yaw) in enumerate(S.PROP_SPAWNS)]
        n = S.N_AGENTS
        self.x = [0.0] * n
        self.y = [0.0] * n
        self.yaw = [0.0] * n
        self.layer = [0] * n
        self.alive = [False] * n
        self.carry = [-1] * n
        self.charges = [0] * n
        self.cooldown = [0] * n
        self.jump_timer = [0] * n
        self.jump_clear = [0.0] * n
        self.jump_ramp = [False] * n
        self.jump_safe = [(0.0, 0.0, 0)] * n
        self.jump_start = [(0.0, 0.0)] * n
        self.jump_counted = [False] * n
        self.climb_timer = [0] * n
        self.climb_to = [(0, 0.0, 0.0)] * n
        self.climb_start = [(0.0, 0.0, 0)] * n
        self.in_zone = [False] * n
        self.moved = [False] * n
        self.mem = [[None] * S.N_SEEKERS for _ in range(S.N_AGENTS)]
        self.inbox: list[list[tuple[int, int, float, float]]] = [[] for _ in range(S.N_AGENTS)]
        self.visible = [[False] * S.N_AGENTS for _ in range(S.N_AGENTS)]
        self.prev_min_vis: float | None = None
        self.team_size = (5, 5)
        self.step_idx = 0
        self.done = False
        self.winner: int | None = None
        self.events: list[dict] = []
        self.stats: dict[str, float] = {}
        self.seeker_return = 0.0
        self.hider_return = 0.0
        self._last_actions = (np.zeros(S.N_AGENTS, dtype=np.int64),) * 4
        self.reset(team_sizes=(5, 5), randomize=self.randomize)

    # ------------------------------------------------------------------ reset
    def reset(self, team_sizes: tuple[int, int] = (5, 5), randomize: bool | None = None) -> None:
        if randomize is None:
            randomize = self.randomize
        nh, ns = int(team_sizes[0]), int(team_sizes[1])
        if not (S.TEAM_SIZE_MIN <= nh <= S.TEAM_SIZE_MAX and S.TEAM_SIZE_MIN <= ns <= S.TEAM_SIZE_MAX):
            raise ValueError(f"bad team sizes {team_sizes}")
        self.team_size = (nh, ns)
        self.step_idx = 0
        self.done = False
        self.winner = None
        self.events = []
        self.stats = {k: 0.0 for k in (
            "captures", "mortify_casts", "seeker_blocked_attempts", "jumps", "vaults",
            "ramp_jumps", "ramp_climbs", "ladder_climbs", "deployments", "stacks",
            "pushes", "grabs", "drops", "messages_sent", "messages_delivered",
            "messages_dropped", "conceal_steps", "prop_lock_steps",
            "hider_visible_steps", "hider_hidden_steps",
        )}
        self.seeker_return = 0.0
        self.hider_return = 0.0
        self.prev_min_vis = None

        # Reset agents.
        for i in range(S.N_AGENTS):
            self.alive[i] = False
            self.carry[i] = -1
            self.layer[i] = 0
            self.charges[i] = S.MORTIFY_CHARGES if i < S.N_HIDERS else 0
            self.cooldown[i] = 0
            self.jump_timer[i] = 0
            self.climb_timer[i] = 0
            self.in_zone[i] = False
            self.moved[i] = False
            self.mem[i] = [None] * S.N_SEEKERS
            self.inbox[i] = []
        self.visible = [[False] * S.N_AGENTS for _ in range(S.N_AGENTS)]

        jit = S.SPAWN_JITTER
        for k in range(nh):
            i = k
            bx, by, blayer = S.HIDER_SPAWNS[k]
            jx = float(self.rng.uniform(-jit, jit))
            jy = float(self.rng.uniform(-jit, jit))
            self.x[i] = bx + jx
            self.y[i] = by + jy
            self.layer[i] = blayer
            if k < 4:
                self.yaw[i] = math.atan2(-self.y[i], -self.x[i])
            else:
                self.yaw[i] = -math.pi / 2.0
            self.alive[i] = True
        for k in range(ns):
            i = S.N_HIDERS + k
            self.x[i] = S.SEEKER_SPAWN_X[k] + float(self.rng.uniform(-0.5 * jit, 0.5 * jit))
            self.y[i] = S.SEEKER_SPAWN_Y + float(self.rng.uniform(-0.5 * jit, 0.5 * jit))
            self.layer[i] = 0
            self.yaw[i] = math.pi / 2.0
            self.alive[i] = True

        # Reset props (then optional jitter inside their safe neighbourhoods).
        self.props = [Prop(p.idx, p.type, p.init_x, p.init_y, p.init_yaw) for p in self.props]
        if randomize:
            for p in self.props:
                dx = float(self.rng.uniform(-0.30, 0.30))
                dy = float(self.rng.uniform(-0.30, 0.30))
                nx, ny = p.init_x + dx, p.init_y + dy
                if self._prop_dest_free(p, nx, ny, ignore_agents=True) and not self._pos_in_loft_inflated(nx, ny, p.r):
                    p.x, p.y = nx, ny
        for i in range(S.N_AGENTS):
            if self.alive[i]:
                self.in_zone[i] = self._in_zone(i)
        # Initial visibility/memory.
        self._update_visibility(memory=False)

    # ------------------------------------------------------------- geometry
    @staticmethod
    def _pos_in_loft_inflated(x: float, y: float, r: float) -> bool:
        return (S.LOFT_XMIN - r < x < S.LOFT_XMAX + r and S.LOFT_YMIN - r < y < S.LOFT_YMAX + r)

    @staticmethod
    def _pos_in_any_fixed(x: float, y: float, r: float, layer: int, include_loft: bool = True) -> bool:
        if x < -S.HALF + r or x > S.HALF - r or y < -S.HALF + r or y > S.HALF - r:
            return True
        if layer == 1:
            return (x < S.LOFT_XMIN + r or x > S.LOFT_XMAX - r
                    or y < S.LOFT_YMIN + r or y > S.LOFT_YMAX - r)
        for x0, y0, x1, y1, _h, _los, is_loft in _FIXED:
            if is_loft and not include_loft:
                continue
            if x0 - r < x < x1 + r and y0 - r < y < y1 + r:
                return True
        return False

    def _zone_of(self, x: float, y: float, layer: int) -> int:
        for zi, (_n, zx, zy, zl, zr) in enumerate(S.HIDING_ZONES):
            if zl == layer and math.hypot(x - zx, y - zy) <= zr:
                return zi
        return -1

    def _in_zone(self, i: int) -> bool:
        return self._zone_of(self.x[i], self.y[i], self.layer[i]) >= 0

    def _has_on_top(self, p: Prop) -> bool:
        if not S.PROP_TYPES[p.type]["stackable"]:
            return False
        for q in self.props:
            if q.idx == p.idx or q.carrier >= 0:
                continue
            if q.z >= p.z + p.h - 0.04 and q.z > 0.3 and math.hypot(q.x - p.x, q.y - p.y) <= S.STACK_RADIUS:
                return True
        return False

    def _top_candidate(self, ptype: int, h: float, fx: float, fy: float) -> Prop | None:
        """Best stackable base near the intended drop point (fx, fy)."""
        if not S.PROP_TYPES[ptype]["stackable"]:
            return None
        best = None
        best_top = -1.0
        for q in self.props:
            if q.carrier >= 0 or not S.PROP_TYPES[q.type]["stackable"] or q.deployed:
                continue
            if q.z > S.LOFT_HEIGHT - 0.1:
                continue
            d = math.hypot(q.x - fx, q.y - fy)
            if d <= S.STACK_RADIUS and q.top > best_top + 1e-9:
                best = q
                best_top = q.top
        if best is None:
            return None
        # Only the topmost base at this spot counts: if the new prop would
        # exceed the height limit on it, it cannot use a lower layer instead.
        if best.top + h > S.STACK_MAX_TOP + 1e-6:
            return None
        return best

    # ----------------------------------------------------------- visibility
    def _los_clear(self, x1: float, y1: float, x2: float, y2: float, layer: int,
                   ignore_prop: int = -1) -> bool:
        # Fixed boxes (including the loft platform footprint for ground sight).
        for x0, y0, x1b, y1b, h, blocks, is_loft in _FIXED:
            if layer == 1:
                if is_loft:
                    continue
                if h < S.LOFT_HEIGHT + 0.2:
                    continue
            else:
                if not blocks and not is_loft:
                    continue
            if _seg_rect_intersect(x1, y1, x2, y2, x0, y0, x1b, y1b):
                return False
        # Blocking props (top height >= 1.0 m), same layer, not carried.
        for p in self.props:
            if p.idx == ignore_prop:
                continue
            if p.carrier >= 0:
                continue
            if layer == 0:
                if p.z > S.LOFT_HEIGHT - 0.1:
                    continue
            elif p.z < S.LOFT_HEIGHT - 0.1:
                continue
            if p.top < S.LOW_CRATE_BLOCK_LOS:
                continue
            rr = p.r * 0.92
            if _seg_circle_dist(x1, y1, x2, y2, p.x, p.y) < rr * rr:
                return False
        return True

    def _can_sense_point(self, i: int, x: float, y: float, layer: int,
                         view: float | None = None, ignore_prop: int = -1) -> bool:
        if not self.alive[i] or self.layer[i] != layer:
            return False
        dx = x - self.x[i]
        dy = y - self.y[i]
        d = math.hypot(dx, dy)
        if view is None:
            view = S.HIDER_VIEW if i < S.N_HIDERS else S.SEEKER_VIEW
        if d > view:
            return False
        if d > 1.2:
            ca = (dx * math.cos(self.yaw[i]) + dy * math.sin(self.yaw[i])) / max(d, 1e-9)
            if ca < S.FOV_COS:
                return False
        return self._los_clear(self.x[i], self.y[i], x, y, layer, ignore_prop=ignore_prop)

    def _can_see(self, i: int, j: int) -> bool:
        return (self.alive[j] and
                self._can_sense_point(i, self.x[j], self.y[j], self.layer[j]))

    def _update_visibility(self, memory: bool = True) -> None:
        vis = [[False] * S.N_AGENTS for _ in range(S.N_AGENTS)]
        for i in range(S.N_AGENTS):
            if not self.alive[i]:
                continue
            # opponents
            for k in range(S.N_SEEKERS):
                j = (S.N_HIDERS + k) if i < S.N_HIDERS else k
                if self._can_see(i, j):
                    vis[i][j] = True
                    if memory:
                        cc = (self.props[self.carry[j]].type + 1) / 7.0 if self.carry[j] >= 0 else 0.0
                        self.mem[i][k] = (self.x[j], self.y[j], 0, self.layer[j], cc,
                                          1.0 if self.in_zone[j] else 0.0)
                elif memory:
                    old = self.mem[i][k]
                    if old is not None:
                        age = old[2] + 1
                        self.mem[i][k] = (*old[:2], age, *old[3:]) if age <= S.MEMORY_TTL_STEPS else None
        # teammate visibility (for obs flags, not memory)
        for i in range(S.N_AGENTS):
            if not self.alive[i]:
                continue
            base = 0 if i < S.N_HIDERS else S.N_HIDERS
            for k in range(5):
                j = base + k
                if j == i or not self.alive[j]:
                    continue
                vis[i][j] = self._can_see(i, j)
        self.visible = vis

    # --------------------------------------------------------------- props
    def _top(self, p: Prop) -> float:
        return p.z + p.h

    def _prop_dest_free(self, p: Prop, nx: float, ny: float, ignore_agents: bool = False) -> bool:
        r = p.r
        if p.z >= S.LOFT_HEIGHT - 0.1:
            return (S.LOFT_XMIN + r <= nx <= S.LOFT_XMAX - r and S.LOFT_YMIN + r <= ny <= S.LOFT_YMAX - r)
        if self._pos_in_any_fixed(nx, ny, r, 0, include_loft=True):
            return False
        for q in self.props:
            if q.idx == p.idx or q.carrier >= 0:
                continue
            if q.z > 0.05:
                continue
            if math.hypot(nx - q.x, ny - q.y) < p.r + q.r - 0.02:
                return False
        if not ignore_agents:
            for i in range(S.N_AGENTS):
                if self.alive[i] and self.layer[i] == 0 and self.x[i] ** 2 + self.y[i] ** 2 >= 0:
                    if math.hypot(nx - self.x[i], ny - self.y[i]) < p.r + S.AGENT_RADIUS * 0.8:
                        return False
        return True

    def _nearest_props(self, i: int) -> list[tuple[float, int]]:
        xi, yi = self.x[i], self.y[i]
        arr = []
        for p in self.props:
            prop_layer = 1 if p.z >= S.LOFT_HEIGHT - 0.1 else 0
            if p.carrier == i:
                # carried prop sits in the agent's hands at ~0.58 m
                arr.append((0.58, p.idx))
            elif p.carrier >= 0:
                if self._can_see(i, p.carrier):
                    arr.append((math.hypot(p.x - xi, p.y - yi), p.idx))
            elif self._can_sense_point(i, p.x, p.y, prop_layer, ignore_prop=p.idx):
                arr.append((math.hypot(p.x - xi, p.y - yi), p.idx))
        arr.sort(key=lambda t: (t[0], t[1]))
        return arr

    def _target_prop(self, i: int, target_action: int) -> tuple[Prop | None, bool]:
        """Return (prop, reachable) for the agent's target choice."""
        near = self._nearest_props(i)
        if target_action == 0:
            if not near:
                return None, False
            d, pi = near[0]
            return self.props[pi], d <= S.PROP_REACH
        k = int(target_action) - 1
        if 0 <= k < S.PROP_SLOTS and k < len(near):
            d, pi = near[k]
            return self.props[pi], d <= S.PROP_REACH
        return None, False

    def _locked_for(self, p: Prop, i: int) -> bool:
        return i >= S.N_HIDERS and p.lock_until > self.step_idx

    def _release_carried(self, i: int, deploy: bool = False) -> None:
        pi = self.carry[i]
        if pi < 0:
            return
        p = self.props[pi]
        self.carry[i] = -1
        p.carrier = -1
        self.stats["drops"] += 1
        self.events.append({"step": self.step_idx, "type": "drop", "agent": i, "prop": p.idx, "prop_type": p.name})
        ax, ay = self.x[i], self.y[i]
        fx = ax + math.cos(self.yaw[i]) * 0.58
        fy = ay + math.sin(self.yaw[i]) * 0.58
        if deploy and self.layer[i] == 0 and p.type in (S.RAMP, S.LADDER):
            if abs(ay - S.LOFT_EDGE_SNAP_Y) <= 0.80 and abs(ax) <= S.LOFT_EDGE_HALF_WIDTH:
                p.x = float(min(max(ax, -S.LOFT_EDGE_HALF_WIDTH + 0.1), S.LOFT_EDGE_HALF_WIDTH - 0.1))
                p.y = S.LOFT_EDGE_SNAP_Y if p.type == S.RAMP else 2.35
                p.z = 0.0
                p.yaw = 0.0
                p.deployed = True
                self.stats["deployments"] += 1
                self.events.append({"step": self.step_idx, "type": "deploy", "agent": i, "prop": p.idx, "prop_type": p.name})
                return
        p.deployed = False
        # Drop on loft stays on loft; otherwise ground placement with stacking.
        if self.layer[i] == 1:
            p.x = min(max(fx, S.LOFT_XMIN + p.r), S.LOFT_XMAX - p.r)
            p.y = min(max(fy, S.LOFT_YMIN + p.r), S.LOFT_YMAX - p.r)
            p.z = S.LOFT_HEIGHT
            return
        p.z = 0.0
        # Stacking on release: a stackable prop dropped next to an existing
        # stackable base snaps on top of it when the height limit allows.
        base = self._top_candidate(p.type, p.h, fx, fy)
        if base is not None:
            p.x, p.y = base.x, base.y
            p.z = base.top
            p.yaw = base.yaw
            p.deployed = False
            self.stats["stacks"] += 1
            self.events.append({"step": self.step_idx, "type": "stack", "agent": i, "prop": p.idx, "on": base.idx})
            return
        placed = False
        if self._prop_dest_free(p, fx, fy):
            p.x, p.y = fx, fy
            placed = True
        else:
            for rad in (0.55, 0.85, 1.15):
                for a in range(8):
                    ang = self.yaw[i] + a * math.pi / 4.0
                    tx = ax + math.cos(ang) * rad
                    ty = ay + math.sin(ang) * rad
                    if self._prop_dest_free(p, tx, ty):
                        p.x, p.y = tx, ty
                        placed = True
                        break
                if placed:
                    break
            if not placed:
                p.x, p.y = fx, fy

    def _release_silent(self, i: int) -> None:
        """Captured agent drops carried prop without deploying."""
        pi = self.carry[i]
        if pi < 0:
            return
        p = self.props[pi]
        self.carry[i] = -1
        p.carrier = -1
        p.deployed = False
        p.z = S.LOFT_HEIGHT if self.layer[i] == 1 else 0.0
        if self._prop_dest_free(p, p.x, p.y):
            pass
        else:
            # Nudge to the nearest free ring position around the agent.
            for rad in (0.55, 0.85, 1.15):
                ok = False
                for a in range(8):
                    ang = a * math.pi / 4.0
                    tx, ty = self.x[i] + math.cos(ang) * rad, self.y[i] + math.sin(ang) * rad
                    if self._prop_dest_free(p, tx, ty):
                        p.x, p.y = tx, ty
                        ok = True
                        break
                if ok:
                    break

    # ----------------------------------------------------------- collisions
    def _can_stand(self, i: int, x: float, y: float, layer: int, ignore_props: bool = False) -> bool:
        r = S.AGENT_RADIUS
        if self._pos_in_any_fixed(x, y, r, layer, include_loft=True):
            return False
        for j in range(S.N_AGENTS):
            if j == i or not self.alive[j] or self.layer[j] != layer:
                continue
            if (x - self.x[j]) ** 2 + (y - self.y[j]) ** 2 < (0.45) ** 2:
                return False
        if layer == 1:
            return True
        jumping = self.jump_timer[i] > 0
        jc = self.jump_clear[i]
        for p in self.props:
            if p.carrier >= 0 or p.deployed or p.z > 0.05:
                continue
            # A ground prop and anything stacked on it act as one collider.
            pr = p.r
            ptop = self._top(p)
            for q in self.props:
                if q is p or q.carrier >= 0 or q.z <= 0.05:
                    continue
                if abs(q.x - p.x) <= 0.05 and abs(q.y - p.y) <= 0.05:
                    pr = max(pr, q.r)
                    ptop = max(ptop, q.top)
            if jumping and ptop <= jc:
                continue
            rr = pr + r * 0.85
            if (x - p.x) ** 2 + (y - p.y) ** 2 < rr * rr:
                return False
        return True

    def _move_with_collision(self, i: int, dx: float, dy: float) -> tuple[float, float]:
        x0, y0, layer = self.x[i], self.y[i], self.layer[i]
        if abs(dx) < 1e-12 and abs(dy) < 1e-12:
            return x0, y0
        nx, ny = x0 + dx, y0 + dy
        if self._can_stand(i, nx, ny, layer):
            return nx, ny
        if abs(dx) > 1e-12 and self._can_stand(i, x0 + dx, y0, layer):
            return x0 + dx, y0
        if abs(dy) > 1e-12 and self._can_stand(i, x0, y0 + dy, layer):
            return x0, y0 + dy
        return x0, y0

    # --------------------------------------------------------- layer access
    def _deployed_ramps(self) -> list[Prop]:
        return [p for p in self.props if p.deployed and p.type == S.RAMP]

    def _deployed_ladders(self) -> list[Prop]:
        return [p for p in self.props if p.deployed and p.type == S.LADDER]

    def _ladder_at(self, layer: int, x: float, y: float, max_dx: float = 0.55, max_dy: float = 1.25) -> Prop | None:
        for p in self._deployed_ladders():
            if layer == 0:
                if abs(x - p.x) <= max_dx and abs(y - p.y) <= max_dy:
                    return p
            else:
                if abs(x - p.x) <= max_dx and S.LOFT_YMIN - 0.1 <= y <= S.LOFT_YMIN + max_dy:
                    return p
        return None

    def _ramp_at_edge(self, x: float) -> Prop | None:
        for p in self._deployed_ramps():
            if abs(x - p.x) <= 0.55:
                return p
        return None

    # --------------------------------------------------------------- actions
    def _apply_action(self, i: int, move: int, interact: int, target: int, msg: int,
                      seek_phase: bool) -> None:
        if not self.alive[i]:
            return
        if i >= S.N_HIDERS and not seek_phase:
            return  # seekers frozen during prep
        if self.climb_timer[i] > 0:
            self.climb_timer[i] -= 1
            if self.climb_timer[i] == 0:
                nl, tx, ty = self.climb_to[i]
                self.layer[i] = nl
                self.x[i], self.y[i] = tx, ty
            return
        # --- movement -------------------------------------------------------
        dx_u, dy_u = S.MOVE_ACTIONS[int(move)][1], S.MOVE_ACTIONS[int(move)][2]
        speed = S.HIDER_SPEED if i < S.N_HIDERS else S.SEEKER_SPEED
        if self.carry[i] >= 0:
            speed *= S.PROP_TYPES[self.props[self.carry[i]].type]["carry_factor"]
        if self.jump_timer[i] > 0:
            speed *= S.JUMP_SPEED_FACTOR
        moved_dist = 0.0
        if abs(dx_u) > 1e-9 or abs(dy_u) > 1e-9:
            tgt_yaw = math.atan2(dy_u, dx_u)
            dyaw = wrap_angle(tgt_yaw - self.yaw[i])
            max_turn = S.TURN_RATE * S.DT
            self.yaw[i] = wrap_angle(self.yaw[i] + max(-max_turn, min(max_turn, dyaw)))
            step_len = speed * S.DT
            dx, dy = dx_u * step_len, dy_u * step_len
            # Ramp ascent/descent at the loft edge.
            if self.layer[i] == 0 and dy_u > 0.1:
                ramp = self._ramp_at_edge(self.x[i])
                if (ramp is not None and 2.20 <= self.y[i] <= 2.95
                        and self.y[i] + dy > S.LOFT_YMIN - S.AGENT_RADIUS - 1e-9):
                    nx = min(max(self.x[i] + dx, S.LOFT_XMIN + S.AGENT_RADIUS), S.LOFT_XMAX - S.AGENT_RADIUS)
                    ny = S.LOFT_YMIN + S.AGENT_RADIUS + 0.06
                    if self._can_stand(i, nx, ny, 1):
                        self.layer[i] = 1
                        self.x[i], self.y[i] = nx, ny
                        self.stats["ramp_climbs"] += 1
                        self.moved[i] = True
                        dx, dy = 0.0, 0.0
            elif self.layer[i] == 1 and dy_u < -0.1:
                ramp = self._ramp_at_edge(self.x[i])
                if ramp is not None and self.y[i] <= S.LOFT_YMIN + S.AGENT_RADIUS + 0.25:
                    nx = min(max(self.x[i] + dx, S.LOFT_XMIN + S.AGENT_RADIUS), S.LOFT_XMAX - S.AGENT_RADIUS)
                    ny = S.LOFT_YMIN - S.AGENT_RADIUS - 0.08
                    if self._can_stand(i, nx, ny, 0):
                        self.layer[i] = 0
                        self.x[i], self.y[i] = nx, ny
                        self.stats["ramp_climbs"] += 1
                        self.moved[i] = True
                        dx, dy = 0.0, 0.0
            if abs(dx) > 1e-12 or abs(dy) > 1e-12:
                nx, ny = self._move_with_collision(i, dx, dy)
                moved_dist = math.hypot(nx - self.x[i], ny - self.y[i])
                self.x[i], self.y[i] = nx, ny

        # --- interaction ----------------------------------------------------
        started_jump = False
        if interact != S.INTERACT_NONE:
            started_jump = bool(self._do_interact(i, int(interact), int(target), seek_phase))

        # --- carried prop follows --------------------------------------------
        pi = self.carry[i]
        if pi >= 0:
            p = self.props[pi]
            p.x = self.x[i] + math.cos(self.yaw[i]) * 0.58
            p.y = self.y[i] + math.sin(self.yaw[i]) * 0.58
            p.yaw = self.yaw[i]
            p.z = S.LOFT_HEIGHT if self.layer[i] == 1 else 0.0
            p.carrier = i

        # --- jump timers / landing -------------------------------------------
        if self.jump_timer[i] > 0 and not started_jump:
            self.jump_timer[i] -= 1
            if self.jump_timer[i] == 0:
                # Count a vault/jump-over if a prop was passed within reach.
                sx, sy = self.jump_start[i]
                ex, ey = self.x[i], self.y[i]
                mx, my = (sx + ex) * 0.5, (sy + ey) * 0.5
                for p in self.props:
                    if p.carrier >= 0 or p.deployed:
                        continue
                    if min(math.hypot(p.x - mx, p.y - my), math.hypot(p.x - ex, p.y - ey)) <= 0.62:
                        if self._top(p) <= self.jump_clear[i] + 1e-6:
                            if self.jump_ramp[i]:
                                self.stats["vaults"] += 1
                            else:
                                self.stats["vaults"] += 1
                            break
                if not self._can_stand(i, self.x[i], self.y[i], self.layer[i]):
                    sx, sy, sl = self.jump_safe[i]
                    if self._can_stand(i, sx, sy, sl):
                        self.x[i], self.y[i], self.layer[i] = sx, sy, sl
        self.moved[i] = moved_dist > 1e-4 or self.moved[i]

    def _do_interact(self, i: int, interact: int, target: int, seek_phase: bool) -> None:
        prop, reachable = self._target_prop(i, target)
        # Count blocked seeker attempts on locked props (even though it fails).
        if i >= S.N_HIDERS and interact in (S.INTERACT_GRAB, S.INTERACT_PUSH, S.INTERACT_MORTIFY):
            if prop is not None and reachable and self._locked_for(prop, i):
                self.stats["seeker_blocked_attempts"] += 1
                self.events.append({"step": self.step_idx, "type": "blocked_attempt", "agent": i,
                                    "prop": prop.idx, "remaining": int(prop.lock_until - self.step_idx)})
                return

        if interact == S.INTERACT_GRAB:
            if self.carry[i] >= 0:
                self._release_carried(i, deploy=False)
                return
            if prop is None or not reachable:
                return
            if self._locked_for(prop, i):
                return
            if self._has_on_top(prop):
                return
            # Pick up: remove from a stack, cancel deployment.
            prop.carrier = i
            prop.z = S.LOFT_HEIGHT if self.layer[i] == 1 else 0.0
            prop.deployed = False
            self.carry[i] = prop.idx
            self.stats["grabs"] += 1
            self.events.append({"step": self.step_idx, "type": "grab", "agent": i, "prop": prop.idx, "prop_type": prop.name})
            return

        if interact == S.INTERACT_DROP:
            if self.carry[i] >= 0:
                self._release_carried(i, deploy=True)
            return

        if interact == S.INTERACT_PUSH:
            if self.carry[i] >= 0 or prop is None or not reachable or prop.carrier >= 0:
                return
            if self._locked_for(prop, i) or self._has_on_top(prop):
                return
            ddx, ddy = prop.x - self.x[i], prop.y - self.y[i]
            dd = math.hypot(ddx, ddy)
            if dd < 1e-6:
                ddx, ddy, dd = math.cos(self.yaw[i]), math.sin(self.yaw[i]), 1.0
            dist = 0.30 if prop.type == S.HEAVY else (0.55 if prop.type == S.BARREL else 0.40)
            nx = prop.x + ddx / dd * dist
            ny = prop.y + ddy / dd * dist
            if self._prop_dest_free(prop, nx, ny):
                prop.x, prop.y = nx, ny
                self.stats["pushes"] += 1
                self.events.append({"step": self.step_idx, "type": "push", "agent": i, "prop": prop.idx})
            return

        if interact == S.INTERACT_JUMP:
            if self.jump_timer[i] > 0 or self.climb_timer[i] > 0 or self.carry[i] >= 0:
                return
            if self.layer[i] == 1:
                # Hop off the loft's south edge.
                if self.y[i] <= S.LOFT_YMIN + 1.1:
                    nx = min(max(self.x[i], S.LOFT_XMIN + S.AGENT_RADIUS), S.LOFT_XMAX - S.AGENT_RADIUS)
                    ny = S.LOFT_YMIN - S.AGENT_RADIUS - 0.08
                    if self._can_stand(i, nx, ny, 0):
                        ramp = self._ramp_at_edge(nx)
                        self.jump_safe[i] = (nx, ny, 0)
                        self.jump_start[i] = (nx, ny)
                        self.jump_counted[i] = False
                        self.layer[i] = 0
                        self.x[i], self.y[i] = nx, ny
                        self.jump_timer[i] = S.JUMP_STEPS
                        self.jump_clear[i] = 1.2 if ramp is not None else S.JUMP_CLEAR_PLAIN
                        self.jump_ramp[i] = False
                        self.stats["jumps"] += 1
                        return True
                return True
            ramp = None
            for p in self._deployed_ramps():
                if math.hypot(p.x - self.x[i], p.y - self.y[i]) <= S.RAMP_JUMP_RANGE:
                    ramp = p
                    break
            self.jump_clear[i] = S.JUMP_CLEAR_RAMP if ramp is not None else S.JUMP_CLEAR_PLAIN
            self.jump_ramp[i] = ramp is not None
            self.jump_timer[i] = S.JUMP_STEPS
            self.jump_safe[i] = (self.x[i], self.y[i], self.layer[i])
            self.jump_start[i] = (self.x[i], self.y[i])
            self.jump_counted[i] = False
            self.stats["jumps"] += 1
            if ramp is not None:
                self.stats["ramp_jumps"] += 1
                self.events.append({"step": self.step_idx, "type": "ramp_jump", "agent": i})
            return True

        if interact == S.INTERACT_CLIMB:
            if self.carry[i] >= 0 or self.climb_timer[i] > 0 or self.jump_timer[i] > 0:
                return
            lad = self._ladder_at(self.layer[i], self.x[i], self.y[i])
            if lad is None:
                return
            self.climb_start[i] = (self.x[i], self.y[i], self.layer[i])
            if self.layer[i] == 0:
                self.climb_to[i] = (1, min(max(lad.x, S.LOFT_XMIN + S.AGENT_RADIUS), S.LOFT_XMAX - S.AGENT_RADIUS),
                                    S.LOFT_YMIN + S.AGENT_RADIUS + 0.22)
            else:
                self.climb_to[i] = (0, min(max(lad.x, -S.LOFT_XMAX + S.AGENT_RADIUS), S.LOFT_XMAX - S.AGENT_RADIUS),
                                    S.LOFT_YMIN - S.AGENT_RADIUS - 0.12)
            self.climb_timer[i] = S.CLIMB_STEPS
            self.stats["ladder_climbs"] += 1
            self.events.append({"step": self.step_idx, "type": "ladder_climb", "agent": i})
            return

        if interact == S.INTERACT_MORTIFY:
            if i >= S.N_HIDERS or not seek_phase:
                return
            if self.charges[i] <= 0 or self.cooldown[i] > 0:
                return
            if prop is None or not reachable:
                return
            if prop.lock_until > self.step_idx:
                return
            prop.lock_until = self.step_idx + S.MORTIFY_LOCK_STEPS
            self.charges[i] -= 1
            self.cooldown[i] = S.MORTIFY_COOLDOWN_STEPS
            self.stats["mortify_casts"] += 1
            self.events.append({"step": self.step_idx, "type": "mortify", "agent": i, "prop": prop.idx,
                                "prop_type": prop.name, "unlock_step": int(prop.lock_until)})
            return

    # ------------------------------------------------------------- messages
    def _deliver_messages(self, msgs: Iterable[int], seek_phase: bool) -> None:
        self.inbox = [[] for _ in range(S.N_AGENTS)]
        if not self.comm:
            for i, tok in enumerate(msgs):
                if int(tok) > 0 and self.alive[i]:
                    self.stats["messages_sent"] += 1
                    self.stats["messages_dropped"] += 1
            return
        for i, tok in enumerate(msgs):
            tok = int(tok)
            if tok <= 0 or not self.alive[i]:
                continue
            if i >= S.N_HIDERS and not seek_phase:
                continue
            self.stats["messages_sent"] += 1
            base = 0 if i < S.N_HIDERS else S.N_HIDERS
            any_delivered = False
            for j in range(base, base + 5):
                if j == i or not self.alive[j]:
                    continue
                d = math.hypot(self.x[j] - self.x[i], self.y[j] - self.y[i])
                if self.layer[i] == self.layer[j] and d <= S.RADIO_RANGE:
                    if len(self.inbox[j]) < S.RADIO_INBOX:
                        self.inbox[j].append((tok, i, 0.0, 0.0))
                        self.stats["messages_delivered"] += 1
                        any_delivered = True
                    else:
                        self.stats["messages_dropped"] += 1
            if not any_delivered and len(self.inbox[min(i + 1, S.N_AGENTS - 1)]) >= 0:
                # nothing in range: count as dropped once, not per missing teammate
                self.stats["messages_dropped"] += 1

    # ------------------------------------------------------------------ step
    def step(self, move: np.ndarray, interact: np.ndarray, target: np.ndarray,
             msg: np.ndarray | None = None) -> dict[str, Any]:
        if self.done:
            raise RuntimeError("step() called on a finished episode; call reset()")
        if msg is None:
            msg = np.zeros(S.N_AGENTS, dtype=np.int64)
        move = [int(v) for v in move]
        interact = [int(v) for v in interact]
        target = [int(v) for v in target]
        msg = [int(v) for v in msg]
        self._last_actions = (np.asarray(move), np.asarray(interact), np.asarray(target), np.asarray(msg))
        seek_phase = self.step_idx >= S.PREP_STEPS
        events_before = len(self.events)
        self.moved = [False] * S.N_AGENTS

        for i in range(S.N_AGENTS):
            self._apply_action(i, move[i], interact[i], target[i], msg[i], seek_phase)

        # Cooldowns tick down.
        for i in range(S.N_HIDERS):
            if self.cooldown[i] > 0:
                self.cooldown[i] -= 1

        # A hider is hidden exactly when no living seeker can currently see it.
        # Use the same FOV/range/LOS predicate for the reward and capture rule.
        captures_this_step = 0
        any_visible_hider = False
        if seek_phase:
            visible_hiders = [
                self.alive[h] and any(self._can_see(sk, h) for sk in range(S.N_SEEKERS, S.N_AGENTS))
                for h in range(S.N_HIDERS)
            ]
            any_visible_hider = any(visible_hiders)
            if any_visible_hider:
                self.stats["hider_visible_steps"] += 1
            else:
                self.stats["hider_hidden_steps"] += 1

            for h, seen in enumerate(visible_hiders):
                if not seen:
                    continue
                for sk in range(S.N_SEEKERS, S.N_AGENTS):
                    if not self.alive[sk] or not self._can_see(sk, h):
                        continue
                    if math.hypot(self.x[sk] - self.x[h], self.y[sk] - self.y[h]) > S.CAPTURE_RADIUS:
                        continue
                    self._release_silent(h)
                    self.alive[h] = False
                    self.in_zone[h] = False
                    captures_this_step += 1
                    self.stats["captures"] += 1
                    self.events.append({"step": self.step_idx, "type": "capture", "hider": h, "seeker": sk})
                    break

        # Mortify lock telemetry and zone status.
        for p in self.props:
            if p.lock_until > self.step_idx:
                self.stats["prop_lock_steps"] += 1
        for i in range(S.N_AGENTS):
            if self.alive[i]:
                self.in_zone[i] = self._in_zone(i)
                if self.in_zone[i]:
                    self.stats["conceal_steps"] += 1

        self._update_visibility(memory=True)

        # Messages (delivered after moves; visible in next obs).
        self._deliver_messages(msg, seek_phase)

        # Team reward: zero-sum. Visibility is the primary seek-phase objective;
        # captures and visible-target progress remain aligned secondary signals.
        r_seeker = S.CAPTURE_REWARD * captures_this_step
        if seek_phase:
            r_seeker += S.VISIBILITY_REWARD if any_visible_hider else -S.VISIBILITY_REWARD
            cur_min = None
            for sk in range(S.N_SEEKERS, S.N_AGENTS):
                if not self.alive[sk]:
                    continue
                for h in range(S.N_HIDERS):
                    if self.visible[sk][h]:
                        d = math.hypot(self.x[sk] - self.x[h], self.y[sk] - self.y[h])
                        if cur_min is None or d < cur_min:
                            cur_min = d
            if cur_min is not None and self.prev_min_vis is not None:
                delta = (self.prev_min_vis - cur_min) / 0.5
                r_seeker += S.SHAPING_REWARD * max(-1.0, min(1.0, delta))
            self.prev_min_vis = cur_min

        alive_hiders = sum(1 for h in range(S.N_HIDERS) if self.alive[h])
        terminal = False
        if seek_phase and alive_hiders == 0:
            self.done = True
            self.winner = S.WINNER_SEEKER
            terminal = True
        if self.step_idx >= S.TOTAL_STEPS - 1 and not self.done:
            self.done = True
            self.winner = S.WINNER_HIDER if alive_hiders > 0 else S.WINNER_SEEKER
            terminal = True
        if terminal:
            r_seeker += S.WIN_REWARD if self.winner == S.WINNER_SEEKER else -S.WIN_REWARD
            self.events.append({"step": self.step_idx, "type": "terminal", "winner": "hider" if self.winner == S.WINNER_HIDER else "seeker"})
        r_hider = -r_seeker
        self.seeker_return += r_seeker
        self.hider_return += r_hider
        self.step_idx += 1
        return {
            "done": self.done,
            "winner": self.winner,
            "rewards": {"hider": r_hider, "seeker": r_seeker},
            "events": self.events[events_before:],
            "step": self.step_idx - 1,
        }

    # ---------------------------------------------------------- observations
    def _self_masks(self, i: int, nearest: list[tuple[float, int]] | None = None) -> dict[str, list[int]]:
        seek_phase = self.step_idx >= S.PREP_STEPS
        hider = i < S.N_HIDERS
        carry = self.carry[i]
        if nearest is None:
            nearest = self._nearest_props(i)
        target0 = None
        if nearest:
            target0 = self.props[nearest[0][1]]
        reach0 = bool(nearest) and nearest[0][0] <= S.PROP_REACH
        # Interact mask (7)
        im = [0] * S.NUM_INTERACT_ACTIONS
        im[S.INTERACT_NONE] = 1
        if carry >= 0:
            im[S.INTERACT_GRAB] = 1          # toggle release
            im[S.INTERACT_DROP] = 1          # deploy / drop
        else:
            if reach0 and target0 is not None and not self._locked_for(target0, i) and not self._has_on_top(target0):
                im[S.INTERACT_GRAB] = 1
                im[S.INTERACT_PUSH] = 1
        if self.jump_timer[i] == 0 and self.climb_timer[i] == 0 and carry < 0:
            im[S.INTERACT_JUMP] = 1
            if self._ladder_at(self.layer[i], self.x[i], self.y[i]) is not None:
                im[S.INTERACT_CLIMB] = 1
        if (hider and seek_phase and self.charges[i] > 0 and self.cooldown[i] == 0
                and reach0 and target0 is not None and target0.lock_until <= self.step_idx):
            im[S.INTERACT_MORTIFY] = 1
        # Target mask (7): auto + reachable nearest props
        tm = [0] * S.NUM_TARGET_ACTIONS
        tm[0] = 1
        for k in range(min(S.PROP_SLOTS, len(nearest))):
            if nearest[k][0] <= S.PROP_REACH:
                tm[1 + k] = 1
        mm = [1] * S.NUM_MOVE_ACTIONS
        gm = [1] * S.NUM_MSG_TOKENS
        return {"move": mm, "interact": im, "target": tm, "msg": gm}

    def build_obs_masks(self, i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return obs (244,), masks move/interact/target/msg, and can_act flag."""
        seek_phase = 1.0 if self.step_idx >= S.PREP_STEPS else 0.0
        hider = i < S.N_HIDERS
        obs = np.zeros(S.OBS_DIM, dtype=np.float32)
        o = 0
        nearest = self._nearest_props(i)
        masks = self._self_masks(i, nearest)
        carry = self.carry[i]
        carry_code = (self.props[carry].type + 1) / 7.0 if carry >= 0 else 0.0
        elapsed = self.step_idx * S.DT
        time_left = max(0.0, S.TOTAL_STEPS * S.DT - elapsed)
        prep_left = max(0.0, (S.PREP_STEPS - min(self.step_idx, S.PREP_STEPS))) / S.PREP_STEPS
        self_feat = [
            self.x[i] / S.HALF, self.y[i] / S.HALF, math.sin(self.yaw[i]), math.cos(self.yaw[i]),
            1.0 if self.alive[i] else 0.0, float(self.layer[i]), carry_code,
            self.charges[i] / S.MORTIFY_CHARGES, self.cooldown[i] / S.MORTIFY_COOLDOWN_STEPS,
            self.jump_timer[i] / S.JUMP_STEPS, self.climb_timer[i] / S.CLIMB_STEPS,
            seek_phase, time_left / (S.TOTAL_STEPS * S.DT), prep_left,
            1.0 if self.moved[i] else 0.0, 1.0 if self.in_zone[i] else 0.0,
            float(masks["interact"][S.INTERACT_MORTIFY]), float(masks["interact"][S.INTERACT_GRAB]),
            float(masks["interact"][S.INTERACT_DROP]), float(masks["interact"][S.INTERACT_PUSH]),
            float(masks["interact"][S.INTERACT_JUMP]), float(masks["interact"][S.INTERACT_CLIMB]),
        ]
        obs[o:o + 22] = self_feat
        o += 22
        # Teammates (4 slots, 8 features)
        own_base = 0 if i < S.N_HIDERS else S.N_HIDERS
        mates = [own_base + k for k in range(5) if own_base + k != i]
        for k in range(S.ALLY_SLOTS):
            if k < len(mates):
                j = mates[k]
                if self.visible[i][j]:
                    dx, dy = self.x[j] - self.x[i], self.y[j] - self.y[i]
                    d = math.hypot(dx, dy)
                    cc = (self.props[self.carry[j]].type + 1) / 7.0 if self.carry[j] >= 0 else 0.0
                    obs[o:o + 8] = [dx / S.HALF, dy / S.HALF, 1.0, float(self.layer[j]), cc,
                                    1.0 if d <= S.RADIO_RANGE else 0.0,
                                    1.0 if self.in_zone[j] else 0.0, min(d, 9.0) / S.HALF]
            o += 8
        # Opponents (5 slots, 10 features)
        opp_base = S.N_HIDERS if i < S.N_HIDERS else 0
        for k in range(S.N_SEEKERS):
            j = opp_base + k
            mem = self.mem[i][k]
            if self.visible[i][j]:
                cc = (self.props[self.carry[j]].type + 1) / 7.0 if self.carry[j] >= 0 else 0.0
                mx, my, age, last_layer, last_carry, last_in_zone = (
                    self.x[j], self.y[j], 0, self.layer[j], cc, 1.0 if self.in_zone[j] else 0.0)
            elif mem is not None:
                mx, my, age, last_layer, last_carry, last_in_zone = mem
            else:
                o += 10
                continue
            dx, dy = mx - self.x[i], my - self.y[i]
            d = math.hypot(dx, dy)
            seen_now = 1.0 if self.visible[i][j] else 0.0
            obs[o:o + 10] = [dx / S.HALF, dy / S.HALF, d / S.HALF, seen_now, age / S.MEMORY_TTL_STEPS,
                             1.0, 1.0, float(last_layer), last_carry, last_in_zone]
            o += 10
        # Nearest props (6 slots, 14 features)
        for k in range(S.PROP_SLOTS):
            if k < len(nearest):
                d, pi = nearest[k]
                p = self.props[pi]
                dx, dy = p.x - self.x[i], p.y - self.y[i]
                lock_left = max(0, p.lock_until - self.step_idx)
                blocks = 1.0 if (p.top >= S.LOW_CRATE_BLOCK_LOS and p.carrier < 0) else 0.0
                obs[o:o + 14] = [
                    1.0, (p.type + 1) / 7.0, dx / S.HALF, dy / S.HALF, d / S.HALF,
                    math.sin(p.yaw), math.cos(p.yaw), p.z / 1.5, self._top(p) / 2.0,
                    lock_left / S.MORTIFY_LOCK_STEPS,
                    1.0 if p.carrier == i else 0.0, 1.0 if (p.carrier >= 0 and p.carrier != i) else 0.0,
                    1.0 if p.deployed else 0.0, blocks,
                ]
            o += 14
        # Inbox (4 slots, 4 features)
        ib = self.inbox[i] if self.comm else []
        for k in range(S.INBOX_SLOTS):
            if k < len(ib):
                tok, _sender, _dx, _dy = ib[k]
                obs[o:o + 4] = [tok / S.NUM_MSG_TOKENS, 0.0, 0.0, 1.0]
            o += 4
        # Local 5x5 occupancy grid around agent (world aligned), 25 features.
        visible_prop_ids = {pi for _dist, pi in nearest}
        cell = S.LOCAL_GRID_CELL
        half_cells = S.LOCAL_GRID // 2
        layer = self.layer[i]
        px, py = self.x[i], self.y[i]
        for gx in range(-half_cells, half_cells + 1):
            for gy in range(-half_cells, half_cells + 1):
                cx = px + gx * cell
                cy = py + gy * cell
                blocked = 0.0
                if cx < -S.HALF + 0.3 or cx > S.HALF - 0.3 or cy < -S.HALF + 0.3 or cy > S.HALF - 0.3:
                    blocked = 1.0
                elif layer == 0 and self._pos_in_any_fixed(cx, cy, 0.25, 0, include_loft=True):
                    blocked = 1.0
                elif layer == 1 and self._pos_in_any_fixed(cx, cy, 0.05, 1, include_loft=True):
                    blocked = 1.0
                elif layer == 0:
                    for p in self.props:
                        if (p.idx not in visible_prop_ids or p.carrier >= 0
                                or p.deployed or p.z >= S.LOFT_HEIGHT - 0.05):
                            continue
                        if math.hypot(cx - p.x, cy - p.y) <= p.r + 0.1:
                            blocked = 1.0
                            break
                obs[o] = blocked
                o += 1
        # Zones (5 x 3)
        for _zn, zx, zy, zl, zr in S.HIDING_ZONES:
            dx, dy = zx - self.x[i], zy - self.y[i]
            on = 1.0 if (zl == self.layer[i] and math.hypot(dx, dy) <= zr) else 0.0
            obs[o:o + 3] = [dx / S.HALF, dy / S.HALF, on]
            o += 3
        assert o == S.OBS_DIM, (o, S.OBS_DIM)
        can_act = 1.0 if (self.alive[i] and (hider or self.step_idx >= S.PREP_STEPS)) else 0.0
        return (obs,
                np.asarray(masks["move"], dtype=np.uint8),
                np.asarray(masks["interact"], dtype=np.uint8),
                np.asarray(masks["target"], dtype=np.uint8),
                np.asarray(masks["msg"], dtype=np.uint8),
                np.asarray(can_act, dtype=np.float32))

    def team_active_indices(self, team: str) -> list[int]:
        if team == "hider":
            return [k for k in range(5) if self.alive[k]]
        return [k for k in range(5) if self.alive[S.N_HIDERS + k]]

    def global_state(self) -> np.ndarray:
        gs = np.zeros(S.GS_DIM, dtype=np.float32)
        o = 0
        for i in range(S.N_AGENTS):
            carry = self.carry[i]
            cc = (self.props[carry].type + 1) / 7.0 if carry >= 0 else 0.0
            gs[o:o + 12] = [
                self.x[i] / S.HALF, self.y[i] / S.HALF, math.sin(self.yaw[i]), math.cos(self.yaw[i]),
                1.0 if self.alive[i] else 0.0, float(self.layer[i]), cc,
                self.charges[i] / S.MORTIFY_CHARGES, self.cooldown[i] / S.MORTIFY_COOLDOWN_STEPS,
                self.jump_timer[i] / S.JUMP_STEPS, self.climb_timer[i] / S.CLIMB_STEPS,
                1.0 if self.in_zone[i] else 0.0,
            ]
            o += 12
        for p in self.props:
            lock_left = max(0, p.lock_until - self.step_idx)
            gs[o:o + 10] = [
                p.x / S.HALF, p.y / S.HALF, math.sin(p.yaw), math.cos(p.yaw), p.z / 1.5,
                (p.type + 1) / 7.0, lock_left / S.MORTIFY_LOCK_STEPS,
                (p.carrier + 1) / float(S.N_AGENTS + 1), 1.0 if p.deployed else 0.0, self._top(p) / 2.0,
            ]
            o += 10
        alive_h = sum(1 for h in range(S.N_HIDERS) if self.alive[h])
        seek_phase = 1.0 if self.step_idx >= S.PREP_STEPS else 0.0
        elapsed = self.step_idx * S.DT
        time_left = max(0.0, S.TOTAL_STEPS * S.DT - elapsed)
        prep_left = max(0.0, (S.PREP_STEPS - min(self.step_idx, S.PREP_STEPS))) / S.PREP_STEPS
        gs[o:o + 4] = [seek_phase, time_left / (S.TOTAL_STEPS * S.DT), prep_left, alive_h / 5.0]
        o += 4
        assert o == S.GS_DIM, (o, S.GS_DIM)
        return gs

    # ------------------------------------------------------------- diagnostics
    def summary(self) -> dict[str, Any]:
        alive_h = int(sum(1 for h in range(S.N_HIDERS) if self.alive[h]))
        return {
            "winner": "hider" if self.winner == S.WINNER_HIDER else "seeker",
            "steps": int(self.step_idx),
            "captures": int(self.stats["captures"]),
            "hider_return": round(self.hider_return, 6),
            "seeker_return": round(self.seeker_return, 6),
            **{k: int(v) for k, v in self.stats.items()},
            "alive_hiders": alive_h,
        }
