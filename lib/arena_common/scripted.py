"""Scripted baseline policies used for demos, BC warm-start and evaluation.

These are deliberately self-contained hand-written heuristics that read the
simulator state (map-aware baselines).  Learned policies never call this file.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import spec as S
from .navigation import next_waypoint

DIRS = [(0.0, 0.0)] + [(dx, dy) for _n, dx, dy in S.MOVE_ACTIONS[1:]]


def _unit(dx: float, dy: float) -> tuple[float, float, float]:
    d = math.hypot(dx, dy)
    if d < 1e-9:
        return 0.0, 0.0, 0.0
    return dx / d, dy / d, d


def _move_action_toward(i: int, core: Any, tx: float, ty: float, stop_dist: float = 0.25,
                        detour_angle: float = 0.0) -> int:
    x, y = core.x[i], core.y[i]
    layer = core.layer[i]
    ux, uy, d = _unit(tx - x, ty - y)
    if d <= stop_dist:
        return 0
    if layer == 0 and d > 0.9:
        wx, wy = next_waypoint(x, y, tx, ty)
        ux, uy, _d2 = _unit(wx - x, wy - y)
    if detour_angle != 0.0:
        c, s = math.cos(detour_angle), math.sin(detour_angle)
        ux, uy = ux * c - uy * s, ux * s + uy * c
    # Check a short look-ahead so we prefer directions that are actually open.
    step = 0.42
    best_a, best_score = 0, -1e9
    for a in range(1, S.NUM_MOVE_ACTIONS):
        vx, vy = DIRS[a]
        ok = core._can_stand(i, x + vx * step, y + vy * step, layer)
        if not ok:
            continue
        score = vx * ux + vy * uy
        if score > best_score + 1e-9:
            best_score, best_a = score, a
    return best_a


def _slot_for(core: Any, i: int, prop_idx: int) -> int:
    near = core._nearest_props(i)
    for k, (_d, pi) in enumerate(near[:S.PROP_SLOTS]):
        if pi == prop_idx:
            return k + 1
    return 0


class ScriptedPolicy:
    """Stateful hider/seeker heuristic controller for one team."""

    def __init__(self, role: str):
        if role not in S.TEAMS:
            raise ValueError(role)
        self.role = role
        self.reset()

    def reset(self) -> None:
        self.last_xy = [(0.0, 0.0)] * 5
        self.stuck = [0] * 5
        self.detour_timer = [0] * 5
        self.detour_sign = [1] * 5
        self.zone_ptr = [k % S.N_ZONES for k in range(5)]
        self.zone_hold = [0] * 5
        self.wait = [0] * 5
        self.pending_target: dict[int, int] = {}

    # ------------------------------------------------------------- helpers
    def _stuck_update(self, k: int, i: int, core: Any, moving: bool) -> float:
        x, y = core.x[i], core.y[i]
        lx, ly = self.last_xy[k]
        moved = math.hypot(x - lx, y - ly)
        if moving and moved < 0.035:
            self.stuck[k] += 1
            if self.stuck[k] >= 3:
                self.detour_timer[k] = 6
                self.detour_sign[k] = 1 if ((k + core.step_idx) % 2 == 0) else -1
                self.stuck[k] = 0
        else:
            self.stuck[k] = max(0, self.stuck[k] - 1)
        self.last_xy[k] = (x, y)
        ang = 0.0
        if self.detour_timer[k] > 0:
            self.detour_timer[k] -= 1
            ang = self.detour_sign[k] * math.radians(65.0)
        return ang

    def _nearest_visible(self, core: Any, i: int, other_team_base: int, max_d: float = 99.0):
        best, best_d = None, 1e9
        for j in range(other_team_base, other_team_base + 5):
            if core.alive[j] and core.visible[i][j]:
                d = math.hypot(core.x[j] - core.x[i], core.y[j] - core.y[i])
                if d < best_d and d <= max_d:
                    best, best_d = j, d
        return best, best_d

    def _reachable_prop(self, core: Any, i: int, pred, claims: set[int] | None = None,
                        max_dist: float = S.PROP_REACH) -> int | None:
        best, best_d = None, 1e9
        for p in core.props:
            if p.carrier >= 0 or p.carrier == i:
                continue
            if claims is not None and p.idx in claims:
                continue
            if _dist(core.x[i], core.y[i], p.x, p.y) > max_dist:
                continue
            if pred(p):
                d = _dist(core.x[i], core.y[i], p.x, p.y)
                if d < best_d:
                    best, best_d = p.idx, d
        return best

    def _maybe_mortify(self, core: Any, i: int, sk_idx: int | None, sk_dist: float) -> tuple[int, int] | None:
        if core.step_idx < S.PREP_STEPS:
            return None
        if core.charges[i] <= 0 or core.cooldown[i] > 0:
            return None
        if sk_idx is None or sk_dist > 4.2:
            return None
        # Prefer a blocking (tall) prop within reach, else nearest reachable prop.
        cand = self._reachable_prop(
            core, i, lambda p: p.lock_until <= core.step_idx and core._top(p) >= S.LOW_CRATE_BLOCK_LOS)
        if cand is None:
            cand = self._reachable_prop(core, i, lambda p: p.lock_until <= core.step_idx)
        if cand is None:
            return None
        return S.INTERACT_MORTIFY, _slot_for(core, i, cand)

    # -------------------------------------------------------------- hiders
    def _build_target(self, core: Any, k: int) -> tuple[float, float]:
        # Fixed per-builder target keeps claims stable (no target flipping).
        zname = S.HIDING_ZONES[k % 4][0]
        ox, oy = S.ZONE_BUILD_OFFSETS[zname][0]
        return ox, oy

    def _builder_claim(self, core: Any, k: int, i: int, claims: set[int]) -> int | None:
        tx, ty = self._build_target(core, k)
        best, best_d = None, 1e9
        for p in core.props:
            if p.type not in (S.HEAVY, S.LIGHT):
                continue
            if p.carrier >= 0 or p.idx in claims or p.lock_until > core.step_idx:
                continue
            if p.deployed:
                continue
            if math.hypot(p.x - tx, p.y - ty) < 1.20:
                continue  # already at this build point
            d = math.hypot(p.x - core.x[i], p.y - core.y[i])
            if d < best_d:
                best, best_d = p.idx, d
        return best

    def _hider_act(self, core: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        move = np.zeros(S.N_AGENTS, dtype=np.int64)
        inter = np.zeros(S.N_AGENTS, dtype=np.int64)
        targ = np.zeros(S.N_AGENTS, dtype=np.int64)
        msg = np.zeros(S.N_AGENTS, dtype=np.int64)
        nh = core.team_size[0]
        active = list(range(nh))
        if not active:
            return move, inter, targ, msg
        engineer = active[-1] if len(active) >= 3 else None
        builders = [k for k in active if k != engineer]
        claims: set[int] = set()
        builder_claims: dict[int, int | None] = {}
        for k in builders:
            c = self._builder_claim(core, k, k, claims)
            builder_claims[k] = c
            if c is not None:
                claims.add(c)
        engineer_claim = None
        if engineer is not None:
            engineer_claim = self._engineer_claim(core, engineer, claims)
            if engineer_claim is not None:
                claims.add(engineer_claim)

        for k in active:
            i = k
            if not core.alive[i]:
                continue
            sk_idx, sk_d = self._nearest_visible(core, i, S.N_HIDERS)
            carrying = core.carry[i] >= 0
            # 1) Mortify when a seeker approaches and we stand by a prop.
            if sk_idx is not None and sk_d <= 4.0 and core.step_idx >= S.PREP_STEPS:
                m = self._maybe_mortify(core, i, sk_idx, sk_d)
                if m is not None and sk_d > 1.9:
                    inter[i], targ[i] = m
                    msg[i] = 4
                    continue
            # 2) Flee when a visible seeker is close.
            if sk_idx is not None and sk_d <= 2.65:
                if carrying:
                    inter[i] = S.INTERACT_GRAB  # toggle release, no deploy
                    msg[i] = 2
                ax = core.x[i] - core.x[sk_idx]
                ay = core.y[i] - core.y[sk_idx]
                ux, uy, _ = _unit(ax, ay)
                ang = self._stuck_update(k, i, core, True)
                move[i] = _move_action_toward(i, core, core.x[i] + ux * 2.0, core.y[i] + uy * 2.0, 0.05, ang)
                if msg[i] == 0:
                    msg[i] = 2
                continue
            if k == engineer and engineer is not None:
                self._engineer_step(core, k, i, engineer_claim if engineer_claim is not None else -1,
                                    move, inter, targ, msg)
            else:
                self._builder_step(core, k, i, builder_claims.get(k), move, inter, targ, msg)
        return move, inter, targ, msg

    def _builder_step(self, core: Any, k: int, i: int, claim: int | None,
                      move, inter, targ, msg) -> None:
        tx, ty = self._build_target(core, k)
        carrying = core.carry[i]
        if carrying >= 0:
            p = core.props[carrying]
            d = math.hypot(core.x[i] - tx, core.y[i] - ty)
            ang = self._stuck_update(k, i, core, d > 0.35)
            if d <= 0.58:
                inter[i] = S.INTERACT_DROP
                msg[i] = 3
            else:
                move[i] = _move_action_toward(i, core, tx, ty, 0.2, ang)
                msg[i] = 3
            return
        if claim is not None:
            p = core.props[claim]
            d = math.hypot(core.x[i] - p.x, core.y[i] - p.y)
            ang = self._stuck_update(k, i, core, d > S.PROP_REACH * 0.8)
            if d <= S.PROP_REACH * 0.90:
                inter[i] = S.INTERACT_GRAB
                targ[i] = _slot_for(core, i, claim)
            else:
                move[i] = _move_action_toward(i, core, p.x, p.y, 0.15, ang)
            msg[i] = 3
            return
        # No useful crate left: guard the zone.
        zx, zy, _zl, _zr = S.HIDING_ZONES[k % 4][1:5]
        d = math.hypot(core.x[i] - zx, core.y[i] - zy)
        ang = self._stuck_update(k, i, core, d > 0.5)
        if d > 0.45:
            move[i] = _move_action_toward(i, core, zx, zy, 0.15, ang)
            msg[i] = 3 if core.step_idx < S.PREP_STEPS else 0
        else:
            msg[i] = 0

    def _engineer_claim(self, core: Any, k: int, claims: set[int]) -> int | None:
        # Prefer ladder then ramp when both nearby, otherwise nearest.
        best, best_score = None, 1e9
        for p in core.props:
            if p.type not in (S.RAMP, S.LADDER) or p.deployed or p.carrier >= 0 or p.idx in claims:
                continue
            if p.lock_until > core.step_idx:
                continue
            d = math.hypot(p.x - core.x[k], p.y - core.y[k])
            score = d + (0.0 if p.type == S.LADDER else 1.5)
            if score < best_score:
                best, best_score = p.idx, score
        return best

    def _engineer_step(self, core: Any, k: int, i: int, claim: int, move, inter, targ, msg) -> None:
        carrying = core.carry[i]
        if core.layer[i] == 1:
            # On the loft: stay in the loft zone, jump off if a seeker climbs up.
            sk_idx, sk_d = self._nearest_visible(core, i, S.N_HIDERS, max_d=3.2)
            if sk_idx is not None and sk_d <= 2.6:
                if core.y[i] <= S.LOFT_YMIN + 0.9:
                    inter[i] = S.INTERACT_JUMP
                else:
                    move[i] = _move_action_toward(i, core, core.x[i], S.LOFT_YMIN + 0.2, 0.05, 0.0)
                msg[i] = 2
                return
            d = math.hypot(core.x[i] - 0.0, core.y[i] - 3.62)
            ang = self._stuck_update(k, i, core, d > 0.4)
            if d > 0.35:
                move[i] = _move_action_toward(i, core, 0.0, 3.62, 0.1, ang)
            msg[i] = 0
            return
        if carrying >= 0:
            d = math.hypot(core.x[i] - 0.0, core.y[i] - S.LOFT_EDGE_SNAP_Y)
            ang = self._stuck_update(k, i, core, d > 0.4)
            if d <= 0.55:
                inter[i] = S.INTERACT_DROP
                msg[i] = 3
            else:
                move[i] = _move_action_toward(i, core, 0.0, S.LOFT_EDGE_SNAP_Y, 0.15, ang)
                msg[i] = 3
            return
        deployed_ladders = core._deployed_ladders()
        deployed_ramps = core._deployed_ramps()
        # Access kit: deploy a ladder first, then (during the prep phase)
        # also drop a ramp at the edge so both routes exist; then climb.
        want_more = (not deployed_ladders) or (not deployed_ramps and core.step_idx < S.PREP_STEPS + 4)
        if want_more and claim >= 0:
            p = core.props[claim]
            d = math.hypot(core.x[i] - p.x, core.y[i] - p.y)
            ang = self._stuck_update(k, i, core, d > S.PROP_REACH * 0.8)
            if d <= S.PROP_REACH * 0.90:
                inter[i] = S.INTERACT_GRAB
                targ[i] = _slot_for(core, i, claim)
            else:
                move[i] = _move_action_toward(i, core, p.x, p.y, 0.15, ang)
            msg[i] = 3
            return
        ladder = core._ladder_at(0, core.x[i], core.y[i], max_dx=0.55, max_dy=1.35)
        if deployed_ladders:
            lad = min(deployed_ladders, key=lambda p: abs(p.x) + 0.2 * p.idx)
            d = math.hypot(core.x[i] - lad.x, core.y[i] - 2.35)
            ang = self._stuck_update(k, i, core, d > 0.3)
            if ladder is not None:
                inter[i] = S.INTERACT_CLIMB
            elif 0.45 <= core.y[i] <= 2.9 and abs(core.x[i] - lad.x) <= 0.65:
                inter[i] = S.INTERACT_CLIMB if math.hypot(core.x[i] - lad.x, core.y[i] - lad.y) <= 1.35 else 0
                if inter[i] == 0:
                    move[i] = _move_action_toward(i, core, lad.x, 2.35, 0.1, ang)
            else:
                move[i] = _move_action_toward(i, core, lad.x, 2.35, 0.12, ang)
            msg[i] = 3
            return
        if deployed_ramps:
            r = min(deployed_ramps, key=lambda p: abs(p.x) + 0.2 * p.idx)
            ang = self._stuck_update(k, i, core, abs(core.x[i] - r.x) > 0.25 or abs(core.y[i] - 2.3) > 0.3)
            if abs(core.x[i] - r.x) <= 0.5 and core.y[i] >= 2.3:
                # Walk north up the ramp.
                move[i] = _move_action_toward(i, core, r.x, 3.5, 0.05, 0.0)
            else:
                move[i] = _move_action_toward(i, core, r.x, 2.35, 0.12, ang)
            msg[i] = 3
            return
        # Nothing to deploy: guard near the loft approach.
        d = math.hypot(core.x[i] - 0.0, core.y[i] - 2.1)
        ang = self._stuck_update(k, i, core, d > 0.4)
        if d > 0.35:
            move[i] = _move_action_toward(i, core, 0.0, 2.1, 0.15, ang)
        msg[i] = 3 if core.step_idx < S.PREP_STEPS else 0

    # ------------------------------------------------------------- seekers
    def _pushable(self, core: Any, sk: int, gx: float, gy: float, line_only: bool = True):
        """Choose a prop to push toward (gx, gy).  Returns (prop_idx, locked)."""
        x, y = core.x[sk], core.y[sk]
        ux, uy, _ = _unit(gx - x, gy - y)
        cands_unlocked, cands_locked = [], []
        for p in core.props:
            if p.carrier >= 0 or p.deployed or p.idx == core.carry[sk]:
                continue
            if p.z >= S.LOFT_HEIGHT - 0.1:
                continue
            d = math.hypot(p.x - x, p.y - y)
            if d > S.PROP_REACH * 0.95:
                continue
            px, py, pd = _unit(p.x - x, p.y - y)
            if pd <= 0:
                continue
            dotp = px * ux + py * uy
            if dotp < 0.55:
                continue
            if line_only and math.hypot(px - ux, py - uy) > 0.55:
                continue
            gd = math.hypot(gx - x, gy - y)
            if d > gd - 0.15:
                continue
            if core._has_on_top(p):
                continue
            if core._locked_for(p, sk):
                cands_locked.append((d, p.idx))
            else:
                cands_unlocked.append((d - 0.1 * (1.0 if p.top >= S.LOW_CRATE_BLOCK_LOS else 0.0), p.idx))
        if cands_unlocked:
            cands_unlocked.sort()
            return cands_unlocked[0][1], False
        if cands_locked:
            cands_locked.sort()
            return cands_locked[0][1], True
        return None, False

    def _seeker_act(self, core: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        move = np.zeros(S.N_AGENTS, dtype=np.int64)
        inter = np.zeros(S.N_AGENTS, dtype=np.int64)
        targ = np.zeros(S.N_AGENTS, dtype=np.int64)
        msg = np.zeros(S.N_AGENTS, dtype=np.int64)
        ns = core.team_size[1]
        if core.step_idx < S.PREP_STEPS:
            return move, inter, targ, msg
        for k in range(ns):
            i = S.N_HIDERS + k
            if not core.alive[i]:
                continue
            sk = k
            if self.wait[k] > 0:
                self.wait[k] -= 1
                # still emit a blocked attempt occasionally if the block is still there
                self.last_xy[k] = (core.x[i], core.y[i])
                continue
            hidx, hdist = self._nearest_visible(core, i, 0, max_d=99.0)
            if hidx is not None:
                # Push a blocking prop if one is in front of us.
                pidx, locked = (None, False)
                if hdist > 1.25:
                    pidx, locked = self._pushable(core, i, core.x[hidx], core.y[hidx])
                if pidx is not None:
                    targ[i] = _slot_for(core, i, pidx)
                    if locked:
                        inter[i] = S.INTERACT_PUSH  # tries and counts a blocked attempt
                        rem = max(1, int(core.props[pidx].lock_until - core.step_idx))
                        self.wait[k] = min(rem, 12)
                    else:
                        inter[i] = S.INTERACT_PUSH
                    msg[i] = 5
                    self.last_xy[k] = (core.x[i], core.y[i])
                    continue
                # Layered chase (only same-layer visibility in this game).
                ang = self._stuck_update(k, i, core, hdist > 0.55)
                if hdist > S.CAPTURE_RADIUS * 0.8:
                    move[i] = _move_action_toward(i, core, core.x[hidx], core.y[hidx], 0.05, ang)
                msg[i] = 1
                continue
            # No visible hider: patrol zones / investigate memory.
            mem_seen = False
            for kk in range(5):
                mem = core.mem[i][kk]
                if mem is not None:
                    mx, my, age = mem[:3]
                    if age <= S.MEMORY_TTL_STEPS:
                        ang = self._stuck_update(k, i, core, True)
                        move[i] = _move_action_toward(i, core, mx, my, 0.3, ang)
                        msg[i] = 1
                        # Clear memory once investigated so patrol resumes.
                        if math.hypot(core.x[i] - mx, core.y[i] - my) < 0.8 or age >= 4:
                            core.mem[i][kk] = None
                        mem_seen = True
                        break
            if mem_seen:
                continue
            move[i], inter[i], targ[i], msg[i] = self._seeker_patrol(core, k, i)
        return move, inter, targ, msg

    def _seeker_patrol(self, core: Any, k: int, i: int):
        move, inter, targ, msg = 0, 0, 0, 0
        z = self.zone_ptr[k]
        # Skip the loft if neither a ladder/ramp is deployed nor any can be fetched.
        access_deployed = bool(core._deployed_ladders() or core._deployed_ramps())
        if z == 4 and core.layer[i] == 0 and not access_deployed:
            # Bring a ladder/ramp to the loft.
            claim = None
            best_d = 1e9
            for p in core.props:
                if p.type in (S.RAMP, S.LADDER) and not p.deployed and p.carrier < 0:
                    d = math.hypot(p.x - core.x[i], p.y - core.y[i])
                    if d < best_d:
                        claim, best_d = p.idx, d
            if claim is None:
                self.zone_ptr[k] = 0
                self.zone_hold[k] = 0
                return move, inter, targ, msg
            if core.carry[i] >= 0:
                d = math.hypot(core.x[i] - 0.0, core.y[i] - S.LOFT_EDGE_SNAP_Y)
                ang = self._stuck_update(k, i, core, d > 0.35)
                if d <= 0.55:
                    inter = S.INTERACT_DROP
                else:
                    move = _move_action_toward(i, core, 0.0, S.LOFT_EDGE_SNAP_Y, 0.15, ang)
                return move, inter, targ, 5
            p = core.props[claim]
            d = math.hypot(core.x[i] - p.x, core.y[i] - p.y)
            ang = self._stuck_update(k, i, core, d > S.PROP_REACH * 0.8)
            if d <= S.PROP_REACH * 0.9:
                inter = S.INTERACT_GRAB
                targ = _slot_for(core, i, claim)
            else:
                move = _move_action_toward(i, core, p.x, p.y, 0.15, ang)
            return move, inter, targ, 5
        # On the loft while assigned a ground zone: descend.
        if core.layer[i] == 1 and z != 4:
            lads = core._deployed_ladders()
            if lads:
                lad = min(lads, key=lambda p: abs(p.x - core.x[i]))
                if abs(core.x[i] - lad.x) <= 0.5 and core.y[i] <= S.LOFT_YMIN + 1.1:
                    return 0, S.INTERACT_CLIMB, 0, 0
                move = _move_action_toward(i, core, lad.x, S.LOFT_YMIN + 0.55, 0.1, 0.0)
                return move, inter, targ, 0
            ramps = core._deployed_ramps()
            if ramps:
                r = min(ramps, key=lambda p: abs(p.x - core.x[i]))
                if abs(core.x[i] - r.x) <= 0.5 and core.y[i] <= S.LOFT_YMIN + 0.6:
                    move = _move_action_toward(i, core, r.x, 2.3, 0.05, 0.0)
                    return move, inter, targ, 0
                move = _move_action_toward(i, core, r.x, S.LOFT_YMIN + 0.55, 0.1, 0.0)
                return move, inter, targ, 0
            if core.y[i] <= S.LOFT_YMIN + 1.0:
                return 0, S.INTERACT_JUMP, 0, 0
            return _move_action_toward(i, core, core.x[i], S.LOFT_YMIN + 0.4, 0.05, 0.0), 0, 0, 0
        # Need to go up to the loft.
        if z == 4 and core.layer[i] == 0:
            lads = core._deployed_ladders()
            ramps = core._deployed_ramps()
            if lads:
                lad = min(lads, key=lambda p: abs(p.x - core.x[i]))
                d = math.hypot(core.x[i] - lad.x, core.y[i] - 2.35)
                ang = self._stuck_update(k, i, core, d > 0.25)
                if core._ladder_at(0, core.x[i], core.y[i]) is not None:
                    inter = S.INTERACT_CLIMB
                elif abs(core.x[i] - lad.x) <= 0.55 and 2.0 <= core.y[i] <= 2.95 and d <= 1.3:
                    inter = S.INTERACT_CLIMB
                else:
                    move = _move_action_toward(i, core, lad.x, 2.35, 0.1, ang)
                return move, inter, targ, 0
            if ramps:
                r = min(ramps, key=lambda p: abs(p.x - core.x[i]))
                if abs(core.x[i] - r.x) <= 0.5 and core.y[i] >= 2.25:
                    move = _move_action_toward(i, core, r.x, 3.5, 0.05, 0.0)
                else:
                    move = _move_action_toward(i, core, r.x, 2.3, 0.12, 0.0)
                return move, inter, targ, 0
        # Normal ground zone target.
        _zn, zx, zy, zl, zr = S.HIDING_ZONES[z]
        d = math.hypot(core.x[i] - zx, core.y[i] - zy)
        # Proactive breaching: if stuck against props, push the closest reachable prop.
        if self.stuck[k] >= 2 and d > 0.55:
            pidx, locked = self._pushable(core, i, zx, zy)
            if pidx is not None:
                targ = _slot_for(core, i, pidx)
                inter = S.INTERACT_PUSH
                self.stuck[k] = 0
                if locked:
                    rem = max(1, int(core.props[pidx].lock_until - core.step_idx))
                    self.wait[k] = min(rem, 10)
                return move, inter, targ, 5
        ang = self._stuck_update(k, i, core, d > 0.45)
        if d > 0.45:
            move = _move_action_toward(i, core, zx, zy, 0.1, ang)
            self.zone_hold[k] = 0
        else:
            self.zone_hold[k] += 1
            if self.zone_hold[k] >= 3:
                self.zone_hold[k] = 0
                self.zone_ptr[k] = (z + 1) % S.N_ZONES
        return move, inter, targ, msg

    # ---------------------------------------------------------------- public
    def act(self, core: Any):
        if self.role == "hider":
            return self._hider_act(core)
        return self._seeker_act(core)


def _dist(x1, y1, x2, y2) -> float:
    return math.hypot(x1 - x2, y1 - y2)

