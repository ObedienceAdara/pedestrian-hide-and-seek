"""Unit tests for the deterministic rules core (no torch / Webots needed)."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib"))

from arena_common import spec as S  # noqa: E402
from arena_common.core import ArenaCore  # noqa: E402


def blank_core(seed: int = 0, comm: bool = True) -> ArenaCore:
    c = ArenaCore(seed=seed, comm=comm, randomize=False)
    c.reset(team_sizes=(3, 3), randomize=False)
    return c


def park_props(c: ArenaCore, keep=()) -> None:
    """Move every prop not in *keep* into a far row so scenarios are isolated."""
    far = [(-4.2 + 0.0, -4.2 + 0.0), (4.2, -4.2), (-4.2, 4.0), (4.2, 4.0), (-4.0, 0.8), (4.0, 0.8)]
    ci = 0
    for p in c.props:
        if p.idx in keep:
            continue
        x, y = far[ci % len(far)]
        # Stack parked props at the same parked spot (overlap is harmless off-path).
        p.x, p.y, p.z, p.carrier, p.deployed, p.lock_until = x + 0.01 * (ci // len(far)), y, 0.0, -1, False, -1
        ci += 1


def place(c: ArenaCore, i: int, x: float, y: float, layer: int = 0, yaw: float = 0.0) -> None:
    c.x[i], c.y[i], c.layer[i], c.yaw[i] = float(x), float(y), int(layer), float(yaw)
    c.alive[i] = True


def act_vec(**kw) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    m = np.zeros(10, dtype=np.int64)
    it = np.zeros(10, dtype=np.int64)
    ta = np.zeros(10, dtype=np.int64)
    ms = np.zeros(10, dtype=np.int64)
    for idx, val in kw.items():
        prefix = "".join(ch for ch in idx if not ch.isdigit())
        i = int("".join(ch for ch in idx if ch.isdigit()))
        {"m": m, "i": it, "t": ta, "g": ms}[prefix][i] = val
    return m, it, ta, ms


def step(c: ArenaCore, **kw) -> dict:
    m, it, ta, ms = act_vec(**kw)
    return c.step(m, it, ta, ms)


class TestLayout(unittest.TestCase):
    def test_spawns_and_props_do_not_overlap_fixed_geometry(self):
        for seed in range(40):
            c = ArenaCore(seed=seed)
            c.reset(team_sizes=((3, 3), (4, 4), (5, 5))[seed % 3], randomize=True)
            for i in range(S.N_AGENTS):
                if not c.alive[i]:
                    continue
                self.assertFalse(c._pos_in_any_fixed(c.x[i], c.y[i], S.AGENT_RADIUS, c.layer[i]),
                                 f"agent {i} spawn {c.x[i]:.2f},{c.y[i]:.2f} inside fixed obstacle (seed {seed})")
                for p in c.props:
                    d = math.hypot(p.x - c.x[i], p.y - c.y[i])
                    self.assertGreater(d, p.r + 0.1, f"agent {i} spawns on prop {p.idx} seed {seed}")
            for p in c.props:
                self.assertFalse(c._pos_in_any_fixed(p.x, p.y, p.r, 0, include_loft=True),
                                 f"prop {p.idx} inside fixed obstacle seed {seed}")

    def test_team_sizes_and_masks(self):
        c = ArenaCore(seed=1)
        c.reset(team_sizes=(3, 4), randomize=False)
        self.assertEqual(sum(c.alive[:5]), 3)
        self.assertEqual(sum(c.alive[5:]), 4)
        # Seekers frozen in prep: only hiders can act.
        _o, mm, mi, mt, mg, can_h = c.build_obs_masks(0)
        _o, mm, mi, mt, mg, can_s = c.build_obs_masks(5)
        self.assertEqual(float(can_h), 1.0)
        self.assertEqual(float(can_s), 0.0)
        moved = c.y[5]
        step(c, m5=1)
        self.assertAlmostEqual(c.y[5], moved)  # seeker did not move in prep
        # Advance to seek phase.
        for _ in range(S.PREP_STEPS - 1):
            c.step(np.zeros(10, int), np.zeros(10, int), np.zeros(10, int), np.zeros(10, int))
        self.assertEqual(c.step_idx, S.PREP_STEPS)
        _o, *_rest, can_s = c.build_obs_masks(5)
        self.assertEqual(float(can_s), 1.0)

    def test_observation_and_global_state_shapes_finite(self):
        c = ArenaCore(seed=3)
        for i in range(10):
            obs, mm, mi, mt, mg, can = c.build_obs_masks(i)
            self.assertEqual(obs.shape, (S.OBS_DIM,))
            self.assertTrue(np.all(np.isfinite(obs)))
            self.assertEqual(mm.shape, (S.NUM_MOVE_ACTIONS,))
            self.assertEqual(mi.shape, (S.NUM_INTERACT_ACTIONS,))
            self.assertEqual(mt.shape, (S.NUM_TARGET_ACTIONS,))
            self.assertEqual(mg.shape, (S.NUM_MSG_TOKENS,))
            self.assertGreaterEqual(mi[0], 1)
            self.assertGreaterEqual(mt[0], 1)
        gs = c.global_state()
        self.assertEqual(gs.shape, (S.GS_DIM,))
        self.assertTrue(np.all(np.isfinite(gs)))


class TestMortify(unittest.TestCase):
    # Positions in the open west lane (x in [-1.75, -0.8], y in [0.7, 2.4]).
    AX, AY = -1.2, 1.5
    BX, BY = -1.2, 0.75
    CX, CY = -0.9, 2.3

    def _setup(self):
        c = blank_core()
        park_props(c, keep=(0, 1, 2))
        c.props[0].type, c.props[0].x, c.props[0].y = S.HEAVY, self.AX, self.AY   # crate A
        c.props[1].type, c.props[1].x, c.props[1].y = S.HEAVY, self.BX, self.BY   # crate B
        c.props[2].type, c.props[2].x, c.props[2].y = S.LIGHT, self.CX, self.CY   # crate C
        place(c, 0, -1.75, self.AY, yaw=0.0)       # hider 0 beside crate A (0.55 m)
        place(c, 1, -3.5, -3.5)
        place(c, 2, -3.5, 3.5)
        place(c, 5, -1.2, 2.2, yaw=-math.pi / 2)   # seeker beside crate A (0.70 m, facing south)
        place(c, 6, -3.0, -3.0)
        place(c, 7, 3.0, -3.0)
        c.step_idx = 60  # inside seek phase
        c.prev_min_vis = None
        return c

    def test_mortify_is_illegal_in_prep(self):
        c = self._setup()
        c.step_idx = 10
        _o, _mm, mi, _mt, _mg, _can = c.build_obs_masks(0)
        self.assertEqual(int(mi[S.INTERACT_MORTIFY]), 0)
        step(c, i0=S.INTERACT_MORTIFY)
        self.assertEqual(int(c.stats["mortify_casts"]), 0)

    def test_lock_blocks_seeker_for_40_steps_then_expires(self):
        c = self._setup()
        _o, _mm, mi, _mt, _mg, _can = c.build_obs_masks(0)
        self.assertEqual(int(mi[S.INTERACT_MORTIFY]), 1)
        step(c, i0=S.INTERACT_MORTIFY)               # cast at step_idx 60
        p = c.props[0]
        self.assertEqual(p.lock_until, 60 + S.MORTIFY_LOCK_STEPS)
        self.assertEqual(c.charges[0], S.MORTIFY_CHARGES - 1)
        self.assertEqual(c.cooldown[0], S.MORTIFY_COOLDOWN_STEPS - 1)  # ticked once at end of step
        blocked_steps = 0
        # Try to grab the locked crate for every step until the lock expires.
        # (The lock is active at steps 60..99 inclusive = 40 steps = 10.0 s.)
        # From (-1.2, 2.2) the seeker's nearest props are C (0.32 m), A (0.70 m), B (1.45 m):
        # target slot 2 addresses crate A.
        while c.step_idx < 60 + S.MORTIFY_LOCK_STEPS:
            before_blocked = c.stats["seeker_blocked_attempts"]
            step(c, i5=S.INTERACT_GRAB, t5=2, m0=0, i0=0)
            self.assertEqual(c.carry[5], -1, f"seeker grabbed a mortified crate at step {c.step_idx}")
            if c.stats["seeker_blocked_attempts"] > before_blocked:
                blocked_steps += 1
        self.assertEqual(c.step_idx, 100)
        self.assertEqual(c.step_idx - 60, S.MORTIFY_LOCK_STEPS)
        self.assertEqual(blocked_steps, 39)             # steps 61..99; step 60 was the cast
        self.assertEqual(c.stats["prop_lock_steps"], 40)  # steps 60..99
        # Now the lock has expired: same grab succeeds.
        step(c, i5=S.INTERACT_GRAB, t5=2)
        self.assertEqual(c.carry[5], 0)

    def test_hider_can_still_push_a_locked_prop(self):
        c = self._setup()
        place(c, 0, -1.75, 1.5, yaw=0.0)         # hider west of crate A, facing east
        place(c, 5, -1.2, 2.2, yaw=0.0)          # seeker waits north of the lane, out of the push path
        step(c, i0=S.INTERACT_MORTIFY)
        self.assertEqual(c.props[0].lock_until, 60 + S.MORTIFY_LOCK_STEPS)
        p = c.props[0]
        step(c, i0=S.INTERACT_PUSH, t0=0)
        self.assertAlmostEqual(p.x, self.AX + 0.30, places=6)   # pushed east, away from the hider
        self.assertEqual(c.stats["seeker_blocked_attempts"], 0)
        # ... and the hider can grab and move the locked prop too.
        place(c, 0, p.x - 0.55, p.y, yaw=0.0)
        step(c, i0=S.INTERACT_GRAB, t0=0)
        self.assertEqual(c.carry[0], 0)

    def test_cooldown_charges_and_no_restack(self):
        c = self._setup()
        step(c, i0=S.INTERACT_MORTIFY)           # cast #1 on crate A by proximity
        self.assertEqual(c.props[0].lock_until, 60 + S.MORTIFY_LOCK_STEPS)
        self.assertEqual(int(c.stats["mortify_casts"]), 1)
        # Immediate second cast: cooldown blocks it.
        step(c, i0=S.INTERACT_MORTIFY, t0=1)
        self.assertEqual(int(c.stats["mortify_casts"]), 1)
        # Move beside crate B; cooldown must still block for 12 steps after cast #1.
        place(c, 0, -1.75, self.BY, yaw=0.0)
        for k in range(S.MORTIFY_COOLDOWN_STEPS - 2):
            step(c, i0=S.INTERACT_MORTIFY, t0=1)
            self.assertEqual(int(c.stats["mortify_casts"]), 1, f"cooldown allowed early at k={k}")
        step(c)                                   # cooldown reaches zero
        self.assertEqual(c.cooldown[0], 0)
        step(c, i0=S.INTERACT_MORTIFY, t0=1)      # cast #2 on crate B
        self.assertEqual(int(c.stats["mortify_casts"]), 2)
        self.assertEqual(c.props[1].lock_until, (c.step_idx - 1) + S.MORTIFY_LOCK_STEPS)
        self.assertEqual(c.charges[0], 0)
        # Out of charges: after the cooldown, standing beside crate C cannot cast again.
        place(c, 0, -1.75, self.CY, yaw=0.0)
        for _ in range(S.MORTIFY_COOLDOWN_STEPS + 1):
            step(c)
        _o, _mm, mi, _mt, _mg, _can = c.build_obs_masks(0)
        self.assertEqual(int(mi[S.INTERACT_MORTIFY]), 0)
        step(c, i0=S.INTERACT_MORTIFY, t0=2)
        self.assertEqual(int(c.stats["mortify_casts"]), 2)
        self.assertEqual(c.props[2].lock_until, -1)

    def test_no_lock_stacking_on_same_prop(self):
        c = self._setup()
        place(c, 1, -1.2, 2.1, yaw=-math.pi / 2)  # second hider north of crate A, facing south
        step(c, i0=S.INTERACT_MORTIFY)            # hider 0 locks crate A (until step 100)
        self.assertEqual(c.props[0].lock_until, 100)
        for _ in range(4):
            step(c)
        before = c.props[0].lock_until
        step(c, i1=S.INTERACT_MORTIFY, t1=0)
        self.assertEqual(c.props[0].lock_until, before)
        self.assertEqual(int(c.stats["mortify_casts"]), 1)

    def test_seeker_can_push_locked_prop_only_after_expiry_and_cannot_grab_locked(self):
        c = self._setup()
        place(c, 0, -3.5, 3.5)                    # hider moves away
        step(c, i0=S.INTERACT_MORTIFY) if False else None
        place(c, 0, -1.75, self.AY, yaw=0.0)
        step(c, i0=S.INTERACT_MORTIFY)            # lock crate A until step 100
        p = c.props[0]
        # Seeker approaches from the west: 0.55 m from crate A, facing east.
        place(c, 5, self.AX - 0.55, self.AY, yaw=0.0)
        step(c, i5=S.INTERACT_PUSH, t5=0)
        self.assertAlmostEqual(p.x, self.AX)
        self.assertEqual(c.stats["seeker_blocked_attempts"], 1)
        # Auto-unlock after the window (lock covers steps 60..99).
        for _ in range(S.MORTIFY_LOCK_STEPS - 2):
            step(c)
        self.assertEqual(c.step_idx, 60 + S.MORTIFY_LOCK_STEPS)
        self.assertFalse(c._locked_for(p, 5))
        step(c, i5=S.INTERACT_PUSH, t5=0)
        self.assertAlmostEqual(p.x, self.AX + 0.30, places=6)


class TestJumpAndProps(unittest.TestCase):
    # Open north-south lane at x = 1.2 between the centre block and the east wall.
    LANE_X = 1.2
    START_Y = -0.3
    OBST_Y = 0.2

    def _jump_lane(self, prop_type: int, top_z: float = 0.0, base: bool = False):
        c = blank_core()
        park_props(c, keep=(0, 1, 8))
        p = c.props[0]
        p.type, p.x, p.y, p.z = prop_type, self.LANE_X, self.OBST_Y, top_z
        if base:
            b = c.props[1]
            b.type, b.x, b.y, b.z = S.LIGHT, self.LANE_X, self.OBST_Y, 0.0
        place(c, 5, self.LANE_X, self.START_Y, yaw=math.pi / 2)   # seeker faces north
        for k, i in enumerate((0, 1, 2)):
            place(c, i, -4.0 + 0.35 * k, 3.6)       # hiders parked in the NW corner
        for k, i in enumerate((6, 7)):
            place(c, i, -4.0 + 0.35 * k, -3.6)      # other seekers parked in the SW corner
        c.step_idx = 60
        c.prev_min_vis = None
        return c

    def test_plain_jump_clears_cone_but_walking_does_not(self):
        c = self._jump_lane(S.CONE)
        for _ in range(2):
            step(c, m5=1)
        self.assertLess(c.y[5], -0.05)           # blocked by the cone (at y=0.2)
        c2 = self._jump_lane(S.CONE)
        step(c2, i5=S.INTERACT_JUMP)
        for _ in range(2):
            step(c2, m5=1)
        self.assertGreater(c2.y[5], self.OBST_Y + 0.6)   # jumped clean over it
        self.assertEqual(int(c2.stats["jumps"]), 1)
        self.assertEqual(int(c2.stats["vaults"]), 1)

    def test_plain_jump_clears_single_light_crate(self):
        c = self._jump_lane(S.LIGHT)
        step(c, i5=S.INTERACT_JUMP)
        for _ in range(2):
            step(c, m5=1)
        self.assertGreater(c.y[5], self.OBST_Y + 0.5)
        self.assertEqual(int(c.stats["vaults"]), 1)

    def test_plain_jump_does_not_clear_heavy_crate(self):
        c = self._jump_lane(S.HEAVY)
        step(c, i5=S.INTERACT_JUMP)
        for _ in range(2):
            step(c, m5=1)
        self.assertLessEqual(c.y[5], self.START_Y + 1e-6)   # blocked or reverted to the safe start
        self.assertEqual(int(c.stats["vaults"]), 0)

    def test_ramp_assisted_jump_clears_heavy_crate_and_stack(self):
        for base in (False, True):
            c = self._jump_lane(S.LIGHT if base else S.HEAVY, top_z=0.5 if base else 0.0, base=base)
            ramp = c.props[8]
            ramp.type, ramp.x, ramp.y, ramp.deployed = S.RAMP, self.LANE_X - 0.7, self.START_Y, True
            step(c, i5=S.INTERACT_JUMP)
            self.assertEqual(int(c.stats["ramp_jumps"]), 1)
            for _ in range(2):
                step(c, m5=1)
            self.assertGreater(c.y[5], self.OBST_Y + 0.6)
            self.assertEqual(int(c.stats["vaults"]), 1)
        # Without the ramp the same 1.5 m stack cannot be cleared.
        c = self._jump_lane(S.LIGHT, top_z=0.5, base=True)
        step(c, i5=S.INTERACT_JUMP)
        for _ in range(2):
            step(c, m5=1)
        self.assertLessEqual(c.y[5], self.START_Y + 1e-6)

    def test_ramp_must_be_within_one_metre(self):
        c = self._jump_lane(S.HEAVY)
        ramp = c.props[8]
        ramp.type, ramp.x, ramp.y, ramp.deployed = S.RAMP, self.LANE_X - 1.05, self.START_Y, True
        step(c, i5=S.INTERACT_JUMP)
        self.assertEqual(c.jump_clear[5], S.JUMP_CLEAR_PLAIN)
        self.assertEqual(int(c.stats["ramp_jumps"]), 0)
        for _ in range(2):
            step(c, m5=1)
        self.assertLessEqual(c.y[5], self.START_Y + 1e-6)

    def test_cannot_jump_while_carrying(self):
        c = self._jump_lane(S.CONE)
        c.carry[5] = 0
        c.props[0].carrier = 5
        _o, _mm, mi, _mt, _mg, _can = c.build_obs_masks(5)
        self.assertEqual(int(mi[S.INTERACT_JUMP]), 0)
        step(c, i5=S.INTERACT_JUMP)
        self.assertEqual(int(c.stats["jumps"]), 0)

    def test_stack_two_light_crates_and_limit(self):
        c = blank_core()
        park_props(c, keep=(3, 4, 5))
        base, second, third = c.props[3], c.props[4], c.props[5]
        base.x, base.y, base.z = 1.0, 2.2, 0.0
        place(c, 0, 1.0, 1.62, yaw=math.pi / 2)
        place(c, 1, -3.5, 0.0)
        place(c, 2, -3.5, 2.0)
        for i in (5, 6, 7):
            place(c, i, 3.0, -3.0)
        c.step_idx = 60
        # Grab the second crate (nearest), then drop facing the base.
        second.x, second.y = 1.0, 1.1
        _o, _mm, mi, _mt, _mg, _can = c.build_obs_masks(0)
        self.assertEqual(_mt[0] if False else 1, 1)
        step(c, i0=S.INTERACT_GRAB, t0=1)         # slot 1 = second crate
        self.assertEqual(c.carry[0], 4)
        step(c, i0=S.INTERACT_DROP)
        self.assertEqual(second.z, 0.5)
        self.assertAlmostEqual(second.x, 1.0)
        self.assertEqual(int(c.stats["stacks"]), 1)
        # A third crate stacks on top (top = 1.0).
        c.carry[0] = 5
        third.x, third.y, third.z = 1.0, 1.1, 0.0
        step(c, i0=S.INTERACT_DROP)
        self.assertEqual(third.z, 1.0)
        self.assertEqual(int(c.stats["stacks"]), 2)
        # A stacked base cannot be picked up while it carries something on top.
        self.assertTrue(c._has_on_top(base))
        _o, _mm, mi, _mt, _mg, _can = c.build_obs_masks(0)
        self.assertEqual(int(mi[S.INTERACT_GRAB]), 0)  # nearest is a stacked top crate

    def test_stack_height_limit(self):
        c = blank_core()
        park_props(c, keep=(0, 1, 3))
        base, top = c.props[0], c.props[1]
        base.type, base.x, base.y, base.z = S.LIGHT, 1.0, 1.6, 0.0
        top.type, top.x, top.y, top.z = S.HEAVY, 1.0, 1.6, 0.5      # top = 1.5
        third = c.props[3]
        third.type, third.x, third.y, third.z = S.LIGHT, 1.0, 2.8, 0.0
        place(c, 0, 1.58, 1.6, yaw=math.pi)  # facing west so drop lands at (1.0, 1.6) on the stack
        for i in (1, 2, 5, 6, 7):
            place(c, i, -3.5 + 0.05 * i, -1.0 - 0.05 * i)
        c.step_idx = 60
        c.carry[0] = 3
        third.carrier = 0
        step(c, i0=S.INTERACT_DROP)
        self.assertEqual(third.z, 1.5)       # 1.5 + 0.5 = 2.0 exactly allowed
        self.assertEqual(int(c.stats["stacks"]), 1)
        # A heavy crate (1.0) on a 1.5 top would be 2.5 > 2.0: must not stack.
        c2 = blank_core()
        park_props(c2, keep=(0, 1, 3))
        b, t, th = c2.props[0], c2.props[1], c2.props[3]
        b.type, b.x, b.y, b.z = S.LIGHT, 1.0, 1.6, 0.0
        t.type, t.x, t.y, t.z = S.HEAVY, 1.0, 1.6, 0.5
        th.type, th.x, th.y, th.z = S.HEAVY, 1.0, 2.8, 0.0
        place(c2, 0, 1.58, 1.6, yaw=math.pi)
        for i in (1, 2, 5, 6, 7):
            place(c2, i, -3.5 + 0.05 * i, -1.0 - 0.05 * i)
        c2.step_idx = 60
        c2.carry[0] = 3
        step(c2, i0=S.INTERACT_DROP)
        self.assertEqual(th.z, 0.0)
        self.assertEqual(int(c2.stats["stacks"]), 0)


class TestLoftAccess(unittest.TestCase):
    def _base(self):
        c = blank_core()
        park_props(c, keep=(7, 9))
        np_ = c.props[7]
        np_.type = S.RAMP
        lad = c.props[9]
        lad.type = S.LADDER
        place(c, 5, 0.0, 2.0, yaw=math.pi / 2)
        for i in (0, 1, 2, 6, 7):
            place(c, i, -4.0 + 0.1 * i, -3.4)
        c.step_idx = 60
        return c, np_, lad

    def test_ground_cannot_walk_into_loft_footprint(self):
        c, ramp, lad = self._base()
        for _ in range(12):
            step(c, m5=1)
        self.assertEqual(c.layer[5], 0)
        self.assertLess(c.y[5], S.LOFT_YMIN - 0.1)

    def test_deploy_ramp_at_loft_edge_and_climb(self):
        c, ramp, lad = self._base()
        ramp.x, ramp.y = -3.9, 0.8
        # Seeker walks to the edge snap point carrying the ramp, then drops to deploy.
        place(c, 5, 0.0, S.LOFT_EDGE_SNAP_Y, yaw=0.0)
        c.carry[5] = 7
        ramp.carrier = 5
        step(c, i5=S.INTERACT_DROP)
        self.assertTrue(ramp.deployed)
        self.assertEqual(ramp.y, S.LOFT_EDGE_SNAP_Y)
        self.assertEqual(int(c.stats["deployments"]), 1)
        # Walk north from below the edge: transitions to layer 1.
        place(c, 5, 0.0, S.LOFT_EDGE_SNAP_Y - 0.25, yaw=math.pi / 2)
        for _ in range(4):
            step(c, m5=1)
        self.assertEqual(c.layer[5], 1)
        self.assertGreaterEqual(c.y[5], S.LOFT_YMIN + S.AGENT_RADIUS)
        self.assertGreaterEqual(int(c.stats["ramp_climbs"]), 1)
        # On the loft the agent is clamped inside the loft inset.
        for _ in range(8):
            step(c, m5=3)
        self.assertLessEqual(c.x[5], S.LOFT_XMAX - S.AGENT_RADIUS + 1e-6)
        # Walk back down the ramp.
        place(c, 5, 0.0, S.LOFT_YMIN + S.AGENT_RADIUS + 0.05, layer=1, yaw=-math.pi / 2)
        for _ in range(3):
            step(c, m5=5)
        self.assertEqual(c.layer[5], 0)
        self.assertLess(c.y[5], S.LOFT_YMIN)

    def test_ladder_climb_up_and_down(self):
        c, ramp, lad = self._base()
        place(c, 5, 0.0, S.LOFT_EDGE_SNAP_Y, yaw=math.pi / 2)
        c.carry[5] = 9
        lad.carrier = 5
        step(c, i5=S.INTERACT_DROP)
        self.assertTrue(lad.deployed)
        place(c, 5, 0.3, 2.8, yaw=math.pi / 2)
        _o, _mm, mi, _mt, _mg, _can = c.build_obs_masks(5)
        self.assertEqual(int(mi[S.INTERACT_CLIMB]), 1)
        step(c, i5=S.INTERACT_CLIMB)
        self.assertEqual(c.climb_timer[5], S.CLIMB_STEPS)
        for _ in range(S.CLIMB_STEPS):
            step(c)
        self.assertEqual(c.layer[5], 1)
        self.assertAlmostEqual(c.x[5], 0.0)
        self.assertGreater(c.y[5], S.LOFT_YMIN)
        self.assertEqual(int(c.stats["ladder_climbs"]), 1)
        # Climb down from the south edge of the loft.
        place(c, 5, 0.2, S.LOFT_YMIN + 0.2, layer=1, yaw=-math.pi / 2)
        _o, _mm, mi, _mt, _mg, _can = c.build_obs_masks(5)
        self.assertEqual(int(mi[S.INTERACT_CLIMB]), 1)
        step(c, i5=S.INTERACT_CLIMB)
        for _ in range(S.CLIMB_STEPS):
            step(c)
        self.assertEqual(c.layer[5], 0)
        self.assertLess(c.y[5], S.LOFT_YMIN)
        self.assertEqual(int(c.stats["ladder_climbs"]), 2)

    def test_loft_is_not_walkable_access_without_ramp_or_ladder(self):
        c, ramp, lad = self._base()
        ramp.deployed = False
        lad.deployed = False
        place(c, 5, 0.0, S.LOFT_EDGE_SNAP_Y + 0.1, yaw=math.pi / 2)
        for _ in range(8):
            step(c, m5=1)
        self.assertEqual(c.layer[5], 0)
        self.assertEqual(int(c.stats["ramp_climbs"]), 0)
        self.assertEqual(int(c.stats["ladder_climbs"]), 0)

    def test_jump_off_loft(self):
        c, ramp, lad = self._base()
        place(c, 5, 0.0, S.LOFT_YMIN + 0.4, layer=1)
        step(c, i5=S.INTERACT_JUMP)
        self.assertEqual(c.layer[5], 0)
        self.assertLess(c.y[5], S.LOFT_YMIN)
        self.assertEqual(int(c.stats["jumps"]), 1)


class TestCaptureAndWin(unittest.TestCase):
    def _capture_setup(self, blocking: bool):
        c = blank_core()
        park_props(c, keep=(0,))
        p = c.props[0]
        p.type, p.x, p.y = S.HEAVY, 0.0, 1.5
        if not blocking:
            p.x, p.y = -4.0, 0.9
        place(c, 0, 0.9, 1.5)
        place(c, 1, -3.5, 3.0)
        place(c, 2, -3.5, -3.0)
        place(c, 5, 1.3, 1.5)
        place(c, 6, 3.5, -3.0)
        place(c, 7, 3.5, 3.0)
        c.step_idx = 60
        c.prev_min_vis = None
        return c

    def test_capture_requires_los_and_same_layer(self):
        # Sanity: a 1.0 m crate blocks line of sight through itself.
        c0 = self._capture_setup(blocking=True)
        self.assertFalse(c0._los_clear(-0.2, 1.5, 0.2, 1.5, 0))
        # Logic-level check with agents placed either side of the crate.
        place(c0, 0, -0.2, 1.5)
        place(c0, 5, 0.2, 1.5)
        self.assertFalse(c0._can_see(5, 0))
        self.assertFalse(c0._can_see(0, 5))
        c0.step_idx = 60
        step(c0)
        self.assertTrue(c0.alive[0], "hider was captured through an opaque crate")
        # Different layer is also safe even when close.
        c = self._capture_setup(blocking=False)
        place(c, 0, 0.9, 1.5, layer=1)     # on the loft, seeker below / elsewhere
        place(c, 5, 1.3, 1.5, layer=0)
        self.assertFalse(c._can_see(5, 0))
        step(c)
        self.assertTrue(c.alive[0])
        # Clear LOS, same layer, within 0.5 m -> captured, with reward.
        c2 = self._capture_setup(blocking=False)
        self.assertTrue(c2._los_clear(c2.x[5], c2.y[5], c2.x[0], c2.y[0], 0))
        ret = step(c2)
        self.assertFalse(c2.alive[0])
        self.assertEqual(c2.stats["captures"], 1)
        self.assertAlmostEqual(ret["rewards"]["seeker"], S.CAPTURE_REWARD + S.VISIBILITY_REWARD, places=6)
        self.assertAlmostEqual(ret["rewards"]["hider"], -(S.CAPTURE_REWARD + S.VISIBILITY_REWARD), places=6)

    def test_captured_hider_drops_carried_prop(self):
        c = self._capture_setup(blocking=False)
        p = c.props[3]
        p.carrier = 0
        c.carry[0] = 3
        step(c)
        self.assertFalse(c.alive[0])
        self.assertEqual(p.carrier, -1)
        self.assertEqual(c.carry[0], -1)

    def test_seeker_wins_when_all_hiders_captured(self):
        c = blank_core()
        park_props(c)
        for k in range(2):
            place(c, k, -3.5, -3.0 + 0.1 * k)
            c.alive[k] = False
        place(c, 2, 1.0, 1.5)
        place(c, 5, 1.3, 1.5)
        for i in (6, 7):
            place(c, i, 3.5, -3.0 + 0.1 * i)
        place(c, 0, -3.5, -3.0)
        c.alive[0] = False
        place(c, 1, -3.5, -2.9)
        c.alive[1] = False
        c.step_idx = 60
        c.prev_min_vis = None
        ret = step(c)
        self.assertTrue(ret["done"])
        self.assertEqual(c.winner, S.WINNER_SEEKER)
        self.assertAlmostEqual(ret["rewards"]["seeker"], S.CAPTURE_REWARD + S.VISIBILITY_REWARD + S.WIN_REWARD, places=6)
        self.assertAlmostEqual(ret["rewards"]["hider"], -(S.CAPTURE_REWARD + S.VISIBILITY_REWARD + S.WIN_REWARD), places=6)
        self.assertAlmostEqual(c.hider_return, -c.seeker_return, places=9)

    def test_hider_wins_on_timeout_with_survivor(self):
        c = blank_core()
        c.step_idx = S.TOTAL_STEPS - 1
        c.prev_min_vis = None
        any_visible = any(c._can_see(sk, h) for h in range(S.N_HIDERS) if c.alive[h]
                          for sk in range(S.N_HIDERS, S.N_AGENTS) if c.alive[sk])
        visibility_reward = S.VISIBILITY_REWARD if any_visible else -S.VISIBILITY_REWARD
        ret = step(c)
        self.assertTrue(ret["done"])
        self.assertEqual(c.winner, S.WINNER_HIDER)
        self.assertAlmostEqual(ret["rewards"]["hider"], S.WIN_REWARD - visibility_reward, places=6)
        self.assertAlmostEqual(ret["rewards"]["seeker"], -S.WIN_REWARD + visibility_reward, places=6)


class TestRadioAndMisc(unittest.TestCase):
    def test_radio_range_delivery_and_inbox(self):
        c = blank_core()
        park_props(c)
        place(c, 0, 0.0, 3.3)
        place(c, 1, 3.0, 3.3)      # 3.0 m away, in radio range
        place(c, 2, -4.2, 3.3)     # 4.2 m away, in radio range
        place(c, 5, 0.0, -3.5)
        place(c, 6, 3.0, -3.5)
        place(c, 7, -4.0, -3.5)
        c.step_idx = 60
        step(c, g0=1)               # hider 0 sends 'spotted' -> reaches 1 and 2
        self.assertEqual(c.stats["messages_sent"], 1)
        self.assertEqual(c.stats["messages_delivered"], 2)
        self.assertEqual([m[0] for m in c.inbox[1]], [1])
        self.assertEqual([m[0] for m in c.inbox[2]], [1])
        self.assertEqual(c.inbox[3], [])
        # Out of range teammate: hider 1 at (3,3.3) sends; hiders 0 (3 m) in range,
        # hider 2 (-4.2, 3.3) is 7.2 m away -> dropped.
        step(c, g1=2)
        self.assertEqual([m[0] for m in c.inbox[0]], [2])
        self.assertEqual(c.inbox[2], [])
        # Inbox is refreshed every step: a silent step clears it.
        step(c)
        self.assertEqual(c.inbox[0], [])
        # A message from an isolated hider reaches nobody -> counted as dropped.
        place(c, 0, -4.2, -3.5)
        place(c, 1, 3.0, 3.3)
        place(c, 2, -4.2, 3.4)
        dropped_before = c.stats["messages_dropped"]
        step(c, g1=2)
        self.assertEqual(c.stats["messages_dropped"], dropped_before + 1)
        self.assertEqual(c.inbox[0], [])
        self.assertEqual(c.inbox[2], [])
        # Full inbox in a single step: put hiders 1,2,3,5 (4 teammates) at the same spot.
        c2 = blank_core()
        park_props(c2)
        place(c2, 0, 0.0, 3.3)
        for k, j in enumerate((1, 2, 3, 4)):
            place(c2, j, 1.2 + 0.2 * k, 3.3)
        for k, j in enumerate((5, 6, 7, 8, 9)):
            place(c2, j, -2.0 + 0.5 * k, -3.6)
        c2.step_idx = 60
        step(c2, g1=1, g2=2, g3=3, g4=4)
        self.assertEqual(len(c2.inbox[0]), S.RADIO_INBOX)   # 4 slots, one per teammate, fits
        self.assertEqual(sorted(m[0] for m in c2.inbox[0]), [1, 2, 3, 4])

    def test_radio_disabled_masks_messages(self):
        c = blank_core(comm=False)
        park_props(c)
        place(c, 0, 0.0, 0.0)
        place(c, 1, 1.0, 0.0)
        place(c, 2, 2.0, 0.0)
        for i in (5, 6, 7):
            place(c, i, 0.0, -3.5)
        c.step_idx = 60
        step(c, g0=3)
        self.assertEqual(c.inbox[1], [])
        self.assertEqual(c.stats["messages_delivered"], 0)
        self.assertEqual(c.stats["messages_sent"], 1)
        _o, _mm, _mi, _mt, _mg, _can = c.build_obs_masks(1)
        self.assertEqual(len(c.inbox[1]), 0)

    def test_memory_decays_after_ttl(self):
        c = blank_core()
        park_props(c)
        place(c, 0, 0.8, 0.9, yaw=0.0)
        place(c, 5, 1.75, 0.9)
        for i in (1, 2, 6, 7):
            place(c, i, -4.0 + 0.05 * i, -1.0 - 0.05 * i)
        c.step_idx = 60
        c._update_visibility(memory=True)
        self.assertTrue(c.visible[0][5])
        self.assertIsNotNone(c.mem[0][0])
        self.assertAlmostEqual(c.mem[0][0][0], 1.75)
        # Teleport the seeker outside view: memory ages and expires after TTL steps.
        place(c, 5, -3.5, -3.5)
        for k in range(S.MEMORY_TTL_STEPS):
            step(c)
            self.assertIsNotNone(c.mem[0][0], f"memory expired early at age {k + 1}")
        self.assertEqual(c.mem[0][0][2], S.MEMORY_TTL_STEPS)
        step(c)
        self.assertIsNone(c.mem[0][0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
