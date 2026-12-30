"""Shared constants for the pedestrian hide-seek-build-breach game.

Pure data: imported by the rules core, the vectorised training env, the Webots
supervisor and the world generator.  Nothing here depends on Webots or torch.
"""
from __future__ import annotations

import math

SCHEMA = "pedestrian_hide_seek_v1"

# ---------------------------------------------------------------- timing ----
BASIC_TIMESTEP_MS = 25
CONTROL_BASIC_STEPS = 10
DT = 0.25                      # seconds per control step
PREP_STEPS = 48                # 12.0 s build/setup phase (seekers frozen)
SEEK_STEPS = 272               # 68.0 s seek phase
TOTAL_STEPS = PREP_STEPS + SEEK_STEPS  # 320 steps = 80.0 s
MORTIFY_LOCK_STEPS = 40        # 10.0 s seeker lock
MORTIFY_COOLDOWN_STEPS = 12    # 3.0 s
MORTIFY_CHARGES = 2            # per hider per episode
CLIMB_STEPS = 3                # 0.75 s ladder climb
JUMP_STEPS = 2                 # 0.5 s jump

# ----------------------------------------------------------------- teams ----
N_HIDERS = 5
N_SEEKERS = 5
N_AGENTS = N_HIDERS + N_SEEKERS
HIDER_SLOTS = (0, 4)
SEEKER_SLOTS = (5, 9)
TEAM_SIZE_MIN = 3
TEAM_SIZE_MAX = 5
TEAMS = ("hider", "seeker")


def team_of(idx: int) -> str:
    return "hider" if idx < N_HIDERS else "seeker"


def slot_in_team(idx: int) -> int:
    return idx if idx < N_HIDERS else idx - N_HIDERS


# ------------------------------------------------------------------ arena ----
HALF = 4.5                      # 9.0 m x 9.0 m playable floor
WALL_HEIGHT = 1.8
WALL_THICKNESS = 0.12
AGENT_RADIUS = 0.28
AGENT_HEIGHT = 1.72
HIDER_SPEED = 1.55              # m/s
SEEKER_SPEED = 1.70
TURN_RATE = 9.0                 # rad/s
PROP_REACH = 1.15               # grab / push / mortify reach
CAPTURE_RADIUS = 0.50
MORTIFY_RANGE = 1.15
JUMP_CLEAR_PLAIN = 0.65         # clears single light crate / cone
JUMP_CLEAR_RAMP = 1.45          # ramp-assisted jump clears heavy/stacked crates
RAMP_JUMP_RANGE = 1.0
JUMP_SPEED_FACTOR = 1.9         # airborne horizontal speed multiplier
STACK_MAX_TOP = 2.0
STACK_RADIUS = 0.70             # drop must land this close to a base to stack

# Loft: elevated terrace on the north side (xmin, xmax, ymin, ymax), top at 1.2 m.
LOFT_XMIN, LOFT_XMAX, LOFT_YMIN, LOFT_YMAX = -2.0, 2.0, 3.0, 4.25
LOFT_HEIGHT = 1.2
LOFT_EDGE_SNAP_Y = 2.55
LOFT_EDGE_HALF_WIDTH = 1.6
LOFT_CLIMB_INSET = 0.30

# Fixed obstacles: name, cx, cy, size_x, size_y, height, blocks_los
FIXED_OBSTACLES = [
    ("west_wall", -2.2, 1.2, 0.25, 1.8, 1.8, True),
    ("east_wall", 2.2, 1.2, 0.25, 1.8, 1.8, True),
    ("center_block", 0.0, 0.2, 0.9, 0.9, 1.4, True),
    ("sw_cover", -1.6, -1.6, 1.4, 0.25, 0.75, False),
    ("se_cover", 1.6, -1.6, 1.4, 0.25, 0.75, False),
    ("nw_wall", -2.9, 2.2, 0.25, 1.0, 1.8, True),
    ("ne_wall", 2.9, 2.2, 0.25, 1.0, 1.8, True),
]
# The loft footprint also blocks ground-layer agents and (partly) line of sight.
FIXED_OBSTACLES.append(("loft", 0.0, (LOFT_YMIN + LOFT_YMAX) / 2,
                        LOFT_XMAX - LOFT_XMIN, LOFT_YMAX - LOFT_YMIN,
                        LOFT_HEIGHT, False))
LOFT_OBSTACLE_INDEX = len(FIXED_OBSTACLES) - 1

# Hiding zones: name, x, y, layer, radius
HIDING_ZONES = [
    ("hiding_zone_nw", -3.6, 3.6, 0, 0.8),
    ("hiding_zone_ne", 3.6, 3.6, 0, 0.8),
    ("hiding_zone_sw", -3.6, -3.6, 0, 0.8),
    ("hiding_zone_se", 3.6, -3.6, 0, 0.8),
    ("hiding_zone_loft", 0.0, 3.62, 1, 0.8),
]
ZONE_RADIUS = 0.8
N_ZONES = len(HIDING_ZONES)

# Corner targets around each ground zone where scripted hiders like to build.
# (x, y) on a small ring just outside the zone, inside the arena.
ZONE_BUILD_OFFSETS = {
    "hiding_zone_nw": [(-2.55, 3.30), (-3.95, 2.65), (-2.95, 2.55)],
    "hiding_zone_ne": [(2.55, 3.30), (3.95, 2.65), (2.95, 2.55)],
    "hiding_zone_sw": [(-2.55, -3.30), (-3.95, -2.65), (-2.95, -2.55)],
    "hiding_zone_se": [(2.55, -3.30), (3.95, -2.65), (2.95, -2.55)],
    "hiding_zone_loft": [(0.0, 3.62)],
}

# Agent spawns. Hider slot 4 spawns in front of the loft (not on it).
HIDER_SPAWNS = [
    (-3.6, 3.6, 0),      # NW zone
    (3.6, 3.6, 0),       # NE zone
    (-3.6, -3.6, 0),     # SW zone
    (3.6, -3.6, 0),      # SE zone
    (0.0, 2.55, 0),      # loft approach
]
# Seeker spawn x positions for slots 0..4 (y = -3.9, facing north)
SEEKER_SPAWN_X = (-1.7, -0.85, 0.0, 0.85, 1.7)
SEEKER_SPAWN_Y = -3.9
SPAWN_JITTER = 0.06


# ------------------------------------------------------------------ props ----
# type ids
HEAVY, LIGHT, RAMP, LADDER, BARREL, CONE = range(6)
N_PROP_TYPES = 6
PROP_TYPES = [
    # name, height (m), collision radius, carry/drag speed factor, stackable,
    # blocks LOS at base level, colour (r,g,b), mass class
    {"name": "heavy_crate", "h": 1.0, "r": 0.38, "carry_factor": 0.42,
     "stackable": True, "blocks_los": True, "color": (0.55, 0.38, 0.22), "heavy": True},
    {"name": "light_crate", "h": 0.5, "r": 0.26, "carry_factor": 0.85,
     "stackable": True, "blocks_los": False, "color": (0.80, 0.62, 0.35), "heavy": False},
    {"name": "ramp", "h": 0.15, "r": 0.30, "carry_factor": 0.75,
     "stackable": False, "blocks_los": False, "color": (0.66, 0.68, 0.74), "heavy": False},
    {"name": "ladder", "h": 0.15, "r": 0.25, "carry_factor": 0.70,
     "stackable": False, "blocks_los": False, "color": (0.82, 0.74, 0.30), "heavy": False},
    {"name": "barrel", "h": 0.90, "r": 0.26, "carry_factor": 0.60,
     "stackable": False, "blocks_los": False, "color": (0.25, 0.45, 0.65), "heavy": True},
    {"name": "cone", "h": 0.35, "r": 0.15, "carry_factor": 0.90,
     "stackable": False, "blocks_los": False, "color": (0.95, 0.35, 0.10), "heavy": False},
]

# Initial prop layout: (type, x, y, yaw_deg)
PROP_SPAWNS = [
    (HEAVY, -1.5, 2.0, 0.0),
    (HEAVY, 1.5, 2.0, 0.0),
    (HEAVY, 0.0, -2.4, 0.0),
    (LIGHT, -2.8, 0.0, 0.0),
    (LIGHT, 2.8, 0.0, 0.0),
    (LIGHT, -0.65, 1.25, 0.0),
    (LIGHT, 0.65, 1.25, 0.0),
    (RAMP, -3.9, 0.8, 0.0),
    (RAMP, 3.9, 0.8, 0.0),
    (LADDER, -3.8, -1.4, 0.0),
    (LADDER, 3.8, -1.4, 0.0),
    (BARREL, -1.0, -2.8, 0.0),
    (BARREL, 1.0, -2.8, 0.0),
    (CONE, 1.7, -3.3, 0.0),
    (CONE, -1.7, -3.3, 0.0),
    (CONE, 3.3, 0.0, 0.0),
]
N_PROPS = len(PROP_SPAWNS)
PROP_NAMES = [PROP_TYPES[t]["name"] for t, *_ in PROP_SPAWNS]

# -------------------------------------------------------------- sensing -----
FOV_DEG = 150.0
FOV_COS = math.cos(math.radians(FOV_DEG / 2.0))
HIDER_VIEW = 5.5
SEEKER_VIEW = 6.0
ALLY_VIEW = 6.0
RADIO_RANGE = 5.0
RADIO_INBOX = 4
MEMORY_TTL_STEPS = 10
LOW_CRATE_BLOCK_LOS = 1.0       # props whose top height >= this block LOS

# ---------------------------------------------------------------- actions ---
MOVE_ACTIONS = [
    ("stop", 0.0, 0.0),
    ("north", 0.0, 1.0),
    ("north_east", 0.70710678, 0.70710678),
    ("east", 1.0, 0.0),
    ("south_east", 0.70710678, -0.70710678),
    ("south", 0.0, -1.0),
    ("south_west", -0.70710678, -0.70710678),
    ("west", -1.0, 0.0),
    ("north_west", -0.70710678, 0.70710678),
]
NUM_MOVE_ACTIONS = len(MOVE_ACTIONS)
INTERACT_NONE, INTERACT_GRAB, INTERACT_DROP, INTERACT_PUSH, INTERACT_JUMP, INTERACT_CLIMB, INTERACT_MORTIFY = range(7)
INTERACT_ACTIONS = ["none", "grab", "drop_deploy", "push", "jump", "climb", "mortify"]
NUM_INTERACT_ACTIONS = len(INTERACT_ACTIONS)
NUM_TARGET_ACTIONS = 1 + 6          # 0 = auto-nearest, 1..6 = prop slot
PROP_SLOTS = 6
MSG_TOKENS = ["silent", "spotted", "need_help", "building", "mortified", "breaching"]
NUM_MSG_TOKENS = len(MSG_TOKENS)

# ------------------------------------------------------------ observation ---
OBS_DIM = 244
GS_DIM = 284
ALLY_SLOTS = 4
OPP_SLOTS = 5
INBOX_SLOTS = 4
LOCAL_GRID = 5                       # 5x5 coarse occupancy map around agent
LOCAL_GRID_CELL = 1.5                # metres per cell

# --------------------------------------------------------------- rewards ----
# During each seek step, seekers receive +1 when any living hider is visible,
# and -1 when all living hiders are hidden. Hiders receive the opposite reward.
VISIBILITY_REWARD = 1.0
CAPTURE_REWARD = 0.30
WIN_REWARD = 1.0
SHAPING_REWARD = 0.015

# -------------------------------------------------------------- policies ----
DEFAULT_SEED = 0
WINNER_HIDER = 0
WINNER_SEEKER = 1
