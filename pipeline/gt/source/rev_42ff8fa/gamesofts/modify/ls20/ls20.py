"""LS20 -- Lock & Shape puzzle game.

The player moves a 5x5 piece (with shape, color and rotation attributes) through
a maze on a 64x64 grid and unlocks each lock by stepping onto its lock slot with
matching attributes.

Unlocking all locks clears the level. When the step counter reaches 0 the player
loses a life; with no lives left the game is over.

Sprites:
  - player: the controlled piece (5x5, orange top half / blue bottom half)
  - wall_tile: wall tile (5x5, dark gray), not passable
  - lock_slot: lock background (5x5, black); unlocked when stepped on with matching attributes
  - lock_key_display: required shape of the lock (3x3)
  - lock_frame: lock frame (7x7, black)
  - lock_highlight: highlight frame shown on a match (7x7, white)
  - goal_highlight_frame / goal_highlight_border: goal highlight on the HUD
  - hud_piece: piece display on the HUD (3x3, bottom-left)
  - shape_changer / color_changer / rotation_changer: change a piece attribute when stepped on
  - step_refill: pickup that refills the step counter
  - pusher_*: pushes the player
  - rail_region / rail_bar_*: paths of the rail walkers
  - flash_dot: flash shown on a miss
  - ui_background: background of the sidebar and the HUD

Coordinates: (0,0) is the top-left, x to the right, y down. The grid is 64x64.
"""
import math
from typing import List, Optional, Set, Tuple

import numpy as np
from arcengine import (
    ARCBaseGame,
    BlockingMode,
    Camera,
    GameAction,
    Level,
    RenderableUserDisplay,
    Sprite,
)

from gamesofts._action_log import ActionLogState, default_aggregator, compose_default_summary

"."
sprites = {
    "rail_bar_11w": Sprite(
        pixels=[
            [14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14],
        ],
        name="rail_bar_11w",
        visible=False,
        collidable=True,
        tags=["rail_region"],
    ),
    "goal_highlight_frame": Sprite(
        pixels=[
            [5, 5, 5, 5, 5, 5, 5, 5, 5, 5],
            [5, 5, 5, 5, 5, 5, 5, 5, 5, 5],
            [5, 5, 5, 5, 5, 5, 5, 5, 5, 5],
            [5, 5, 5, 5, 5, 5, 5, 5, 5, 5],
            [5, 5, 5, 5, 5, 5, 5, 5, 5, 5],
            [5, 5, 5, 5, 5, 5, 5, 5, 5, 5],
            [5, 5, 5, 5, 5, 5, 5, 5, 5, 5],
            [5, 5, 5, 5, 5, 5, 5, 5, 5, 5],
            [5, 5, 5, 5, 5, 5, 5, 5, 5, 5],
            [5, 5, 5, 5, 5, 5, 5, 5, 5, 5],
        ],
        name="goal_highlight_frame",
        visible=True,
        collidable=True,
        tags=["goal_highlight_frame"],
        layer=1,
    ),
    "wall_tile_right_open": Sprite(
        pixels=[
            [4, 4, 4, 4, -2],
            [4, 4, 4, 4, -2],
            [4, 4, 4, 4, -2],
            [4, 4, 4, 4, -2],
            [4, 4, 4, 4, -2],
        ],
        name="wall_tile_right_open",
        visible=True,
        collidable=True,
        tags=["wall_tile"],
        layer=-5,
    ),
    "shape_t_down": Sprite(
        pixels=[
            [-1, 0, -1],
            [-1, 0, -1],
            [0, 0, 0],
        ],
        name="shape_t_down",
        visible=True,
        collidable=True,
    ),
    "goal_highlight_border": Sprite(
        pixels=[
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, -1, -1, -1, -1, -1, -1, -1, -1, 0],
            [0, -1, -1, -1, -1, -1, -1, -1, -1, 0],
            [0, -1, -1, -1, -1, -1, -1, -1, -1, 0],
            [0, -1, -1, -1, -1, -1, -1, -1, -1, 0],
            [0, -1, -1, -1, -1, -1, -1, -1, -1, 0],
            [0, -1, -1, -1, -1, -1, -1, -1, -1, 0],
            [0, -1, -1, -1, -1, -1, -1, -1, -1, 0],
            [0, -1, -1, -1, -1, -1, -1, -1, -1, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ],
        name="goal_highlight_border",
        visible=False,
        collidable=True,
        tags=["goal_highlight_border"],
        layer=5,
    ),
    "shape_z": Sprite(
        pixels=[
            [0, 0, -1],
            [-1, 0, 0],
            [0, -1, 0],
        ],
        name="shape_z",
        visible=True,
        collidable=True,
    ),
    "shape_s": Sprite(
        pixels=[
            [-1, 0, -1],
            [0, 0, -1],
            [-1, 0, 0],
        ],
        name="shape_s",
        visible=True,
        collidable=True,
        layer=1,
    ),
    "rail_bar_21w": Sprite(
        pixels=[
            [14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14],
        ],
        name="rail_bar_21w",
        visible=False,
        collidable=True,
        tags=["rail_region"],
    ),
    "lock_highlight": Sprite(
        pixels=[
            [0, 0, 0, 0, 0, 0, 0],
            [0, -1, -1, -1, -1, -1, 0],
            [0, -1, -1, -1, -1, -1, 0],
            [0, -1, -1, -1, -1, -1, 0],
            [0, -1, -1, -1, -1, -1, 0],
            [0, -1, -1, -1, -1, -1, 0],
            [0, 0, 0, 0, 0, 0, 0],
        ],
        name="lock_highlight",
        visible=False,
        collidable=True,
        tags=["lock_highlight"],
        layer=-1,
    ),
    "wall_tile": Sprite(
        pixels=[
            [4, 4, 4, 4, 4],
            [4, 4, 4, 4, 4],
            [4, 4, 4, 4, 4],
            [4, 4, 4, 4, 4],
            [4, 4, 4, 4, 4],
        ],
        name="wall_tile",
        visible=True,
        collidable=True,
        tags=["wall_tile"],
        layer=-5,
    ),
    "rail_bar_29h": Sprite(
        pixels=[
            [14],
            [14],
            [14],
            [14],
            [14],
            [14],
            [14],
            [14],
            [14],
            [14],
            [14],
            [14],
            [14],
            [14],
            [14],
            [14],
            [14],
            [14],
            [14],
            [14],
            [14],
            [14],
            [14],
            [14],
            [14],
            [14],
            [14],
            [14],
            [14],
        ],
        name="rail_bar_29h",
        visible=False,
        collidable=True,
        tags=["rail_region"],
    ),
    "pusher_bottom": Sprite(
        pixels=[
            [1, 1, 1, 1, 1],
            [-2, -2, -2, -2, -2],
            [-2, -2, -2, -2, -2],
            [-2, -2, -2, -2, -2],
            [-2, -2, -2, -2, -2],
        ],
        name="pusher_bottom",
        visible=True,
        collidable=True,
        tags=["pusher"],
    ),
    "wall_tile_top_open": Sprite(
        pixels=[
            [-2, -2, -2, -2, -2],
            [4, 4, 4, 4, 4],
            [4, 4, 4, 4, 4],
            [4, 4, 4, 4, 4],
            [4, 4, 4, 4, 4],
        ],
        name="wall_tile_top_open",
        visible=True,
        collidable=True,
        tags=["wall_tile"],
        layer=-5,
    ),
    "lock_key_display": Sprite(
        pixels=[
            [0, -1, -1],
            [-1, 0, -1],
            [-1, -1, 0],
        ],
        name="lock_key_display",
        visible=True,
        collidable=True,
        tags=["lock_key_display"],
    ),
    "pusher_top": Sprite(
        pixels=[
            [-2, -2, -2, -2, -2],
            [-2, -2, -2, -2, -2],
            [-2, -2, -2, -2, -2],
            [-2, -2, -2, -2, -2],
            [1, 1, 1, 1, 1],
        ],
        name="pusher_top",
        visible=True,
        collidable=True,
        tags=["pusher"],
    ),
    "shape_u": Sprite(
        pixels=[
            [0, -1, 0],
            [0, -1, 0],
            [0, 0, 0],
        ],
        name="shape_u",
        visible=True,
        collidable=True,
    ),
    "shape_changer": Sprite(
        pixels=[
            [-2, -2, -2, -2, -2],
            [-2, 0, -2, -2, -2],
            [-2, -2, 0, 0, -2],
            [-2, -2, 0, -2, -2],
            [-2, -2, -2, -2, -2],
        ],
        name="shape_changer",
        visible=True,
        collidable=False,
        tags=["shape_changer"],
        layer=-1,
    ),
    "wall_tile_bottom_open": Sprite(
        pixels=[
            [4, 4, 4, 4, 4],
            [4, 4, 4, 4, 4],
            [4, 4, 4, 4, 4],
            [4, 4, 4, 4, 4],
            [-2, -2, -2, -2, -2],
        ],
        name="wall_tile_bottom_open",
        visible=True,
        collidable=True,
        tags=["wall_tile"],
        layer=-5,
    ),
    "rail_bar_11h": Sprite(
        pixels=[
            [14],
            [14],
            [14],
            [14],
            [14],
            [14],
            [14],
            [14],
            [14],
            [14],
            [14],
        ],
        name="rail_bar_11h",
        visible=False,
        collidable=True,
        tags=["rail_region"],
    ),
    "lock_frame_hideable": Sprite(
        pixels=[
            [5, 5, 5, 5, 5, 5, 5],
            [5, -1, -1, -1, -1, -1, 5],
            [5, -1, -1, -1, -1, -1, 5],
            [5, -1, -1, -1, -1, -1, 5],
            [5, -1, -1, -1, -1, -1, 5],
            [5, -1, -1, -1, -1, -1, 5],
            [5, 5, 5, 5, 5, 5, 5],
        ],
        name="lock_frame_hideable",
        visible=True,
        collidable=True,
        tags=["lock_frame", "hideable"],
        layer=-3,
    ),
    "shape_l": Sprite(
        pixels=[
            [-1, 0, 0],
            [0, -1, 0],
            [-1, 0, -1],
        ],
        name="shape_l",
        visible=True,
        collidable=True,
    ),
    "step_refill": Sprite(
        pixels=[
            [11, 11, 11],
            [11, -1, 11],
            [11, 11, 11],
        ],
        name="step_refill",
        visible=True,
        collidable=False,
        tags=["step_refill"],
        layer=-1,
    ),
    "lock_pedestal": Sprite(
        pixels=[
            [3, 3, -1, -1, -1, -1, -1, 3, 3],
            [3, 3, 3, 3, 3, 3, 3, 3, 3],
            [3, 3, 3, 3, 3, 3, 3, 3, 3],
            [3, 3, 3, 3, 3, 3, 3, 3, 3],
            [3, 3, 3, 3, 3, 3, 3, 3, 3],
            [3, 3, 3, 3, 3, 3, 3, 3, 3],
            [3, 3, 3, 3, 3, 3, 3, 3, 3],
            [3, 3, 3, 3, 3, 3, 3, 3, 3],
            [3, 3, 3, 3, 3, 3, 3, 3, 3],
        ],
        name="lock_pedestal",
        visible=True,
        collidable=True,
        layer=-4,
    ),
    "rotation_changer": Sprite(
        pixels=[
            [-2, -2, -2, -2, -2],
            [-2, -2, 0, -2, -2],
            [-2, 1, 0, 0, -2],
            [-2, -2, 1, -2, -2],
            [-2, -2, -2, -2, -2],
        ],
        name="rotation_changer",
        visible=True,
        collidable=True,
        tags=["rotation_changer"],
        layer=-1,
    ),
    "lock_slot": Sprite(
        pixels=[
            [5, 5, 5, 5, 5],
            [5, 5, 5, 5, 5],
            [5, 5, 5, 5, 5],
            [5, 5, 5, 5, 5],
            [5, 5, 5, 5, 5],
        ],
        name="lock_slot",
        visible=True,
        collidable=False,
        tags=["lock_slot"],
        layer=-3,
    ),
    "player": Sprite(
        pixels=[
            [12, 12, 12, 12, 12],
            [12, 12, 12, 12, 12],
            [9, 9, 9, 9, 9],
            [9, 9, 9, 9, 9],
            [9, 9, 9, 9, 9],
        ],
        name="player",
        visible=True,
        collidable=True,
        tags=["player"],
    ),
    "color_changer": Sprite(
        pixels=[
            [-2, -2, -2, -2, -2],
            [-2, 9, 14, 14, -2],
            [-2, 9, 0, 8, -2],
            [-2, 12, 12, 8, -2],
            [-2, -2, -2, -2, -2],
        ],
        name="color_changer",
        visible=True,
        collidable=False,
        tags=["color_changer"],
        layer=-1,
    ),
    "flash_dot": Sprite(
        pixels=[
            [11],
        ],
        name="flash_dot",
        visible=True,
        collidable=True,
        layer=3,
    ),
    "pusher_left": Sprite(
        pixels=[
            [-2, -2, -2, -2, 1],
            [-2, -2, -2, -2, 1],
            [-2, -2, -2, -2, 1],
            [-2, -2, -2, -2, 1],
            [-2, -2, -2, -2, 1],
        ],
        name="pusher_left",
        visible=True,
        collidable=True,
        tags=["pusher"],
    ),
    "shape_j": Sprite(
        pixels=[
            [0, 0, 0],
            [-1, -1, 0],
            [0, -1, 0],
        ],
        name="shape_j",
        visible=True,
        collidable=False,
        layer=-2,
    ),
    "wall_tile_left_open": Sprite(
        pixels=[
            [-2, 4, 4, 4, 4],
            [-2, 4, 4, 4, 4],
            [-2, 4, 4, 4, 4],
            [-2, 4, 4, 4, 4],
            [-2, 4, 4, 4, 4],
        ],
        name="wall_tile_left_open",
        visible=True,
        collidable=True,
        tags=["wall_tile"],
        layer=-5,
    ),
    "lock_frame": Sprite(
        pixels=[
            [5, 5, 5, 5, 5, 5, 5],
            [5, -1, -1, -1, -1, -1, 5],
            [5, -1, -1, -1, -1, -1, 5],
            [5, -1, -1, -1, -1, -1, 5],
            [5, -1, -1, -1, -1, -1, 5],
            [5, -1, -1, -1, -1, -1, 5],
            [5, 5, 5, 5, 5, 5, 5],
        ],
        name="lock_frame",
        visible=True,
        collidable=True,
        tags=["lock_frame"],
        layer=-3,
    ),
    "hud_piece": Sprite(
        pixels=[
            [0, -1, 0],
            [-1, 0, -1],
            [0, -1, 0],
        ],
        name="hud_piece",
        visible=True,
        collidable=True,
        tags=["hud_piece"],
        layer=10,
    ),
    "rail_region": Sprite(
        pixels=[
            [14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14],
            [14, -1, -1, -1, -1, -1, -1, -1, -1, -1, 14],
            [14, -1, -1, -1, -1, -1, -1, -1, -1, -1, 14],
            [14, -1, -1, -1, -1, -1, -1, -1, -1, -1, 14],
            [14, -1, -1, -1, -1, -1, -1, -1, -1, -1, 14],
            [14, -1, -1, -1, -1, -1, -1, -1, -1, -1, 14],
            [14, -1, -1, -1, -1, -1, -1, -1, -1, -1, 14],
            [14, -1, -1, -1, -1, -1, -1, -1, -1, -1, 14],
            [14, -1, -1, -1, -1, -1, -1, -1, -1, -1, 14],
            [14, -1, -1, -1, -1, -1, -1, -1, -1, -1, 14],
            [14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14],
        ],
        name="rail_region",
        visible=False,
        collidable=True,
        tags=["rail_region"],
    ),
    "ui_background": Sprite(
        pixels=[
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5],
            [4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5],
            [4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5],
            [4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5],
        ],
        name="ui_background",
        visible=True,
        collidable=True,
    ),
    "pusher_right": Sprite(
        pixels=[
            [1, -2, -2, -2, -2],
            [1, -2, -2, -2, -2],
            [1, -2, -2, -2, -2],
            [1, -2, -2, -2, -2],
            [1, -2, -2, -2, -2],
        ],
        name="pusher_right",
        visible=True,
        collidable=True,
        tags=["pusher"],
    ),
}
levels = [
    # Level 1
    Level(
        sprites=[
            sprites["goal_highlight_frame"].clone().set_position(1, 53),
            sprites["goal_highlight_border"].clone().set_position(1, 53),
            sprites["lock_highlight"].clone().set_position(33, 9),
            sprites["wall_tile"].clone().set_position(4, 0),
            sprites["wall_tile"].clone().set_position(9, 0),
            sprites["wall_tile"].clone().set_position(4, 5),
            sprites["wall_tile"].clone().set_position(14, 0),
            sprites["wall_tile"].clone().set_position(19, 0),
            sprites["wall_tile"].clone().set_position(24, 0),
            sprites["wall_tile"].clone().set_position(29, 0),
            sprites["wall_tile"].clone().set_position(39, 0),
            sprites["wall_tile"].clone().set_position(44, 0),
            sprites["wall_tile"].clone().set_position(49, 0),
            sprites["wall_tile"].clone().set_position(54, 0),
            sprites["wall_tile"].clone().set_position(59, 0),
            sprites["wall_tile"].clone().set_position(4, 10),
            sprites["wall_tile"].clone().set_position(4, 15),
            sprites["wall_tile"].clone().set_position(4, 20),
            sprites["wall_tile"].clone().set_position(4, 25),
            sprites["wall_tile"].clone().set_position(59, 15),
            sprites["wall_tile"].clone().set_position(59, 20),
            sprites["wall_tile"].clone().set_position(59, 25),
            sprites["wall_tile"].clone().set_position(59, 30),
            sprites["wall_tile"].clone().set_position(59, 20),
            sprites["wall_tile"].clone().set_position(59, 25),
            sprites["wall_tile"].clone().set_position(59, 30),
            sprites["wall_tile"].clone().set_position(59, 35),
            sprites["wall_tile"].clone().set_position(59, 40),
            sprites["wall_tile"].clone().set_position(59, 45),
            sprites["wall_tile"].clone().set_position(59, 35),
            sprites["wall_tile"].clone().set_position(59, 40),
            sprites["wall_tile"].clone().set_position(59, 45),
            sprites["wall_tile"].clone().set_position(59, 50),
            sprites["wall_tile"].clone().set_position(59, 55),
            sprites["wall_tile"].clone().set_position(59, 50),
            sprites["wall_tile"].clone().set_position(59, 55),
            sprites["wall_tile"].clone().set_position(54, 55),
            sprites["wall_tile"].clone().set_position(49, 55),
            sprites["wall_tile"].clone().set_position(44, 55),
            sprites["wall_tile"].clone().set_position(39, 55),
            sprites["wall_tile"].clone().set_position(34, 55),
            sprites["wall_tile"].clone().set_position(29, 55),
            sprites["wall_tile"].clone().set_position(24, 55),
            sprites["wall_tile"].clone().set_position(19, 55),
            sprites["wall_tile"].clone().set_position(4, 40),
            sprites["wall_tile"].clone().set_position(4, 45),
            sprites["wall_tile"].clone().set_position(4, 50),
            sprites["wall_tile"].clone().set_position(9, 50),
            sprites["wall_tile"].clone().set_position(4, 55),
            sprites["wall_tile"].clone().set_position(9, 55),
            sprites["wall_tile"].clone().set_position(14, 55),
            sprites["wall_tile"].clone().set_position(4, 45),
            sprites["wall_tile"].clone().set_position(54, 25),
            sprites["wall_tile"].clone().set_position(54, 20),
            sprites["wall_tile"].clone().set_position(34, 0),
            sprites["wall_tile"].clone().set_position(59, 10),
            sprites["wall_tile"].clone().set_position(59, 5),
            sprites["wall_tile"].clone().set_position(54, 15),
            sprites["wall_tile"].clone().set_position(54, 10),
            sprites["wall_tile"].clone().set_position(44, 5),
            sprites["wall_tile"].clone().set_position(39, 5),
            sprites["wall_tile"].clone().set_position(34, 5),
            sprites["wall_tile"].clone().set_position(29, 5),
            sprites["wall_tile"].clone().set_position(54, 50),
            sprites["wall_tile"].clone().set_position(54, 45),
            sprites["wall_tile"].clone().set_position(24, 5),
            sprites["wall_tile"].clone().set_position(19, 5),
            sprites["wall_tile"].clone().set_position(9, 35),
            sprites["wall_tile"].clone().set_position(9, 45),
            sprites["wall_tile"].clone().set_position(19, 50),
            sprites["wall_tile"].clone().set_position(9, 40),
            sprites["wall_tile"].clone().set_position(49, 5),
            sprites["wall_tile"].clone().set_position(54, 5),
            sprites["wall_tile"].clone().set_position(49, 50),
            sprites["wall_tile"].clone().set_position(14, 50),
            sprites["wall_tile"].clone().set_position(14, 5),
            sprites["wall_tile"].clone().set_position(9, 5),
            sprites["wall_tile"].clone().set_position(9, 30),
            sprites["wall_tile"].clone().set_position(9, 25),
            sprites["wall_tile"].clone().set_position(9, 20),
            sprites["wall_tile"].clone().set_position(9, 15),
            sprites["wall_tile"].clone().set_position(9, 10),
            sprites["wall_tile"].clone().set_position(49, 10),
            sprites["wall_tile"].clone().set_position(44, 20),
            sprites["wall_tile"].clone().set_position(39, 10),
            sprites["wall_tile"].clone().set_position(44, 10),
            sprites["wall_tile"].clone().set_position(49, 15),
            sprites["wall_tile"].clone().set_position(29, 10),
            sprites["wall_tile"].clone().set_position(29, 15),
            sprites["wall_tile"].clone().set_position(39, 15),
            sprites["wall_tile"].clone().set_position(44, 15),
            sprites["wall_tile"].clone().set_position(49, 20),
            sprites["wall_tile"].clone().set_position(14, 15),
            sprites["wall_tile"].clone().set_position(19, 15),
            sprites["wall_tile"].clone().set_position(24, 15),
            sprites["wall_tile"].clone().set_position(24, 10),
            sprites["wall_tile"].clone().set_position(19, 10),
            sprites["wall_tile"].clone().set_position(14, 10),
            sprites["wall_tile"].clone().set_position(29, 20),
            sprites["wall_tile"].clone().set_position(39, 20),
            sprites["wall_tile"].clone().set_position(24, 20),
            sprites["wall_tile"].clone().set_position(29, 40),
            sprites["wall_tile"].clone().set_position(19, 20),
            sprites["wall_tile"].clone().set_position(14, 20),
            sprites["wall_tile"].clone().set_position(54, 30),
            sprites["wall_tile"].clone().set_position(24, 40),
            sprites["wall_tile"].clone().set_position(14, 45),
            sprites["wall_tile"].clone().set_position(29, 35),
            sprites["wall_tile"].clone().set_position(4, 30).color_remap(None, 4),
            sprites["wall_tile"].clone().set_position(4, 35),
            sprites["wall_tile"].clone().set_position(54, 35),
            sprites["wall_tile"].clone().set_position(54, 40),
            sprites["wall_tile"].clone().set_position(14, 40),
            sprites["wall_tile"].clone().set_position(24, 50),
            sprites["wall_tile"].clone().set_position(29, 50),
            sprites["wall_tile"].clone().set_position(39, 50),
            sprites["wall_tile"].clone().set_position(44, 50),
            sprites["wall_tile"].clone().set_position(34, 50),
            sprites["wall_tile"].clone().set_position(29, 30),
            sprites["lock_key_display"].clone().set_position(35, 11),
            sprites["lock_pedestal"].clone().set_position(32, 8).set_rotation(180),
            sprites["rotation_changer"].clone().set_position(19, 30),
            sprites["lock_slot"].clone().set_position(34, 10),
            sprites["player"].clone().set_position(34, 45),
            sprites["lock_frame"].clone().set_position(33, 9),
            sprites["hud_piece"].clone().set_position(3, 55).set_scale(2),
            sprites["ui_background"].clone(),
        ],
        grid_size=(64, 64),
        data={
            "StepCounter": 42,
            "LockShape": 5,
            "GoalColor": 9,
            "GoalRotation": 0,
            "StartShape": 5,
            "StartColor": 9,
            "StartRotation": 270,
            "Fog": False,
            "StepsDecrement": 1,
        },
    ),
    # Level 2
    Level(
        sprites=[
            sprites["goal_highlight_frame"].clone().set_position(1, 53),
            sprites["goal_highlight_border"].clone().set_position(1, 53),
            sprites["lock_highlight"].clone().set_position(13, 39),
            sprites["wall_tile"].clone().set_position(4, 0),
            sprites["wall_tile"].clone().set_position(9, 0),
            sprites["wall_tile"].clone().set_position(4, 5),
            sprites["wall_tile"].clone().set_position(14, 0),
            sprites["wall_tile"].clone().set_position(19, 0),
            sprites["wall_tile"].clone().set_position(24, 0),
            sprites["wall_tile"].clone().set_position(29, 0),
            sprites["wall_tile"].clone().set_position(39, 0),
            sprites["wall_tile"].clone().set_position(44, 0),
            sprites["wall_tile"].clone().set_position(49, 0),
            sprites["wall_tile"].clone().set_position(54, 0),
            sprites["wall_tile"].clone().set_position(59, 0),
            sprites["wall_tile"].clone().set_position(4, 10),
            sprites["wall_tile"].clone().set_position(4, 15),
            sprites["wall_tile"].clone().set_position(4, 20),
            sprites["wall_tile"].clone().set_position(4, 25),
            sprites["wall_tile"].clone().set_position(4, 30),
            sprites["wall_tile"].clone().set_position(4, 35),
            sprites["wall_tile"].clone().set_position(59, 15),
            sprites["wall_tile"].clone().set_position(59, 20),
            sprites["wall_tile"].clone().set_position(59, 25),
            sprites["wall_tile"].clone().set_position(59, 30),
            sprites["wall_tile"].clone().set_position(59, 20),
            sprites["wall_tile"].clone().set_position(59, 25),
            sprites["wall_tile"].clone().set_position(59, 30),
            sprites["wall_tile"].clone().set_position(59, 35),
            sprites["wall_tile"].clone().set_position(59, 40),
            sprites["wall_tile"].clone().set_position(59, 45),
            sprites["wall_tile"].clone().set_position(59, 35),
            sprites["wall_tile"].clone().set_position(59, 40),
            sprites["wall_tile"].clone().set_position(59, 45),
            sprites["wall_tile"].clone().set_position(59, 50),
            sprites["wall_tile"].clone().set_position(59, 55),
            sprites["wall_tile"].clone().set_position(59, 50),
            sprites["wall_tile"].clone().set_position(59, 55),
            sprites["wall_tile"].clone().set_position(54, 55),
            sprites["wall_tile"].clone().set_position(49, 55),
            sprites["wall_tile"].clone().set_position(44, 55),
            sprites["wall_tile"].clone().set_position(39, 55),
            sprites["wall_tile"].clone().set_position(34, 55),
            sprites["wall_tile"].clone().set_position(29, 55),
            sprites["wall_tile"].clone().set_position(24, 55),
            sprites["wall_tile"].clone().set_position(19, 55),
            sprites["wall_tile"].clone().set_position(4, 40),
            sprites["wall_tile"].clone().set_position(4, 45),
            sprites["wall_tile"].clone().set_position(4, 50),
            sprites["wall_tile"].clone().set_position(9, 50),
            sprites["wall_tile"].clone().set_position(4, 55),
            sprites["wall_tile"].clone().set_position(9, 55),
            sprites["wall_tile"].clone().set_position(14, 55),
            sprites["wall_tile"].clone().set_position(4, 45),
            sprites["wall_tile"].clone().set_position(54, 30),
            sprites["wall_tile"].clone().set_position(34, 0),
            sprites["wall_tile"].clone().set_position(59, 10),
            sprites["wall_tile"].clone().set_position(59, 5),
            sprites["wall_tile"].clone().set_position(54, 15),
            sprites["wall_tile"].clone().set_position(54, 10),
            sprites["wall_tile"].clone().set_position(9, 35),
            sprites["wall_tile"].clone().set_position(9, 45),
            sprites["wall_tile"].clone().set_position(19, 50),
            sprites["wall_tile"].clone().set_position(9, 40),
            sprites["wall_tile"].clone().set_position(54, 5),
            sprites["wall_tile"].clone().set_position(14, 45),
            sprites["wall_tile"].clone().set_position(14, 50),
            sprites["wall_tile"].clone().set_position(9, 5),
            sprites["wall_tile"].clone().set_position(9, 30),
            sprites["wall_tile"].clone().set_position(9, 25),
            sprites["wall_tile"].clone().set_position(19, 30),
            sprites["wall_tile"].clone().set_position(24, 30),
            sprites["wall_tile"].clone().set_position(19, 40),
            sprites["wall_tile"].clone().set_position(19, 45),
            sprites["wall_tile"].clone().set_position(19, 35),
            sprites["wall_tile"].clone().set_position(39, 15),
            sprites["wall_tile"].clone().set_position(39, 35),
            sprites["wall_tile"].clone().set_position(44, 30),
            sprites["wall_tile"].clone().set_position(34, 45),
            sprites["wall_tile"].clone().set_position(14, 5),
            sprites["wall_tile"].clone().set_position(39, 20),
            sprites["wall_tile"].clone().set_position(44, 20),
            sprites["wall_tile"].clone().set_position(24, 20),
            sprites["wall_tile"].clone().set_position(44, 25),
            sprites["wall_tile"].clone().set_position(39, 40),
            sprites["wall_tile"].clone().set_position(39, 45),
            sprites["wall_tile"].clone().set_position(24, 35),
            sprites["wall_tile"].clone().set_position(24, 25),
            sprites["wall_tile"].clone().set_position(24, 50),
            sprites["wall_tile"].clone().set_position(19, 25),
            sprites["wall_tile"].clone().set_position(24, 40),
            sprites["wall_tile"].clone().set_position(24, 45),
            sprites["wall_tile"].clone().set_position(29, 45),
            sprites["wall_tile"].clone().set_position(29, 30),
            sprites["wall_tile"].clone().set_position(29, 25),
            sprites["wall_tile"].clone().set_position(24, 15),
            sprites["wall_tile"].clone().set_position(44, 35),
            sprites["wall_tile"].clone().set_position(54, 34),
            sprites["wall_tile"].clone().set_position(29, 50),
            sprites["wall_tile"].clone().set_position(34, 50),
            sprites["lock_key_display"].clone().set_position(15, 41),
            sprites["step_refill"].clone().set_position(15, 16),
            sprites["step_refill"].clone().set_position(40, 51),
            sprites["lock_pedestal"].clone().set_position(12, 38),
            sprites["rotation_changer"].clone().set_position(49, 45),
            sprites["lock_slot"].clone().set_position(14, 40),
            sprites["player"].clone().set_position(29, 40),
            sprites["lock_frame"].clone().set_position(13, 39),
            sprites["hud_piece"].clone().set_position(3, 55).set_scale(2),
            sprites["ui_background"].clone(),
        ],
        grid_size=(64, 64),
        data={
            "StepCounter": 42,
            "LockShape": 5,
            "GoalColor": 9,
            "GoalRotation": 270,
            "StartShape": 5,
            "StartColor": 9,
            "StartRotation": 0,
            "Fog": False,
        },
    ),
    # Level 3
    Level(
        sprites=[
            sprites["goal_highlight_frame"].clone().set_position(1, 53),
            sprites["wall_tile_right_open"].clone().set_position(4, 5),
            sprites["goal_highlight_border"].clone().set_position(1, 53),
            sprites["lock_highlight"].clone().set_position(53, 49),
            sprites["wall_tile"].clone().set_position(4, 0),
            sprites["wall_tile"].clone().set_position(9, 0),
            sprites["wall_tile"].clone().set_position(14, 0),
            sprites["wall_tile"].clone().set_position(19, 0),
            sprites["wall_tile"].clone().set_position(24, 0),
            sprites["wall_tile"].clone().set_position(29, 0),
            sprites["wall_tile"].clone().set_position(39, 0),
            sprites["wall_tile"].clone().set_position(44, 0),
            sprites["wall_tile"].clone().set_position(49, 0),
            sprites["wall_tile"].clone().set_position(59, 0),
            sprites["wall_tile"].clone().set_position(4, 10),
            sprites["wall_tile"].clone().set_position(4, 15),
            sprites["wall_tile"].clone().set_position(4, 20),
            sprites["wall_tile"].clone().set_position(4, 25),
            sprites["wall_tile"].clone().set_position(4, 30),
            sprites["wall_tile"].clone().set_position(4, 35),
            sprites["wall_tile"].clone().set_position(59, 20),
            sprites["wall_tile"].clone().set_position(59, 25),
            sprites["wall_tile"].clone().set_position(59, 30),
            sprites["wall_tile"].clone().set_position(59, 35),
            sprites["wall_tile"].clone().set_position(59, 40),
            sprites["wall_tile"].clone().set_position(59, 45),
            sprites["wall_tile"].clone().set_position(59, 50),
            sprites["wall_tile"].clone().set_position(59, 55),
            sprites["wall_tile"].clone().set_position(49, 55),
            sprites["wall_tile"].clone().set_position(44, 55),
            sprites["wall_tile"].clone().set_position(39, 55),
            sprites["wall_tile"].clone().set_position(34, 55),
            sprites["wall_tile"].clone().set_position(29, 55),
            sprites["wall_tile"].clone().set_position(24, 55),
            sprites["wall_tile"].clone().set_position(19, 55),
            sprites["wall_tile"].clone().set_position(4, 40),
            sprites["wall_tile"].clone().set_position(4, 45),
            sprites["wall_tile"].clone().set_position(4, 50),
            sprites["wall_tile"].clone().set_position(9, 50),
            sprites["wall_tile"].clone().set_position(4, 55),
            sprites["wall_tile"].clone().set_position(9, 55),
            sprites["wall_tile"].clone().set_position(14, 55),
            sprites["wall_tile"].clone().set_position(4, 45),
            sprites["wall_tile"].clone().set_position(34, 0),
            sprites["wall_tile"].clone().set_position(59, 10),
            sprites["wall_tile"].clone().set_position(59, 5),
            sprites["wall_tile"].clone().set_position(39, 10),
            sprites["wall_tile"].clone().set_position(14, 25),
            sprites["wall_tile"].clone().set_position(19, 40),
            sprites["wall_tile"].clone().set_position(19, 45),
            sprites["wall_tile"].clone().set_position(19, 35),
            sprites["wall_tile"].clone().set_position(49, 50),
            sprites["wall_tile"].clone().set_position(39, 35),
            sprites["wall_tile"].clone().set_position(14, 30),
            sprites["wall_tile"].clone().set_position(49, 45),
            sprites["wall_tile"].clone().set_position(49, 40),
            sprites["wall_tile"].clone().set_position(14, 20),
            sprites["wall_tile"].clone().set_position(14, 50),
            sprites["wall_tile"].clone().set_position(39, 5),
            sprites["wall_tile"].clone().set_position(44, 45),
            sprites["wall_tile"].clone().set_position(19, 50),
            sprites["wall_tile"].clone().set_position(44, 40),
            sprites["wall_tile"].clone().set_position(39, 50),
            sprites["wall_tile"].clone().set_position(44, 20),
            sprites["wall_tile"].clone().set_position(49, 20),
            sprites["wall_tile"].clone().set_position(39, 20),
            sprites["wall_tile"].clone().set_position(19, 10),
            sprites["wall_tile"].clone().set_position(14, 35),
            sprites["wall_tile"].clone().set_position(39, 15),
            sprites["wall_tile"].clone().set_position(34, 35),
            sprites["wall_tile"].clone().set_position(14, 10),
            sprites["wall_tile"].clone().set_position(14, 15),
            sprites["wall_tile"].clone().set_position(49, 35),
            sprites["wall_tile"].clone().set_position(24, 35),
            sprites["wall_tile"].clone().set_position(34, 10),
            sprites["wall_tile"].clone().set_position(24, 10),
            sprites["wall_tile"].clone().set_position(59, 15),
            sprites["wall_tile"].clone().set_position(54, 55),
            sprites["wall_tile"].clone().set_position(44, 35),
            sprites["wall_tile"].clone().set_position(39, 40),
            sprites["wall_tile"].clone().set_position(39, 45),
            sprites["wall_tile"].clone().set_position(44, 50),
            sprites["pusher_bottom"].clone().set_position(54, 4),
            sprites["lock_key_display"].clone().set_position(55, 51),
            sprites["wall_tile_bottom_open"].clone().set_position(54, 0),
            sprites["step_refill"].clone().set_position(35, 16),
            sprites["step_refill"].clone().set_position(20, 31),
            sprites["lock_pedestal"].clone().set_position(52, 48),
            sprites["rotation_changer"].clone().set_position(49, 10),
            sprites["lock_slot"].clone().set_position(54, 50),
            sprites["player"].clone().set_position(9, 45),
            sprites["color_changer"].clone().set_position(29, 45),
            sprites["lock_frame"].clone().set_position(53, 49),
            sprites["hud_piece"].clone().set_position(3, 55).set_scale(2),
            sprites["ui_background"].clone(),
            sprites["pusher_right"].clone().set_position(8, 5),
        ],
        grid_size=(64, 64),
        data={
            "StepCounter": 42,
            "LockShape": 5,
            "GoalColor": 9,
            "GoalRotation": 180,
            "StartShape": 5,
            "StartColor": 12,
            "StartRotation": 0,
            "Fog": False,
        },
    ),
    # Level 4
    Level(
        sprites=[
            sprites["goal_highlight_frame"].clone().set_position(1, 53),
            sprites["wall_tile_right_open"].clone().set_position(29, 20),
            sprites["wall_tile_right_open"].clone().set_position(4, 35),
            sprites["goal_highlight_border"].clone().set_position(1, 53),
            sprites["lock_highlight"].clone().set_position(8, 4),
            sprites["wall_tile"].clone().set_position(4, 0),
            sprites["wall_tile"].clone().set_position(9, 0),
            sprites["wall_tile"].clone().set_position(4, 5),
            sprites["wall_tile"].clone().set_position(14, 0),
            sprites["wall_tile"].clone().set_position(19, 0),
            sprites["wall_tile"].clone().set_position(24, 0),
            sprites["wall_tile"].clone().set_position(29, 0),
            sprites["wall_tile"].clone().set_position(39, 0),
            sprites["wall_tile"].clone().set_position(44, 0),
            sprites["wall_tile"].clone().set_position(49, 0),
            sprites["wall_tile"].clone().set_position(54, 0),
            sprites["wall_tile"].clone().set_position(59, 0),
            sprites["wall_tile"].clone().set_position(4, 10),
            sprites["wall_tile"].clone().set_position(4, 15),
            sprites["wall_tile"].clone().set_position(4, 20),
            sprites["wall_tile"].clone().set_position(4, 25),
            sprites["wall_tile"].clone().set_position(4, 30),
            sprites["wall_tile"].clone().set_position(59, 15),
            sprites["wall_tile"].clone().set_position(59, 20),
            sprites["wall_tile"].clone().set_position(59, 25),
            sprites["wall_tile"].clone().set_position(59, 30),
            sprites["wall_tile"].clone().set_position(59, 20),
            sprites["wall_tile"].clone().set_position(59, 25),
            sprites["wall_tile"].clone().set_position(59, 30),
            sprites["wall_tile"].clone().set_position(59, 35),
            sprites["wall_tile"].clone().set_position(59, 40),
            sprites["wall_tile"].clone().set_position(59, 45),
            sprites["wall_tile"].clone().set_position(59, 35),
            sprites["wall_tile"].clone().set_position(59, 40),
            sprites["wall_tile"].clone().set_position(59, 45),
            sprites["wall_tile"].clone().set_position(59, 50),
            sprites["wall_tile"].clone().set_position(59, 55),
            sprites["wall_tile"].clone().set_position(59, 50),
            sprites["wall_tile"].clone().set_position(59, 55),
            sprites["wall_tile"].clone().set_position(54, 55),
            sprites["wall_tile"].clone().set_position(49, 55),
            sprites["wall_tile"].clone().set_position(44, 55),
            sprites["wall_tile"].clone().set_position(39, 55),
            sprites["wall_tile"].clone().set_position(34, 55),
            sprites["wall_tile"].clone().set_position(29, 55),
            sprites["wall_tile"].clone().set_position(24, 55),
            sprites["wall_tile"].clone().set_position(19, 55),
            sprites["wall_tile"].clone().set_position(4, 40),
            sprites["wall_tile"].clone().set_position(4, 45),
            sprites["wall_tile"].clone().set_position(4, 50),
            sprites["wall_tile"].clone().set_position(9, 50),
            sprites["wall_tile"].clone().set_position(4, 55),
            sprites["wall_tile"].clone().set_position(9, 55),
            sprites["wall_tile"].clone().set_position(14, 55),
            sprites["wall_tile"].clone().set_position(4, 45),
            sprites["wall_tile"].clone().set_position(59, 10),
            sprites["wall_tile"].clone().set_position(59, 5),
            sprites["wall_tile"].clone().set_position(14, 10),
            sprites["wall_tile"].clone().set_position(9, 10),
            sprites["wall_tile"].clone().set_position(24, 25),
            sprites["wall_tile"].clone().set_position(29, 30),
            sprites["wall_tile"].clone().set_position(19, 10),
            sprites["wall_tile"].clone().set_position(9, 20),
            sprites["wall_tile"].clone().set_position(29, 25),
            sprites["wall_tile"].clone().set_position(29, 35),
            sprites["wall_tile"].clone().set_position(34, 35),
            sprites["wall_tile"].clone().set_position(19, 50),
            sprites["wall_tile"].clone().set_position(39, 50),
            sprites["wall_tile"].clone().set_position(9, 15),
            sprites["wall_tile"].clone().set_position(49, 10),
            sprites["wall_tile"].clone().set_position(44, 10),
            sprites["wall_tile"].clone().set_position(39, 45),
            sprites["wall_tile"].clone().set_position(39, 50),
            sprites["wall_tile"].clone().set_position(44, 50),
            sprites["wall_tile"].clone().set_position(19, 25),
            sprites["wall_tile"].clone().set_position(39, 35),
            sprites["wall_tile"].clone().set_position(14, 50),
            sprites["wall_tile"].clone().set_position(9, 45),
            sprites["wall_tile"].clone().set_position(29, 5),
            sprites["wall_tile"].clone().set_position(14, 15),
            sprites["wall_tile"].clone().set_position(34, 0),
            sprites["wall_tile"].clone().set_position(29, 10),
            sprites["wall_tile"].clone().set_position(34, 5),
            sprites["wall_tile"].clone().set_position(54, 10),
            sprites["pusher_bottom"].clone().set_position(19, 34),
            sprites["pusher_bottom"].clone().set_position(44, 19),
            sprites["wall_tile_top_open"].clone().set_position(39, 30),
            sprites["lock_key_display"].clone().set_position(10, 6),
            sprites["pusher_top"].clone().set_position(39, 26),
            sprites["shape_changer"].clone().set_position(24, 30),
            sprites["wall_tile_bottom_open"].clone().set_position(19, 30),
            sprites["wall_tile_bottom_open"].clone().set_position(44, 15),
            sprites["step_refill"].clone().set_position(35, 51),
            sprites["step_refill"].clone().set_position(20, 16),
            sprites["lock_pedestal"].clone().set_position(7, 3).set_rotation(90),
            sprites["lock_slot"].clone().set_position(9, 5),
            sprites["player"].clone().set_position(54, 5),
            sprites["color_changer"].clone().set_position(34, 30),
            sprites["pusher_left"].clone().set_position(45, 25),
            sprites["pusher_left"].clone().set_position(25, 40),
            sprites["pusher_left"].clone().set_position(45, 40),
            sprites["wall_tile_left_open"].clone().set_position(49, 25),
            sprites["wall_tile_left_open"].clone().set_position(29, 40),
            sprites["wall_tile_left_open"].clone().set_position(49, 40),
            sprites["lock_frame"].clone().set_position(8, 4),
            sprites["hud_piece"].clone().set_position(3, 55).set_scale(2),
            sprites["ui_background"].clone(),
            sprites["pusher_right"].clone().set_position(33, 20),
            sprites["pusher_right"].clone().set_position(8, 35),
        ],
        grid_size=(64, 64),
        data={
            "StepCounter": 42,
            "LockShape": 5,
            "GoalColor": 9,
            "GoalRotation": 0,
            "StartShape": 4,
            "StartColor": 14,
            "StartRotation": 0,
            "Fog": False,
            "StepsDecrement": 1,
        },
    ),
    # Level 5
    Level(
        sprites=[
            sprites["rail_bar_11w"].clone().set_position(14, 35),
            sprites["goal_highlight_frame"].clone().set_position(1, 53),
            sprites["wall_tile_right_open"].clone().set_position(29, 20),
            sprites["wall_tile_right_open"].clone().set_position(39, 40),
            sprites["goal_highlight_border"].clone().set_position(1, 53),
            sprites["lock_highlight"].clone().set_position(53, 4),
            sprites["wall_tile"].clone().set_position(4, 0),
            sprites["wall_tile"].clone().set_position(9, 0),
            sprites["wall_tile"].clone().set_position(4, 5),
            sprites["wall_tile"].clone().set_position(19, 0),
            sprites["wall_tile"].clone().set_position(24, 0),
            sprites["wall_tile"].clone().set_position(29, 0),
            sprites["wall_tile"].clone().set_position(39, 0),
            sprites["wall_tile"].clone().set_position(44, 0),
            sprites["wall_tile"].clone().set_position(49, 0),
            sprites["wall_tile"].clone().set_position(54, 0),
            sprites["wall_tile"].clone().set_position(59, 0),
            sprites["wall_tile"].clone().set_position(4, 10),
            sprites["wall_tile"].clone().set_position(4, 15),
            sprites["wall_tile"].clone().set_position(4, 20),
            sprites["wall_tile"].clone().set_position(4, 25),
            sprites["wall_tile"].clone().set_position(4, 30),
            sprites["wall_tile"].clone().set_position(4, 35),
            sprites["wall_tile"].clone().set_position(59, 50),
            sprites["wall_tile"].clone().set_position(59, 55),
            sprites["wall_tile"].clone().set_position(39, 55),
            sprites["wall_tile"].clone().set_position(34, 55),
            sprites["wall_tile"].clone().set_position(29, 55),
            sprites["wall_tile"].clone().set_position(24, 55),
            sprites["wall_tile"].clone().set_position(19, 55),
            sprites["wall_tile"].clone().set_position(4, 40),
            sprites["wall_tile"].clone().set_position(4, 45),
            sprites["wall_tile"].clone().set_position(4, 50),
            sprites["wall_tile"].clone().set_position(9, 50),
            sprites["wall_tile"].clone().set_position(4, 55),
            sprites["wall_tile"].clone().set_position(9, 55),
            sprites["wall_tile"].clone().set_position(14, 55),
            sprites["wall_tile"].clone().set_position(4, 45),
            sprites["wall_tile"].clone().set_position(59, 5),
            sprites["wall_tile"].clone().set_position(49, 10),
            sprites["wall_tile"].clone().set_position(49, 5),
            sprites["wall_tile"].clone().set_position(29, 30),
            sprites["wall_tile"].clone().set_position(9, 20),
            sprites["wall_tile"].clone().set_position(24, 30),
            sprites["wall_tile"].clone().set_position(24, 20),
            sprites["wall_tile"].clone().set_position(34, 30),
            sprites["wall_tile"].clone().set_position(49, 45),
            sprites["wall_tile"].clone().set_position(49, 20),
            sprites["wall_tile"].clone().set_position(44, 55),
            sprites["wall_tile"].clone().set_position(49, 55),
            sprites["wall_tile"].clone().set_position(59, 10),
            sprites["wall_tile"].clone().set_position(59, 20),
            sprites["wall_tile"].clone().set_position(59, 25),
            sprites["wall_tile"].clone().set_position(59, 35),
            sprites["wall_tile"].clone().set_position(59, 40),
            sprites["wall_tile"].clone().set_position(59, 45),
            sprites["wall_tile"].clone().set_position(39, 45),
            sprites["wall_tile"].clone().set_position(44, 45),
            sprites["wall_tile"].clone().set_position(29, 35),
            sprites["wall_tile"].clone().set_position(9, 5),
            sprites["wall_tile"].clone().set_position(34, 45),
            sprites["wall_tile"].clone().set_position(29, 5),
            sprites["wall_tile"].clone().set_position(29, 10),
            sprites["wall_tile"].clone().set_position(14, 20),
            sprites["wall_tile"].clone().set_position(14, 0),
            sprites["wall_tile"].clone().set_position(19, 30),
            sprites["wall_tile"].clone().set_position(14, 30),
            sprites["wall_tile"].clone().set_position(9, 15),
            sprites["wall_tile"].clone().set_position(29, 45),
            sprites["wall_tile"].clone().set_position(14, 50),
            sprites["wall_tile"].clone().set_position(9, 45),
            sprites["wall_tile"].clone().set_position(49, 15),
            sprites["wall_tile"].clone().set_position(59, 15),
            sprites["wall_tile"].clone().set_position(44, 10),
            sprites["pusher_bottom"].clone().set_position(34, 4),
            sprites["pusher_bottom"].clone().set_position(49, 29),
            sprites["wall_tile_top_open"].clone().set_position(54, 55),
            sprites["wall_tile_top_open"].clone().set_position(39, 30),
            sprites["lock_key_display"].clone().set_position(55, 6),
            sprites["pusher_top"].clone().set_position(54, 51),
            sprites["pusher_top"].clone().set_position(39, 26),
            sprites["shape_changer"].clone().set_position(19, 10),
            sprites["wall_tile_bottom_open"].clone().set_position(34, 0),
            sprites["wall_tile_bottom_open"].clone().set_position(49, 25),
            sprites["step_refill"].clone().set_position(15, 46),
            sprites["step_refill"].clone().set_position(45, 6),
            sprites["step_refill"].clone().set_position(10, 11),
            sprites["lock_pedestal"].clone().set_position(52, 3).set_rotation(180),
            sprites["rotation_changer"].clone().set_position(14, 35),
            sprites["lock_slot"].clone().set_position(54, 5),
            sprites["player"].clone().set_position(49, 40),
            sprites["color_changer"].clone().set_position(29, 25),
            sprites["pusher_left"].clone().set_position(55, 30),
            sprites["pusher_left"].clone().set_position(20, 25),
            sprites["wall_tile_left_open"].clone().set_position(59, 30),
            sprites["wall_tile_left_open"].clone().set_position(24, 25),
            sprites["lock_frame"].clone().set_position(53, 4),
            sprites["hud_piece"].clone().set_position(3, 55).set_scale(2),
            sprites["ui_background"].clone(),
            sprites["pusher_right"].clone().set_position(33, 20),
            sprites["pusher_right"].clone().set_position(43, 40),
        ],
        grid_size=(64, 64),
        data={
            "StepCounter": 42,
            "LockShape": 0,
            "GoalColor": 8,
            "GoalRotation": 180,
            "StartShape": 4,
            "StartColor": 12,
            "StartRotation": 0,
            "Fog": False,
        },
    ),
    # Level 6
    Level(
        sprites=[
            sprites["goal_highlight_frame"].clone().set_position(1, 53),
            sprites["goal_highlight_border"].clone().set_position(1, 53),
            sprites["rail_bar_21w"].clone().set_position(14, 40),
            sprites["rail_bar_21w"].clone().set_position(14, 10),
            sprites["lock_highlight"].clone().set_position(53, 34),
            sprites["lock_highlight"].clone().set_position(53, 49),
            sprites["wall_tile"].clone().set_position(4, 0),
            sprites["wall_tile"].clone().set_position(9, 0),
            sprites["wall_tile"].clone().set_position(4, 5),
            sprites["wall_tile"].clone().set_position(14, 0),
            sprites["wall_tile"].clone().set_position(19, 0),
            sprites["wall_tile"].clone().set_position(24, 0),
            sprites["wall_tile"].clone().set_position(29, 0),
            sprites["wall_tile"].clone().set_position(39, 0),
            sprites["wall_tile"].clone().set_position(59, 0),
            sprites["wall_tile"].clone().set_position(4, 10),
            sprites["wall_tile"].clone().set_position(4, 15),
            sprites["wall_tile"].clone().set_position(4, 20),
            sprites["wall_tile"].clone().set_position(4, 25),
            sprites["wall_tile"].clone().set_position(4, 30),
            sprites["wall_tile"].clone().set_position(4, 35),
            sprites["wall_tile"].clone().set_position(59, 25),
            sprites["wall_tile"].clone().set_position(59, 30),
            sprites["wall_tile"].clone().set_position(59, 35),
            sprites["wall_tile"].clone().set_position(59, 40),
            sprites["wall_tile"].clone().set_position(59, 45),
            sprites["wall_tile"].clone().set_position(59, 50),
            sprites["wall_tile"].clone().set_position(59, 55),
            sprites["wall_tile"].clone().set_position(49, 55),
            sprites["wall_tile"].clone().set_position(44, 55),
            sprites["wall_tile"].clone().set_position(39, 55),
            sprites["wall_tile"].clone().set_position(34, 55),
            sprites["wall_tile"].clone().set_position(29, 55),
            sprites["wall_tile"].clone().set_position(24, 55),
            sprites["wall_tile"].clone().set_position(19, 55),
            sprites["wall_tile"].clone().set_position(4, 40),
            sprites["wall_tile"].clone().set_position(4, 45),
            sprites["wall_tile"].clone().set_position(4, 50),
            sprites["wall_tile"].clone().set_position(9, 50),
            sprites["wall_tile"].clone().set_position(4, 55),
            sprites["wall_tile"].clone().set_position(9, 55),
            sprites["wall_tile"].clone().set_position(14, 55),
            sprites["wall_tile"].clone().set_position(4, 45),
            sprites["wall_tile"].clone().set_position(34, 0),
            sprites["wall_tile"].clone().set_position(59, 10),
            sprites["wall_tile"].clone().set_position(59, 5),
            sprites["wall_tile"].clone().set_position(29, 35),
            sprites["wall_tile"].clone().set_position(24, 35),
            sprites["wall_tile"].clone().set_position(34, 35),
            sprites["wall_tile"].clone().set_position(49, 35),
            sprites["wall_tile"].clone().set_position(49, 40),
            sprites["wall_tile"].clone().set_position(49, 45),
            sprites["wall_tile"].clone().set_position(49, 50),
            sprites["wall_tile"].clone().set_position(49, 30),
            sprites["wall_tile"].clone().set_position(44, 30),
            sprites["wall_tile"].clone().set_position(19, 15),
            sprites["wall_tile"].clone().set_position(14, 35),
            sprites["wall_tile"].clone().set_position(24, 15),
            sprites["wall_tile"].clone().set_position(34, 30),
            sprites["wall_tile"].clone().set_position(19, 35),
            sprites["wall_tile"].clone().set_position(29, 15),
            sprites["wall_tile"].clone().set_position(14, 30),
            sprites["wall_tile"].clone().set_position(34, 15),
            sprites["wall_tile"].clone().set_position(14, 15),
            sprites["wall_tile"].clone().set_position(34, 20),
            sprites["wall_tile"].clone().set_position(14, 20),
            sprites["wall_tile"].clone().set_position(54, 55),
            sprites["wall_tile"].clone().set_position(44, 0),
            sprites["wall_tile"].clone().set_position(54, 0),
            sprites["wall_tile"].clone().set_position(59, 15),
            sprites["wall_tile"].clone().set_position(44, 25),
            sprites["wall_tile"].clone().set_position(59, 20),
            sprites["wall_tile"].clone().set_position(44, 35),
            sprites["wall_tile"].clone().set_position(44, 50),
            sprites["wall_tile"].clone().set_position(39, 50),
            sprites["wall_tile"].clone().set_position(44, 45),
            sprites["wall_tile"].clone().set_position(44, 40),
            sprites["wall_tile"].clone().set_position(44, 5),
            sprites["wall_tile"].clone().set_position(44, 10),
            sprites["wall_tile"].clone().set_position(54, 15),
            sprites["pusher_bottom"].clone().set_position(49, 4),
            sprites["lock_key_display"].clone().set_position(55, 51),
            sprites["lock_key_display"].clone().set_position(55, 36),
            sprites["shape_changer"].clone().set_position(14, 10),
            sprites["wall_tile_bottom_open"].clone().set_position(49, 0),
            sprites["lock_frame_hideable"].clone().set_position(53, 34),
            sprites["step_refill"].clone().set_position(40, 6),
            sprites["step_refill"].clone().set_position(10, 46),
            sprites["step_refill"].clone().set_position(10, 6),
            sprites["lock_pedestal"].clone().set_position(52, 48),
            sprites["lock_pedestal"].clone().set_position(52, 33),
            sprites["rotation_changer"].clone().set_position(34, 40),
            sprites["lock_slot"].clone().set_position(54, 50),
            sprites["lock_slot"].clone().set_position(54, 35),
            sprites["player"].clone().set_position(24, 50),
            sprites["color_changer"].clone().set_position(24, 30),
            sprites["pusher_left"].clone().set_position(50, 20),
            sprites["wall_tile_left_open"].clone().set_position(54, 20),
            sprites["lock_frame"].clone().set_position(53, 49),
            sprites["hud_piece"].clone().set_position(3, 55).set_scale(2),
            sprites["rail_region"].clone().set_position(19, 20),
            sprites["ui_background"].clone(),
        ],
        grid_size=(64, 64),
        data={
            "StepCounter": 42,
            "LockShape": [5, 0],
            "GoalColor": [9, 8],
            "GoalRotation": [90, 180],
            "StartShape": 0,
            "StartColor": 14,
            "StartRotation": 0,
            "Fog": False,
            "StepsDecrement": 1,
        },
    ),
    # Level 7
    Level(
        sprites=[
            sprites["goal_highlight_frame"].clone().set_position(1, 53),
            sprites["goal_highlight_border"].clone().set_position(1, 53),
            sprites["lock_highlight"].clone().set_position(28, 49),
            sprites["wall_tile"].clone().set_position(4, 0),
            sprites["wall_tile"].clone().set_position(9, 0),
            sprites["wall_tile"].clone().set_position(4, 5),
            sprites["wall_tile"].clone().set_position(14, 0),
            sprites["wall_tile"].clone().set_position(19, 0),
            sprites["wall_tile"].clone().set_position(24, 0),
            sprites["wall_tile"].clone().set_position(29, 0),
            sprites["wall_tile"].clone().set_position(39, 0),
            sprites["wall_tile"].clone().set_position(44, 0),
            sprites["wall_tile"].clone().set_position(49, 0),
            sprites["wall_tile"].clone().set_position(54, 0),
            sprites["wall_tile"].clone().set_position(59, 0),
            sprites["wall_tile"].clone().set_position(4, 10),
            sprites["wall_tile"].clone().set_position(4, 15),
            sprites["wall_tile"].clone().set_position(4, 20),
            sprites["wall_tile"].clone().set_position(4, 25),
            sprites["wall_tile"].clone().set_position(4, 30),
            sprites["wall_tile"].clone().set_position(4, 35),
            sprites["wall_tile"].clone().set_position(59, 20),
            sprites["wall_tile"].clone().set_position(59, 30),
            sprites["wall_tile"].clone().set_position(59, 45),
            sprites["wall_tile"].clone().set_position(59, 50),
            sprites["wall_tile"].clone().set_position(59, 55),
            sprites["wall_tile"].clone().set_position(59, 55),
            sprites["wall_tile"].clone().set_position(54, 55),
            sprites["wall_tile"].clone().set_position(49, 55),
            sprites["wall_tile"].clone().set_position(44, 55),
            sprites["wall_tile"].clone().set_position(39, 55),
            sprites["wall_tile"].clone().set_position(34, 55),
            sprites["wall_tile"].clone().set_position(29, 55),
            sprites["wall_tile"].clone().set_position(24, 55),
            sprites["wall_tile"].clone().set_position(19, 55),
            sprites["wall_tile"].clone().set_position(4, 40),
            sprites["wall_tile"].clone().set_position(4, 45),
            sprites["wall_tile"].clone().set_position(4, 50),
            sprites["wall_tile"].clone().set_position(9, 50),
            sprites["wall_tile"].clone().set_position(4, 55),
            sprites["wall_tile"].clone().set_position(9, 55),
            sprites["wall_tile"].clone().set_position(14, 55),
            sprites["wall_tile"].clone().set_position(4, 45),
            sprites["wall_tile"].clone().set_position(34, 0),
            sprites["wall_tile"].clone().set_position(59, 10),
            sprites["wall_tile"].clone().set_position(59, 5),
            sprites["wall_tile"].clone().set_position(24, 40),
            sprites["wall_tile"].clone().set_position(44, 10),
            sprites["wall_tile"].clone().set_position(44, 5),
            sprites["wall_tile"].clone().set_position(44, 15),
            sprites["wall_tile"].clone().set_position(39, 45),
            sprites["wall_tile"].clone().set_position(24, 45),
            sprites["wall_tile"].clone().set_position(34, 45),
            sprites["wall_tile"].clone().set_position(24, 50),
            sprites["wall_tile"].clone().set_position(34, 50),
            sprites["wall_tile"].clone().set_position(44, 20),
            sprites["wall_tile"].clone().set_position(44, 25),
            sprites["wall_tile"].clone().set_position(19, 50),
            sprites["wall_tile"].clone().set_position(24, 35),
            sprites["wall_tile"].clone().set_position(39, 50),
            sprites["wall_tile"].clone().set_position(9, 45),
            sprites["wall_tile"].clone().set_position(14, 50),
            sprites["wall_tile"].clone().set_position(19, 45),
            sprites["wall_tile"].clone().set_position(29, 15),
            sprites["wall_tile"].clone().set_position(59, 15),
            sprites["wall_tile"].clone().set_position(59, 25),
            sprites["wall_tile"].clone().set_position(59, 35),
            sprites["wall_tile"].clone().set_position(59, 40),
            sprites["wall_tile"].clone().set_position(44, 45),
            sprites["wall_tile"].clone().set_position(24, 15),
            sprites["wall_tile"].clone().set_position(24, 20),
            sprites["wall_tile"].clone().set_position(19, 20),
            sprites["wall_tile"].clone().set_position(54, 45),
            sprites["wall_tile"].clone().set_position(34, 40),
            sprites["wall_tile"].clone().set_position(34, 5),
            sprites["wall_tile"].clone().set_position(24, 10),
            sprites["wall_tile"].clone().set_position(24, 30),
            sprites["wall_tile"].clone().set_position(19, 30),
            sprites["wall_tile"].clone().set_position(14, 20),
            sprites["wall_tile"].clone().set_position(14, 30),
            sprites["rail_bar_29h"].clone().set_position(54, 5),
            sprites["pusher_bottom"].clone().set_position(39, 19),
            sprites["wall_tile_top_open"].clone().set_position(34, 35),
            sprites["lock_key_display"].clone().set_position(30, 51),
            sprites["pusher_top"].clone().set_position(34, 31),
            sprites["shape_changer"].clone().set_position(19, 40),
            sprites["wall_tile_bottom_open"].clone().set_position(39, 15),
            sprites["step_refill"].clone().set_position(30, 21),
            sprites["step_refill"].clone().set_position(50, 6),
            sprites["step_refill"].clone().set_position(15, 46),
            sprites["step_refill"].clone().set_position(40, 6),
            sprites["step_refill"].clone().set_position(55, 51),
            sprites["step_refill"].clone().set_position(10, 6),
            sprites["lock_pedestal"].clone().set_position(27, 48),
            sprites["rotation_changer"].clone().set_position(54, 10),
            sprites["lock_slot"].clone().set_position(29, 50),
            sprites["player"].clone().set_position(19, 15),
            sprites["color_changer"].clone().set_position(9, 40),
            sprites["pusher_left"].clone().set_position(40, 30),
            sprites["wall_tile_left_open"].clone().set_position(44, 30),
            sprites["lock_frame"].clone().set_position(28, 49),
            sprites["hud_piece"].clone().set_position(3, 55).set_scale(2),
            sprites["ui_background"].clone(),
        ],
        grid_size=(64, 64),
        data={
            "StepCounter": 42,
            "LockShape": 0,
            "GoalColor": 8,
            "GoalRotation": 180,
            "StartShape": 1,
            "StartColor": 12,
            "StartRotation": 0,
            "Fog": True,
        },
    ),
]
BACKGROUND_COLOR = 3
PADDING_COLOR = 3

# Named constants of the 16 ARC palette colors
TRANSPARENT   = -1
WHITE         =  0  # #FFFFFF
OFF_WHITE     =  1  # #CCCCCC
LIGHT_GRAY    =  2  # #999999
GRAY          =  3  # #666666
DARK_GRAY     =  4  # #333333
BLACK         =  5  # #000000
MAGENTA       =  6  # #E53AA3
PINK          =  7  # #FF7BCC
RED           =  8  # #F93C31
BLUE          =  9  # #1E93FF
LIGHT_BLUE    = 10  # #88D8F1
YELLOW        = 11  # #FFDC00
ORANGE        = 12  # #FF851B
MAROON        = 13  # #921231
GREEN         = 14  # #4FCC30
PURPLE        = 15  # #A356D6

# Obfuscated color names of the game mapped to the palette constants
ubupgomgin = TRANSPARENT
epeqflmtfc = WHITE
dqifgqaxrg = OFF_WHITE
oazrnhzatr = LIGHT_GRAY
iisukudgvu = GRAY
kacnekcwsp = DARK_GRAY
avbdwkmqcy = BLACK
ijbilzmvdl = MAGENTA
yffnqoouus = PINK
tqogkgimes = RED
jninpsotet = BLUE
vgcsccvckt = LIGHT_BLUE
dhxmtlewyv = YELLOW
epqvqkpffo = ORANGE
qqkmepheqb = MAROON
bejggpjowv = GREEN
eqvdisyxbr = PURPLE

# Game constants
zoghkczvvt = 5  # frames the goal highlight is shown
xvzyzqolqz = 5  # frames the miss flash is shown

# Color palette (index -> color info)
COLOR_PALETTE: dict[int, dict] = {
    -1: {"name": "TRANSPARENT", "hex": None,      "label": "Transparent"},
     0: {"name": "WHITE",       "hex": "#FFFFFF",  "label": "White"},
     1: {"name": "OFF_WHITE",   "hex": "#CCCCCC",  "label": "Off White"},
     2: {"name": "LIGHT_GRAY",  "hex": "#999999",  "label": "Light Gray"},
     3: {"name": "GRAY",        "hex": "#666666",  "label": "Gray"},
     4: {"name": "DARK_GRAY",   "hex": "#333333",  "label": "Dark Gray"},
     5: {"name": "BLACK",       "hex": "#000000",  "label": "Black"},
     6: {"name": "MAGENTA",     "hex": "#E53AA3",  "label": "Magenta"},
     7: {"name": "PINK",        "hex": "#FF7BCC",  "label": "Pink"},
     8: {"name": "RED",         "hex": "#F93C31",  "label": "Red"},
     9: {"name": "BLUE",        "hex": "#1E93FF",  "label": "Blue"},
    10: {"name": "LIGHT_BLUE",  "hex": "#88D8F1",  "label": "Light Blue"},
    11: {"name": "YELLOW",      "hex": "#FFDC00",  "label": "Yellow"},
    12: {"name": "ORANGE",      "hex": "#FF851B",  "label": "Orange"},
    13: {"name": "MAROON",      "hex": "#921231",  "label": "Maroon"},
    14: {"name": "GREEN",       "hex": "#4FCC30",  "label": "Green"},
    15: {"name": "PURPLE",      "hex": "#A356D6",  "label": "Purple"},
}

# Sprite tag -> display name
TAG_DISPLAY_NAMES: dict[str, str] = {
    "player":                "Player",
    "wall_tile":             "Wall Tile",
    "lock_slot":             "Lock Slot",
    "lock_key_display":      "Lock Key Display",
    "lock_frame":            "Lock Frame",
    "lock_highlight":        "Lock Highlight",
    "lock_frame_hideable":   "Lock Frame (Hideable)",
    "goal_highlight_frame":  "Goal Highlight Frame",
    "goal_highlight_border": "Goal Highlight Border",
    "hud_piece":             "HUD Piece",
    "shape_changer":         "Shape Changer",
    "color_changer":         "Color Changer",
    "rotation_changer":      "Rotation Changer",
    "step_refill":           "Step Refill",
    "pusher":                "Pusher",
    "rail_region":           "Rail Region",
    "hideable":              "Hideable",
}

# Names used in the action log
_SHAPE_NAMES    = ["z", "t", "u", "l", "s", "j"]   # same order as ijessuuig
_COLOR_NAMES    = ["orange", "blue", "green", "red"]  # same order as tnkekoeuk

# Sprites without [appear]/[disappear] lines
# - highlight effects: _check_goal_highlight() writes [bright] lines for them
# - lock parts: a lock is unlocked only while the player covers the 5x5 slot, so the
#   removal of lock_slot (5x5) and lock_key_display (3x3, inside the slot) is not
#   visible. lock_frame (not hideable, 7x7) stays visible after unlocking.
#   lock_frame_hideable is not listed: its outer 1px ring around the player is visible,
#   so its removal is logged as "The goal disappears".
_APPEAR_SUPPRESS = {
    "lock_highlight", "goal_highlight_frame", "goal_highlight_border",  # [bright] lines
    "lock_slot", "lock_key_display", "lock_frame",                      # covered or unchanged
}

# Role names used in descriptions
# Descriptions use visible role names instead of sprite names (pusher_right, hud_piece, ...).
# The target and sname fields keep the sprite names. Several sprites of the same role
# (e.g. pushers) are told apart by their coordinates.
# The anonymized part always uses "Object" and does not use this table.
_DESC_ROLE_EN = {
    "player":                "The player",
    # hud_piece is drawn in the same bottom-left corner as goal_highlight_frame / _border
    # and looks like one marker, so all three are called "the marker" and are told
    # apart by their display coordinates (hud_piece=(3,55) 6x6, goal_highlight_*=(1,53) 10x10).
    "hud_piece":             "The marker",
    "shape_changer":         "The shape changer",
    "color_changer":         "The color changer",
    "rotation_changer":      "The rotation changer",
    "step_refill":           "The step refill",
    "pusher_left":           "The pusher",
    "pusher_right":          "The pusher",
    "pusher_top":            "The pusher",
    "pusher_bottom":         "The pusher",
    "lock_slot":             "The goal",
    "lock_key_display":      "The goal",
    "lock_frame":            "The goal",
    "lock_frame_hideable":   "The goal",
    "lock_highlight":        "The goal",
    "goal_highlight_frame":  "The marker",
    "goal_highlight_border": "The marker",
    "flash_dot":             "The flash",
}


def _role_en(name: str) -> str:
    """Role name of a sprite for descriptions; other names are returned unchanged."""
    return _DESC_ROLE_EN.get(name, name)

# Helpers that build the game knowledge

def _pixel_list_to_mask(pixels: list) -> list:
    """0/1 mask of a pixel list (-1 -> 0, other values -> 1)."""
    if pixels and isinstance(pixels[0], list):
        return [[0 if v == -1 else 1 for v in row] for row in pixels]
    return [0 if v == -1 else 1 for v in pixels]


def _build_sprite_knowledge(spr: Sprite) -> dict:
    """Sprite as a dict for GAME_KNOWLEDGE."""
    pix = spr.pixels.tolist()
    tags = list(spr._tags) if spr._tags else []
    return {
        "pixels":      pix,
        "mask_pixels": _pixel_list_to_mask(pix),
        "width":       int(spr.width),
        "height":      int(spr.height),
        "tags":        tags,
        "layer":       int(getattr(spr, "_layer", 0)),
    }


def _build_level_knowledge(level_index: int, level) -> dict:
    """Level as a dict for GAME_KNOWLEDGE."""
    step_count: int | None = None
    try:
        step_count = level.get_data("StepCounter")
    except Exception:
        pass

    grid = getattr(level, "grid_size", (21, 21)) or (21, 21)

    level_sprites_info: list[dict] = []
    target_dot_positions: list[dict] = []

    for spr in getattr(level, "_sprites", []) or []:
        tags = list(spr._tags) if spr._tags else []
        if "target_dot" in tags:
            target_dot_positions.append({"x": spr.x, "y": spr.y})
        else:
            level_sprites_info.append({
                "name":       spr.name,
                "x":          spr.x,
                "y":          spr.y,
                "width":      int(spr.width),
                "height":     int(spr.height),
                "tags":       tags,
                "is_fixed":   "wall_tile" in tags,
                "is_movable": "wall_tile" not in tags and (
                    "player" in tags or "pusher" in tags
                ),
            })

    _analyses: list[dict] = [
        {
            "gimmicks":     ["Shape/color/rotation changers on rails", "Single lock"],
            "subgoals":     ["Navigate to shape/color/rotation changers to match the lock", "Reach the lock slot with matching attributes"],
            "goal_flow":    "Change piece attributes via changers along the path, then step onto the lock slot with matching shape/color/rotation.",
            "difficulty":   "easy",
        },
        {
            "gimmicks":     ["Multiple step-refill pickups", "Fog of war", "Single lock"],
            "subgoals":     ["Collect step refills to avoid running out", "Find the lock in the fog", "Match attributes and step onto lock"],
            "goal_flow":    "Navigate through fog, collecting step refills, and reach the lock with correct attributes.",
            "difficulty":   "medium",
        },
        {
            "gimmicks":     ["Wall variants (open sides)", "Rail walkers moving changers", "Multiple step-refill pickups", "Single lock"],
            "subgoals":     ["Time movement with rail walkers", "Collect step refills", "Match attributes at the lock"],
            "goal_flow":    "Navigate a complex maze with moving changers, collect refills, match attributes, and unlock.",
            "difficulty":   "medium",
        },
        {
            "gimmicks":     ["Pushers", "Wall variants", "Multiple locks", "Multiple step-refill pickups"],
            "subgoals":     ["Navigate past pushers", "Match attributes for each lock", "Unlock all locks"],
            "goal_flow":    "Deal with pushers, navigate the maze, and unlock multiple locks with correct attributes.",
            "difficulty":   "hard",
        },
        {
            "gimmicks":     ["Rail walkers", "Pushers", "Multiple step-refill pickups", "Single lock"],
            "subgoals":     ["Navigate past pushers", "Time with rail walkers", "Match attributes at the lock"],
            "goal_flow":    "Navigate maze with pushers and moving changers on rails, collect refills and unlock.",
            "difficulty":   "hard",
        },
        {
            "gimmicks":     ["Two locks with different requirements", "Multiple rail walkers", "Pushers", "Multiple step-refill pickups"],
            "subgoals":     ["Match attributes for the first lock", "Change attributes and match the second lock", "Unlock both locks"],
            "goal_flow":    "Navigate a complex maze with two locks requiring different shape/color/rotation combos, using multiple rail-based changers.",
            "difficulty":   "very_hard",
        },
        {
            "gimmicks":     ["Fog of war", "Rail walkers", "Pushers", "Multiple step-refill pickups", "Single lock"],
            "subgoals":     ["Navigate fog with limited visibility", "Collect many refills to sustain steps", "Match attributes at the lock"],
            "goal_flow":    "Navigate through dense fog, collecting 6 refills while dealing with pushers and rail walkers, then unlock.",
            "difficulty":   "very_hard",
        },
    ]

    analysis = _analyses[level_index] if level_index < len(_analyses) else {}

    return {
        "level_index":          level_index + 1,
        "grid_size":            list(grid),
        "step_counter":         step_count,
        "target_dot_count":     len(target_dot_positions),
        "target_dot_positions": target_dot_positions,
        "sprites":              level_sprites_info,
        **analysis,
    }


# GAME_KNOWLEDGE: description of the game kept in the game source; not sent to the agents or the judges.
GAME_KNOWLEDGE: dict = {

    # color index -> {name, hex, label}
    "color_palette": {str(k): v for k, v in COLOR_PALETTE.items()},

    # tag -> display name
    "tag_display_names": TAG_DISPLAY_NAMES,

    # sprite definitions (pixels: color values, mask_pixels: 0/1 mask)
    "sprites": {
        name: _build_sprite_knowledge(spr)
        for name, spr in sprites.items()
    },

    # knowledge of the whole game
    "global_knowledge": {
        "game_id":          "ls20",
        "title":            "LS20",
        "description":      "Navigate a piece through a maze, matching its shape/color/rotation to unlock locks.",
        "default_grid_size": [64, 64],
        "num_levels":        len(levels),

        "goal":             "Unlock all locks by stepping onto lock slots with matching piece attributes (shape, color, rotation).",
        "win_condition":    "All lock_slot sprites are removed (all lvrnuajbl flags are True), triggering next_level().",
        "lose_condition":   "Step counter reaches 0 three times (lives=0), triggering lose().",

        "actions": {
            "ACTION1": {
                "key":             "Up Arrow",
                "effect":          "Move player piece up by one tile (5px)",
                "restrictions":    "Blocked by wall tiles",
                "step_cost":       1,
            },
            "ACTION2": {
                "key":             "Down Arrow",
                "effect":          "Move player piece down by one tile (5px)",
                "restrictions":    "Blocked by wall tiles",
                "step_cost":       1,
            },
            "ACTION3": {
                "key":             "Left Arrow",
                "effect":          "Move player piece left by one tile (5px)",
                "restrictions":    "Blocked by wall tiles",
                "step_cost":       1,
            },
            "ACTION4": {
                "key":             "Right Arrow",
                "effect":          "Move player piece right by one tile (5px)",
                "restrictions":    "Blocked by wall tiles",
                "step_cost":       1,
            },
        },

        "sprite_roles": {
            "player":                "The navigable puzzle piece with shape/color/rotation attributes",
            "wall_tile":             "Impassable wall tiles forming the maze",
            "lock_slot":             "Target location where the player must step with matching attributes to unlock",
            "lock_key_display":      "Shows the required shape for the lock",
            "lock_frame":            "Visual frame around the lock slot",
            "lock_highlight":        "Highlight shown when piece attributes match the lock",
            "shape_changer":         "Cycles the piece shape when stepped on; moves on rails",
            "color_changer":         "Cycles the piece color when stepped on; moves on rails",
            "rotation_changer":      "Cycles the piece rotation when stepped on; moves on rails",
            "step_refill":           "Refills step counter to maximum when picked up",
            "pusher":                "Pushes the player when colliding; animates back and forth",
            "rail_region":           "Bounding region for rail walker movement",
        },

        "mechanics": {
            "movement":        "Player moves on a 5px grid (tile-based). Movement is blocked by wall_tile and unmatched lock_slot sprites.",
            "attribute_system": "The piece has 3 attributes: shape (6 types), color (4 types: orange/blue/green/red), rotation (0/90/180/270). Changers cycle each attribute.",
            "lock_mechanism":  "Stepping onto a lock_slot with matching shape+color+rotation unlocks it. All locks must be unlocked to clear the level.",
            "step_counter":    "Each move consumes steps (default 2 per move). When steps reach 0, the player loses a life and resets to start position.",
            "fog_of_war":      "Some levels have fog that limits visibility to a 20px radius around the player.",
            "rail_walkers":    "Shape/color/rotation changers can move along rails each step. They follow paths defined by rail_region sprites.",
            "pushers":         "Pusher sprites push the player along their direction when collided with, animating the push and return.",
        },
    },

    # knowledge per level
    "levels": [
        _build_level_knowledge(i, lv)
        for i, lv in enumerate(levels)
    ],
}


class StepCounterUI(RenderableUserDisplay):
    """Step counter UI. Draws the remaining steps and the lives on the HUD.

    Attributes:
        osgviligwp: maximum number of steps (max_steps)
        current_steps: remaining steps
        efipnixsvl: steps used per move (decrement)
    """

    bfdcztirdu: List[Tuple[int, int]]

    @property
    def max_steps(self) -> int:
        """Maximum number of steps."""
        return self.osgviligwp

    def __init__(self, vjhajnbdzr: "Ls20", osgviligwp: int):
        self.vjhajnbdzr = vjhajnbdzr
        self.osgviligwp = osgviligwp
        self.current_steps = osgviligwp
        self.efipnixsvl = 1

    def set_steps(self, kapizhweba: int) -> None:
        """Set the remaining steps (clamped to 0..max_steps)."""
        self.current_steps = max(0, min(kapizhweba, self.osgviligwp))

    def set_decrement(self, efipnixsvl: int) -> None:
        """Set the steps used per move."""
        self.efipnixsvl = efipnixsvl

    def tick_step(self) -> bool:
        """Use the steps of one move. Returns True while steps remain."""
        if self.current_steps >= 0:
            self.current_steps -= self.efipnixsvl
        return self.current_steps >= 0

    def reset_steps(self) -> None:
        """Reset the remaining steps to the maximum."""
        self.current_steps = self.osgviligwp

    def render_interface(self, frame: np.ndarray) -> np.ndarray:
        if self.osgviligwp == 0 or self.vjhajnbdzr.ebfuxzbvn:
            return frame
        yydgfgfvvh = 1.5
        if self.vjhajnbdzr.oeuabekjf:
            for i in range(64):
                for fbklvtfnjh in range(64):
                    if (
                        math.dist(
                            (i, fbklvtfnjh),
                            (
                                self.vjhajnbdzr.gudziatsk.y + yydgfgfvvh,
                                self.vjhajnbdzr.gudziatsk.x + yydgfgfvvh,
                            ),
                        )
                        > 20.0
                    ):
                        frame[i, fbklvtfnjh] = avbdwkmqcy
            if self.vjhajnbdzr.htkmubhry and self.vjhajnbdzr.htkmubhry.is_visible:
                sprite = self.vjhajnbdzr.htkmubhry.render()
                wmdkkxqkw = 3
                toxqhfsju = 55
                for i in range(self.vjhajnbdzr.htkmubhry.height):
                    for rejdvlfhdv in range(self.vjhajnbdzr.htkmubhry.width):
                        if sprite[i][rejdvlfhdv] != -1:
                            frame[toxqhfsju + i, wmdkkxqkw + rejdvlfhdv] = sprite[i][rejdvlfhdv]
        for i in range(self.osgviligwp):
            wmdkkxqkw = 13 + i
            toxqhfsju = 61
            frame[toxqhfsju : toxqhfsju + 2, wmdkkxqkw] = dhxmtlewyv if self.osgviligwp - i - 1 < self.current_steps else iisukudgvu
        for bsyrmrqsrq in range(3):
            wmdkkxqkw = 56 + 3 * bsyrmrqsrq
            toxqhfsju = 61
            for x in range(2):
                frame[toxqhfsju : toxqhfsju + 2, wmdkkxqkw + x] = tqogkgimes if self.vjhajnbdzr.aqygnziho > bsyrmrqsrq else iisukudgvu
        return frame


class AnimationBase:
    """Base class of animations. is_animating() tells whether one is running."""

    def is_animating(self) -> bool:
        return False


class PusherAnimation(AnimationBase):
    """Pusher animation. On contact the pusher pushes the player toward the wall and returns."""
    qeekhxkoad = 8
    boafatmkhi = 6

    def __init__(self, sprite: Sprite, fjzuynaokm: Set[Tuple[int, int]]) -> None:
        self.fjzuynaokm = fjzuynaokm
        self.sprite = sprite
        self.sprite.set_blocking(BlockingMode.BOUNDING_BOX)
        self.width = self.sprite.width
        self.height = self.sprite.height
        self.start_x = self.sprite.x
        self.start_y = self.sprite.y
        self.dx = 0
        self.dy = 0
        if sprite.name.endswith("_top") or sprite.name.endswith("_t"):
            self.dy = -1
        elif sprite.name.endswith("_bottom") or sprite.name.endswith("_b"):
            self.dy = 1
        elif sprite.name.endswith("_right") or sprite.name.endswith("_r"):
            self.dx = 1
        elif sprite.name.endswith("_left") or sprite.name.endswith("_l"):
            self.dx = -1
        self.target_x = self.sprite.x
        self.target_y = self.sprite.y
        self.is_pushing = False
        self.aqxtoxeino: Optional[Sprite] = None
        self._anim_elapsed = 0
        self._anim_duration = 1
        self._anim_from_x = float(self.sprite.x)
        self._anim_from_y = float(self.sprite.y)
        self._anim_to_x = float(self.sprite.x)
        self._anim_to_y = float(self.sprite.y)
        self._carry_x = 0.0
        self._carry_y = 0.0

    def _calc_push_distance(self, aqxtoxeino: Sprite) -> int:
        wall_cx, wall_cy = (self.sprite.x + 1 * self.dx, self.sprite.y + 1 * self.dy)
        xwjnqmqiaz = None
        for acdeadlbzx in range(1, 12):
            nskortmtde = wall_cx + self.dx * self.width * acdeadlbzx
            wsotwbexvh = wall_cy + self.dy * self.height * acdeadlbzx
            if (nskortmtde, wsotwbexvh) in self.fjzuynaokm:
                xwjnqmqiaz = acdeadlbzx
                break
        if xwjnqmqiaz is None:
            return 0
        return max(0, xwjnqmqiaz - 1)

    def _ease_cubic(self, dxegqdlzda: float) -> float:
        if dxegqdlzda < 0.5:
            return 4 * dxegqdlzda * dxegqdlzda * dxegqdlzda
        return 1 - (-2 * dxegqdlzda + 2) ** 3 / 2

    def _start_animation(self, dutvzjyvok: int, xxnitqxuds: int, ilzothrych: int) -> None:
        self._anim_elapsed = 0
        self._anim_duration = max(1, int(ilzothrych))
        self._anim_from_x = float(self.sprite.x)
        self._anim_from_y = float(self.sprite.y)
        self._anim_to_x = float(dutvzjyvok)
        self._anim_to_y = float(xxnitqxuds)
        self._carry_x = 0.0
        self._carry_y = 0.0

    def _tick_animation(self, srkcilioyp: bool) -> bool:
        if self._anim_elapsed >= self._anim_duration:
            dx = int(round(self._anim_to_x - self.sprite.x))
            dy = int(round(self._anim_to_y - self.sprite.y))
            if dx or dy:
                self.sprite.move(dx, dy)
                if srkcilioyp and self.aqxtoxeino is not None:
                    self.aqxtoxeino.move(dx, dy)
            return False
        self._anim_elapsed += 1
        dxegqdlzda = self._anim_elapsed / self._anim_duration
        hpaysqkbgh = self._ease_cubic(dxegqdlzda)
        enzdcdjnzt = self._anim_from_x + (self._anim_to_x - self._anim_from_x) * hpaysqkbgh
        kyaecjvpph = self._anim_from_y + (self._anim_to_y - self._anim_from_y) * hpaysqkbgh
        kdsuujxuag = enzdcdjnzt - float(self.sprite.x) + self._carry_x
        sihdbliheu = kyaecjvpph - float(self.sprite.y) + self._carry_y
        vzkxmdfnba = int(kdsuujxuag)
        acjrijfisx = int(sihdbliheu)
        self._carry_x = kdsuujxuag - vzkxmdfnba
        self._carry_y = sihdbliheu - acjrijfisx
        if vzkxmdfnba or acjrijfisx:
            self.sprite.move(vzkxmdfnba, acjrijfisx)
            if srkcilioyp and self.aqxtoxeino is not None:
                self.aqxtoxeino.move(vzkxmdfnba, acjrijfisx)
        return True

    def _try_push(self, aqxtoxeino: Sprite) -> bool:
        if not self.sprite.collides_with(aqxtoxeino):
            return False
        gguyvrkohc = self._calc_push_distance(aqxtoxeino)
        if gguyvrkohc <= 0:
            return False
        self.aqxtoxeino = aqxtoxeino
        self.is_pushing = True
        self.target_x = self.start_x + self.dx * self.width * gguyvrkohc
        self.target_y = self.start_y + self.dy * self.height * gguyvrkohc
        self._start_animation(self.target_x, self.target_y, self.qeekhxkoad)
        return True

    def is_animating(self) -> bool:
        if self.is_pushing:
            if self._tick_animation(srkcilioyp=True):
                return True
            self.target_x = self.start_x
            self.target_y = self.start_y
            self.is_pushing = False
            self._start_animation(self.target_x, self.target_y, self.boafatmkhi)
            return True
        return self._tick_animation(srkcilioyp=False)


class RailWalker:
    """Rail walker. Moves a sprite one cell per step inside a rail region.

    Moves the shape/color/rotation changers along the rails. Each step it tries the
    current direction, then left, right and back, and takes the first free one.
    """

    def __init__(self, oypxsalqjo: Sprite, sprite: Sprite, pawjyrnadt: int = 5) -> None:
        self.bfdcztirdu = oypxsalqjo
        self._sprite = sprite
        self._cell = pawjyrnadt
        self._start_x = sprite.x
        self._start_y = sprite.y
        self._dir = 0
        self._undo_x: Optional[int] = None
        self._undo_y: Optional[int] = None
        self._undo_dir: Optional[int] = None

    def reset(self) -> None:
        self._dir = 0
        self._sprite.set_position(self._start_x, self._start_y)
        self._undo_x = None
        self._undo_y = None
        self._undo_dir = None

    def reverse_direction(self) -> None:
        self._dir = (self._dir + 2) % 4

    def _find_next_direction(self) -> Tuple[int, int]:
        if not self.bfdcztirdu:
            return (0, 0)
        msmljuaejl = (
            self._dir,
            (self._dir - 1) % 4,
            (self._dir + 1) % 4,
            (self._dir + 2) % 4,
        )
        for acdeadlbzx in msmljuaejl:
            dx, dy = self._dir_to_delta(acdeadlbzx)
            rbaqncskoi = self._sprite.x + dx * self._cell
            uodlwwyprt = self._sprite.y + dy * self._cell
            if self._is_valid_pos(rbaqncskoi, uodlwwyprt):
                self._dir = acdeadlbzx
                return (dx, dy)
        return (0, 0)

    def step(self) -> bool:
        folqexnjmf = self._sprite.x
        yxlpsejtoh = self._sprite.y
        wsdeleuewc = self._dir
        dx, dy = self._find_next_direction()
        if dx == 0 and dy == 0:
            self._undo_x = None
            self._undo_y = None
            self._undo_dir = None
            return False
        self._undo_x = folqexnjmf
        self._undo_y = yxlpsejtoh
        self._undo_dir = wsdeleuewc
        self._sprite.set_position(folqexnjmf + dx * self._cell, yxlpsejtoh + dy * self._cell)
        return True

    def undo_step(self) -> bool:
        if self._undo_x is None or self._undo_y is None or self._undo_dir is None:
            return False
        self._sprite.set_position(self._undo_x, self._undo_y)
        self._dir = self._undo_dir
        self._undo_x = None
        self._undo_y = None
        self._undo_dir = None
        return True

    def _is_valid_pos(self, x: int, y: int) -> bool:
        if not self.bfdcztirdu:
            return False
        return self._is_in_bounds(x, y) and self._get_pixel_at(x, y) >= 0

    def _is_in_bounds(self, x: int, y: int) -> bool:
        return x >= self.bfdcztirdu.x and y >= self.bfdcztirdu.y and (x < self.bfdcztirdu.x + self.bfdcztirdu.width) and (y < self.bfdcztirdu.y + self.bfdcztirdu.height)

    def _get_pixel_at(self, x: int, y: int) -> int:
        akcoyirktv = x - self.bfdcztirdu.x
        cgpwxobidt = y - self.bfdcztirdu.y
        if akcoyirktv < 0 or akcoyirktv >= self.bfdcztirdu.width or cgpwxobidt < 0 or (cgpwxobidt >= self.bfdcztirdu.height):
            return -1
        return int(self.bfdcztirdu.pixels[cgpwxobidt, akcoyirktv])

    def _dir_to_delta(self, acdeadlbzx: int) -> Tuple[int, int]:
        if acdeadlbzx == 0:
            return (0, 1)
        if acdeadlbzx == 1:
            return (1, 0)
        if acdeadlbzx == 2:
            return (0, -1)
        return (-1, 0)


class Ls20(ARCBaseGame):
    """LS20 -- Lock & Shape puzzle game.

    The player moves through a maze while changing the shape, color and rotation of
    the piece, and unlocks every lock slot by stepping onto it with matching attributes.
    """

    @property
    def lives(self) -> int:
        """Number of lives (alias of aqygnziho)."""
        return self.aqygnziho

    @lives.setter
    def lives(self, value: int) -> None:
        self.aqygnziho = value

    @property
    def rail_walkers(self) -> list:
        """List of rail walkers (alias of wsoslqeku)."""
        return self.wsoslqeku

    @property
    def goal_highlight_frame(self):
        """Goal highlight border sprite (alias of tsynhckng)."""
        return self.tsynhckng

    def __init__(self) -> None:
        shumwqpzsq = levels[0].get_data("StepCounter") if levels else 0
        osgviligwp = shumwqpzsq if shumwqpzsq else 0
        self._step_counter_ui = StepCounterUI(self, osgviligwp)
        self.ijessuuig = []
        self.tnkekoeuk = [epqvqkpffo, jninpsotet, bejggpjowv, tqogkgimes]
        self.dhksvilbb = [0, 90, 180, 270]
        self.ijessuuig.append(sprites["shape_z"])
        self.ijessuuig.append(sprites["shape_t_down"])
        self.ijessuuig.append(sprites["shape_u"])
        self.ijessuuig.append(sprites["shape_l"])
        self.ijessuuig.append(sprites["shape_s"])
        self.ijessuuig.append(sprites["shape_j"])
        self.oeuabekjf = False

        # Action log buffers and event flags are held by ActionLogState.
        # self.action_log.append() / self.action_log = [] go to _log_state._step_log
        # through the properties below.
        self._log_state = ActionLogState(aggregator=default_aggregator, post_process=self._compose_summary)
        self._frame_sprite_log:       list[list[dict]] = []
        self._frame_nonsprite_log:    list[list[dict]] = []
        # A life loss during the miss flash (HUD not drawn) is held until the last flash
        # frame, where the change of the life squares becomes visible.
        self._pending_life_change: tuple[int, int] | None = None

        xngzmcbxu = Camera(
            width=16,
            height=16,
            background=BACKGROUND_COLOR,
            letter_box=PADDING_COLOR,
            interfaces=[self._step_counter_ui],
        )
        super().__init__(game_id="ls20", levels=levels, camera=xngzmcbxu, available_actions=[1, 2, 3, 4])
        self._configure_level_settings()

    def _to_display_xy(self, x: int, y: int) -> tuple[int, int]:
        """Grid coordinates -> 64x64 display coordinates (same integer division as the camera).

        All positions and description coordinates in the action log are display
        coordinates computed by this function.
        """
        cam = self.camera
        arc_scale = min(64 // cam.width, 64 // cam.height)
        x_off = (64 - cam.width  * arc_scale) // 2
        y_off = (64 - cam.height * arc_scale) // 2
        return (x - cam.x) * arc_scale + x_off, (y - cam.y) * arc_scale + y_off


    def _to_display_bbox(self, spr) -> tuple[int, int, int, int]:
        """Bounding box of a sprite in 64x64 display coordinates: (dx, dy, dw, dh).
        Used for the position and bbox parameters of the action log.
        """
        cam = self.camera
        arc_scale = min(64 // cam.width, 64 // cam.height)
        x_off = (64 - cam.width  * arc_scale) // 2
        y_off = (64 - cam.height * arc_scale) // 2
        dx = (spr.x - cam.x) * arc_scale + x_off
        dy = (spr.y - cam.y) * arc_scale + y_off
        dw = spr.width  * arc_scale
        dh = spr.height * arc_scale
        # A pusher draws only one edge of its 5x5 collision area; the bbox is that of
        # the visible bar, not of the transparent padding.
        if "pusher" in (spr.tags or []):
            pixels = np.asarray(spr.pixels)
            visible = np.argwhere(pixels >= 0)
            if visible.size:
                top, left = visible.min(axis=0)
                bottom, right = visible.max(axis=0)
                dx += int(left) * arc_scale
                dy += int(top) * arc_scale
                dw = (int(right) - int(left) + 1) * arc_scale
                dh = (int(bottom) - int(top) + 1) * arc_scale
        return dx, dy, dw, dh

    def _is_visible_through_fog(self, spr) -> bool:
        """Whether any visible pixel of the sprite is inside the fog mask."""
        if not self.oeuabekjf:
            return True
        pixels = np.asarray(spr.pixels)
        for row, col in np.argwhere(pixels >= 0):
            if math.dist(
                (spr.y + int(row), spr.x + int(col)),
                (self.gudziatsk.y + 1.5, self.gudziatsk.x + 1.5),
            ) <= 20.0:
                return True
        return False

    def _rect_visible_through_fog(self, gx: int, gy: int, w: int, h: int) -> bool:
        """Whether any pixel of a grid rectangle is inside the fog mask (rectangle version of _is_visible_through_fog)."""
        if not self.oeuabekjf:
            return True
        for row in range(h):
            for col in range(w):
                if math.dist(
                    (gy + row, gx + col),
                    (self.gudziatsk.y + 1.5, self.gudziatsk.x + 1.5),
                ) <= 20.0:
                    return True
        return False

    def _player_covers_rect(self, gx: int, gy: int, w: int, h: int) -> bool:
        """Whether the player (5x5, opaque, upper layer) fully covers a grid rectangle.

        A step_refill (3x3, layer=-1) sits 1px inside its tile, so a player on that tile
        covers it completely. If the player is not on the tile (e.g. blocked by a wall)
        this returns False and a normal [disappear] line is written.
        """
        p = self.gudziatsk
        if p is None or not p.is_visible:
            return False
        return (p.x <= gx and p.y <= gy
                and gx + w <= p.x + p.width
                and gy + h <= p.y + p.height)

    def _configure_level_settings(self) -> None:
        """Read the step counter settings from the level data."""
        hgkhqetaxy = self.current_level.get_data("StepsDecrement")
        efipnixsvl = 2 if hgkhqetaxy is None else hgkhqetaxy
        self._step_counter_ui.set_decrement(efipnixsvl)
        rnaomksehd = self.current_level.get_data("StepCounter")
        if rnaomksehd:
            self._step_counter_ui.osgviligwp = rnaomksehd
            self._step_counter_ui.reset_steps()

    def on_set_level(self, level: Level) -> None:
        """Level setup: sprites, locks and rail walkers."""
        self._levels[self._current_level_index] = self._clean_levels[self._current_level_index].clone()
        self.gudziatsk = self.current_level.get_sprites_by_tag("player")[0]
        self.gudziatsk.set_blocking(BlockingMode.BOUNDING_BOX)
        self.gisrhqpee = self.gudziatsk.width
        self.tbwnoxqgc = self.gudziatsk.height
        self.htkmubhry = self.current_level.get_sprites_by_tag("hud_piece")[0]
        self.htkmubhry_2 = self.current_level.get_sprites_by_tag("goal_highlight_frame")[0]
        self.tsynhckng = self.current_level.get_sprites_by_tag("goal_highlight_border")[0]
        self.srgbthxut = self.current_level.get_sprites_by_tag("lock_key_display")
        self.plrpelhym = self.current_level.get_sprites_by_tag("lock_slot")
        self.lvrnuajbl = [False] * len(self.srgbthxut)
        self.fwckfzsyc = 0
        self.hiaauhahz = 0
        self.cklxociuu = 0
        self._pending_life_change = None  # drop a held life change on level setup
        self._configure_level_settings()
        ezhluetmc = self.current_level.grid_size
        if ezhluetmc is not None:
            self.drtdqwdbc = ezhluetmc[0]
            self.qlgmdayuo = ezhluetmc[1]
        self.ehwheiwsk = []
        self.yjdexjsoa = []
        self.oeuabekjf = self.current_level.get_data("Fog")
        self.ldxlnycps = self.current_level.get_data("LockShape")
        if isinstance(self.ldxlnycps, int):
            self.ldxlnycps = [self.ldxlnycps]
        ldgzgjdsrf = self.current_level.get_data("GoalRotation")
        if isinstance(ldgzgjdsrf, int):
            ldgzgjdsrf = [ldgzgjdsrf]
        lbgtuaplev = self.current_level.get_data("GoalColor")
        if isinstance(lbgtuaplev, int):
            lbgtuaplev = [lbgtuaplev]
        for dinyecvyq in range(len(self.plrpelhym)):
            self.ehwheiwsk.append(self.dhksvilbb.index(ldgzgjdsrf[dinyecvyq]))
            self.yjdexjsoa.append(self.tnkekoeuk.index(lbgtuaplev[dinyecvyq]))
            self.srgbthxut[dinyecvyq].pixels = self.ijessuuig[self.ldxlnycps[dinyecvyq]].pixels.copy()
            self.srgbthxut[dinyecvyq].color_remap(epeqflmtfc, self.tnkekoeuk[self.yjdexjsoa[dinyecvyq]])
            self.srgbthxut[dinyecvyq].set_rotation(self.dhksvilbb[self.ehwheiwsk[dinyecvyq]])
        self._reset_piece_to_start()
        self.aqdxgoyvu = sprites["flash_dot"].clone()
        self.current_level.add_sprite(self.aqdxgoyvu)
        self.aqdxgoyvu.set_visible(False)
        self.aqygnziho = 3
        self.ofoahudlo: List[Sprite] = []
        self.byotxmvkt: List[Sprite] = []
        self.alsxlhizr: List[Sprite] = []
        # step_refill sprites removed while fully covered by the player. When the player
        # leaves the rectangle, one line says that nothing is left there. Not kept across levels.
        self._hidden_refills: dict = {}
        self.ebfuxzbvn = 0
        self.akoadfsur = 0
        self.ltwrkifkx = self.gudziatsk.x
        self.zyoimjaei = self.gudziatsk.y
        self.wsoslqeku: List[RailWalker] = []
        _walker_sprite_ids: set = set()  # a sprite gets at most one rail walker
        for uedjpektbg in self.current_level.get_sprites_by_tag("rail_region"):
            for ocajwvfus in ("shape_changer", "color_changer", "rotation_changer"):
                for hasivfwip in self.current_level.get_sprites_by_tag(ocajwvfus):
                    if id(hasivfwip) not in _walker_sprite_ids and uedjpektbg.collides_with(hasivfwip, ignoreMode=True):
                        _walker_sprite_ids.add(id(hasivfwip))
                        self.wsoslqeku.append(RailWalker(uedjpektbg, hasivfwip))
        fjzuynaokm: Set[Tuple[int, int]] = set()
        for qoceexndvw in self.current_level.get_sprites_by_tag("wall_tile"):
            fjzuynaokm.add((qoceexndvw.x, qoceexndvw.y))
        for grbudvkafa in self.current_level.get_sprites_by_tag("lock_slot"):
            fjzuynaokm.add((grbudvkafa.x, grbudvkafa.y))
        self.hasivfwip: List[PusherAnimation] = []
        for ojwauijaoq in self.current_level.get_sprites_by_tag("pusher"):
            self.hasivfwip.append(PusherAnimation(ojwauijaoq, fjzuynaokm))
        self.euemavvxz: List[AnimationBase] = []

        # [layout] lines (initial placement of the level)
        # Always stored as an event; the wrapper removes them from the action log
        # unless the layout option is on.
        # Sprite roles: player / shape_changer / color_changer / rotation_changer /
        #   step_refill / lock_slot / goal_highlight / pusher.
        # The tag is the role name, except for roles in _ROLE_TAG_OVERRIDES
        # (goal_highlight -> goal_highlight_frame).
        _LAYOUT_ROLES = (
            "player",
            "shape_changer",
            "color_changer",
            "rotation_changer",
            "step_refill",
            "lock_slot",
            "goal_highlight",
            "pusher",
        )
        _ROLE_TAG_OVERRIDES = {
            "goal_highlight": "goal_highlight_frame",
        }
        _layout_rows: list[dict] = []
        for _role in _LAYOUT_ROLES:
            _tag = _ROLE_TAG_OVERRIDES.get(_role, _role)
            for _spr in self.current_level.get_sprites_by_tag(_tag):
                if not _spr.is_visible or not self._is_visible_through_fog(_spr):
                    continue
                _dx, _dy, _dw, _dh = self._to_display_bbox(_spr)
                _layout_rows.append({
                    "role":    _role,
                    "sname":   _spr.name,
                    "dx":      _dx,
                    "dy":      _dy,
                    "dw":      _dw,
                    "dh":      _dh,
                })

        # HUD elements (remaining_step / life)
        # These are not sprites; they are taken from get_nonsprite_status() by name.
        # (x, y, width, height) of each entry are already 64x64 display coordinates.
        # Each life square ("life_0" / "life_1" / "life_2") gets its own line.
        try:
            _ns_status = self.get_nonsprite_status() or []
        except Exception:
            _ns_status = []
        for _ns in _ns_status:
            _ns_name = _ns.get("name", "")
            if _ns_name == "steps":
                _role = "remaining_step"
            elif _ns_name.startswith("life_"):
                if int(_ns.get("value", 0)) <= 0:
                    continue
                _role = "life"
            else:
                continue
            _layout_rows.append({
                "role":    _role,
                "sname":   _ns_name,
                "dx":      int(_ns.get("x", 0)),
                "dy":      int(_ns.get("y", 0)),
                "dw":      int(_ns.get("width", 0)),
                "dh":      int(_ns.get("height", 0)),
            })

        if _layout_rows:
            self._set_event("initial_layout", _layout_rows)

    def _get_sprites_in_rect(self, zccgflmau: int, qoxqcbqfp: int, xzejejszi: int, eutrvdkbx: int) -> List[Sprite]:
        """Sprites inside a rectangle; used for the tile effects."""
        ehiovmywu = self.current_level._sprites
        return [xfemxgpuj for xfemxgpuj in ehiovmywu if xfemxgpuj.x >= zccgflmau and xfemxgpuj.x < zccgflmau + xzejejszi and (xfemxgpuj.y >= qoxqcbqfp) and (xfemxgpuj.y < qoxqcbqfp + eutrvdkbx)]

    def _process_tile_effects(self, juldcpkjse: int, ullicjtklz: int) -> Tuple[bool, bool]:
        ttiyzlpkgh = self._get_sprites_in_rect(juldcpkjse, ullicjtklz, self.gisrhqpee, self.tbwnoxqgc)
        bwdzgjttjp = False
        yubyobdoss = False
        for mvcsnkcqz in ttiyzlpkgh:
            if mvcsnkcqz.tags is None:
                break
            elif "wall_tile" in mvcsnkcqz.tags:
                bwdzgjttjp = True
                break
            elif "lock_slot" in mvcsnkcqz.tags:
                wyhfvzxukh = self.plrpelhym.index(mvcsnkcqz)
                if not self._is_lock_matched(wyhfvzxukh):
                    self.htkmubhry_2.color_remap(None, epeqflmtfc)
                    self.akoadfsur = zoghkczvvt
                    bwdzgjttjp = True
                    # The flashing sprite is goal_highlight_frame (htkmubhry_2), turned from
                    # black to white above; the lock slot itself does not change color.
                    # No line when the marker is fully hidden by the fog.
                    if self._is_visible_through_fog(self.htkmubhry_2):
                        _ldx, _ldy, _ldw, _ldh = self._to_display_bbox(self.htkmubhry_2)
                        self.action_log.append(f"[bright]:[{self.htkmubhry_2.name}]:[sname({self.htkmubhry_2.name});position({_ldx}_{_ldy});bbox({_ldw}_{_ldh});state(flash)]:The marker at ({_ldx},{_ldy}) flashes white.|The Object at ({_ldx},{_ldy}) flashes white.")
            elif "step_refill" in mvcsnkcqz.tags:
                yubyobdoss = True
                self._step_counter_ui.set_steps(self._step_counter_ui.osgviligwp)
                self.ofoahudlo.append(mvcsnkcqz)
                self.current_level.remove_sprite(mvcsnkcqz)
            elif "shape_changer" in mvcsnkcqz.tags:
                # The description says only that the shape changes; the shape labels are in
                # the shape(FROM)_(TO) parameter. The labels (z/l/s/j, ...) are internal names
                # unrelated to the drawn glyphs.
                old_shape = _SHAPE_NAMES[self.fwckfzsyc]
                self.fwckfzsyc = (self.fwckfzsyc + 1) % len(self.ijessuuig)
                new_shape = _SHAPE_NAMES[self.fwckfzsyc]
                self.htkmubhry.pixels = self.ijessuuig[self.fwckfzsyc].pixels.copy()
                self.htkmubhry.color_remap(epeqflmtfc, self.tnkekoeuk[self.hiaauhahz])
                _hdx, _hdy, _hdw, _hdh = self._to_display_bbox(self.htkmubhry)
                # Called "the marker" with its display coordinates, as in the other hud_piece lines.
                self.action_log.append(f"[change]:[hud_piece]:[sname({self.htkmubhry.name});position({_hdx}_{_hdy});bbox({_hdw}_{_hdh});shape({old_shape})_({new_shape})]:The marker at ({_hdx},{_hdy}) changes to a different shape.|The Object at ({_hdx},{_hdy}) changes to a different shape.")
                if self._check_goal_highlight():
                    self.akoadfsur = zoghkczvvt
            elif "color_changer" in mvcsnkcqz.tags:
                old_color    = _COLOR_NAMES[self.hiaauhahz]
                lwphyolnjb = (self.hiaauhahz + 1) % len(self.tnkekoeuk)
                self.htkmubhry.color_remap(self.tnkekoeuk[self.hiaauhahz], self.tnkekoeuk[lwphyolnjb])
                self.hiaauhahz = lwphyolnjb
                new_color    = _COLOR_NAMES[self.hiaauhahz]
                _hdx, _hdy, _hdw, _hdh = self._to_display_bbox(self.htkmubhry)
                self.action_log.append(f"[change]:[hud_piece]:[sname({self.htkmubhry.name});position({_hdx}_{_hdy});bbox({_hdw}_{_hdh});color({old_color})_({new_color})]:The color of the marker at ({_hdx},{_hdy}) changes from {old_color} to {new_color}.|The color of the Object at ({_hdx},{_hdy}) changes from {old_color} to {new_color}.")
                if self._check_goal_highlight():
                    self.akoadfsur = zoghkczvvt
            elif "rotation_changer" in mvcsnkcqz.tags:
                self.cklxociuu = (self.cklxociuu + 1) % 4
                self.htkmubhry.set_rotation(self.dhksvilbb[self.cklxociuu])
                # the rotation of hud_piece is detected by _append_frame_logs
                if self._check_goal_highlight():
                    self.akoadfsur = zoghkczvvt
        return (bwdzgjttjp, yubyobdoss)

    def step(self) -> None:
        """Main game step: read the action, update the state, check win and loss.

        Flow:
        1. While an animation runs, tick it and return
        2. While the miss flash or the goal highlight is shown, count down
        3. Read the direction key and step the rail walkers
        4. Apply the effects of the target tile (wall, changers, pickups, ...)
        5. Use steps and check the pushers
        6. Check the win (all locks unlocked)
        7. Reset when the steps run out
        """
        self.action_log    = []

        # Snapshot before the step (for change detection)
        # Keyed by id(spr) so that clones with the same name (e.g. two pusher_bottom)
        # are tracked separately.
        _before_sprites = {
            id(spr): {
                "name":     spr.name,
                "x":        spr.x,
                "y":        spr.y,
                "width":    spr.width,
                "height":   spr.height,
                "rotation": spr.rotation,
                "visible":  spr.is_visible,
                "fog_visible": self._is_visible_through_fog(spr),
                "display_bbox": self._to_display_bbox(spr),
            }
            for spr in self.current_level.get_sprites()
        }
        _before_lives = self.aqygnziho
        _before_steps = self._step_counter_ui.current_steps

        # Game logic
        if self.euemavvxz:
            for i in range(len(self.euemavvxz) - 1, -1, -1):
                kgppvertad = self.euemavvxz[i]
                if not kgppvertad.is_animating():
                    del self.euemavvxz[i]
            if not self.euemavvxz:
                self._process_tile_effects(self.gudziatsk.x, self.gudziatsk.y)
                self.complete_action()
            self._append_frame_logs(_before_sprites, _before_lives, _before_steps)
            return
        if self.ebfuxzbvn > 0:
            # Miss flash (ongoing and last frame): the whole screen is yellow, so
            # per-sprite appear/disappear/move/rotate lines are not written in any
            # flash frame; the [miss] line covers the action.
            self.ebfuxzbvn -= 1
            self._suppress_diff_this_step = True
            if self.ebfuxzbvn > 0:
                self._append_frame_logs(_before_sprites, _before_lives, _before_steps)
                return
            self.aqdxgoyvu.set_visible(False)
            self.htkmubhry.set_visible(True)
            self.complete_action()
            self._append_frame_logs(_before_sprites, _before_lives, _before_steps)
            return
        if self.akoadfsur > 0:
            self.akoadfsur -= 1
            if self.akoadfsur > 0:
                self._append_frame_logs(_before_sprites, _before_lives, _before_steps)
                return
            self.htkmubhry_2.color_remap(None, avbdwkmqcy)
            self.tsynhckng.set_visible(False)
            for pidqulszaw in self.current_level.get_sprites_by_tag("lock_highlight"):
                pidqulszaw.set_visible(False)
            self.complete_action()
            self._append_frame_logs(_before_sprites, _before_lives, _before_steps)
            return
        hnrvmfooc = 0
        feyjbrwyb = 0
        etvjlacrau = False
        if self.action.id == GameAction.ACTION1:
            feyjbrwyb = -1
            etvjlacrau = True
        elif self.action.id == GameAction.ACTION2:
            feyjbrwyb = 1
            etvjlacrau = True
        elif self.action.id == GameAction.ACTION3:
            hnrvmfooc = -1
            etvjlacrau = True
        elif self.action.id == GameAction.ACTION4:
            hnrvmfooc = 1
            etvjlacrau = True
        if not etvjlacrau:
            self.complete_action()
            self._append_frame_logs(_before_sprites, _before_lives, _before_steps)
            return
        for walker in self.rail_walkers:
            walker.step()
            # moves are detected by _append_frame_logs from _before_sprites
        juldcpkjse, ullicjtklz = (
            self.gudziatsk.x + hnrvmfooc * self.gisrhqpee,
            self.gudziatsk.y + feyjbrwyb * self.tbwnoxqgc,
        )
        bwdzgjttjp, yubyobdoss = self._process_tile_effects(juldcpkjse, ullicjtklz)
        if not bwdzgjttjp:
            self.gudziatsk.set_position(juldcpkjse, ullicjtklz)
        else:
            for arilbvrrme in self.wsoslqeku:
                arilbvrrme.undo_step()
        if self.akoadfsur:
            self._append_frame_logs(_before_sprites, _before_lives, _before_steps)
            return
        reset = not yubyobdoss and (not self._step_counter_ui.tick_step())
        if not reset:
            for shdkimnqse in self.hasivfwip:
                if shdkimnqse._try_push(self.gudziatsk):
                    self.euemavvxz.append(shdkimnqse)
                    self._append_frame_logs(_before_sprites, _before_lives, _before_steps)
                    return
        if self._check_win_condition():
            self._set_event("win", {
                "en": "[win]:[game]:[]:The level is cleared.|The level is cleared.",
            })
            self.next_level()
            self.complete_action()
            self._append_frame_logs(_before_sprites, _before_lives, _before_steps)
            return
        if reset:
            # Miss: the whole screen turns yellow, so per-sprite appear/disappear/move/rotate
            # lines are not written; only [miss] (and [gameover]) remain.
            self._suppress_diff_this_step = True
            self.aqygnziho -= 1
            self._set_event("miss", {
                "en": "[miss]:[game]:[]:Step limit reached — the screen flashes solid yellow, the player loses a life and resets to the start.|Step limit reached — the screen flashes solid yellow; one red Object at the bottom-right disappears and the Object returns to the start.",
            })
            if self.aqygnziho == 0:
                # On the last life there is no flash and no reset (the code returns before
                # the flash is set up), so the miss line describes that case.
                self._set_event("miss", {
                    "en": "[miss]:[game]:[]:Step limit reached — the last life is lost.|Step limit reached — the last red Object at the bottom-right disappears.",
                })
                self._set_event("gameover", {
                    "en": "[gameover]:[game]:[]:All lives lost, game over.|All lives lost, game over.",
                })
                self.lose()
                self.complete_action()
                self._append_frame_logs(_before_sprites, _before_lives, _before_steps)
                return
            self.aqdxgoyvu.set_visible(True)
            self.aqdxgoyvu.set_scale(64)
            self.aqdxgoyvu.set_position(0, 0)
            self.htkmubhry.set_visible(False)
            self.ebfuxzbvn = xvzyzqolqz
            self.lvrnuajbl = [False] * len(self.plrpelhym)
            self.gudziatsk.set_position(self.ltwrkifkx, self.zyoimjaei)
            self._reset_piece_to_start()
            for iybkldaxol in self.ofoahudlo:
                self.current_level.add_sprite(iybkldaxol)
            for spssohsnbq in self.byotxmvkt:
                self.current_level.add_sprite(spssohsnbq)
            for lztoedneuu in self.alsxlhizr:
                self.current_level.add_sprite(lztoedneuu)
            self.ofoahudlo = []
            self.byotxmvkt = []
            self.alsxlhizr = []
            self._step_counter_ui.set_steps(self._step_counter_ui.osgviligwp)
            self.tsynhckng.set_visible(False)
            for pidqulszaw in self.current_level.get_sprites_by_tag("lock_highlight"):
                pidqulszaw.set_visible(False)
            for opdsmckaqo in self.current_level.get_sprites_by_tag("lock_frame"):
                opdsmckaqo.set_visible(True)
            for arilbvrrme in self.wsoslqeku:
                arilbvrrme.reset()
            self._append_frame_logs(_before_sprites, _before_lives, _before_steps)
            return
        self.complete_action()

        # After the step: detect the changes and write the log lines
        self._append_frame_logs(_before_sprites, _before_lives, _before_steps)

    def _append_frame_logs(self, _before_sprites: dict, _before_lives: int, _before_steps: int) -> None:
        """Detect the changes of the step and store the per-frame data.
        _before_sprites is keyed by id(spr), so clones with the same name are tracked separately.

        When self._suppress_diff_this_step is True, no appear/disappear/move/rotate or
        steps lines are written (e.g. on a miss the whole screen is yellow and only
        the [miss] line is meaningful); a held life change is still written.
        """
        after_sprites = {id(spr): spr for spr in self.current_level.get_sprites()}

        if getattr(self, "_suppress_diff_this_step", False):
            # A miss reset puts all step_refill sprites back (not drawn: the screen is all
            # yellow), so the hidden refills are dropped.
            if getattr(self, "_hidden_refills", None):
                self._hidden_refills.clear()
            # Change lines are skipped, but a change of the life squares is kept.
            # During the miss flash StepCounterUI.render_interface does not draw the HUD
            # (the screen is all yellow), so the life loss becomes visible in the last
            # flash frame; it is held until then. A game-over move has no flash
            # (ebfuxzbvn=0), so the line is written in the same frame.
            if self.aqygnziho != _before_lives:
                self._pending_life_change = (_before_lives, self.aqygnziho)
            if getattr(self, "_pending_life_change", None) is not None and not self.ebfuxzbvn:
                _pl_before, _pl_after = self._pending_life_change
                self._pending_life_change = None
                self._emit_life_change(_pl_before, _pl_after)
            if hasattr(self, "_frame_sprite_log"):
                self._frame_sprite_log.append(self.get_sprite_status())
            if hasattr(self, "_frame_nonsprite_log"):
                self._frame_nonsprite_log.append(self.get_nonsprite_status())
            self._log_state.snapshot_step()
            self._suppress_diff_this_step = False
            return

        # Fog levels: one [move]:[view] line for the move of the visible circle
        # On fog levels StepCounterUI.render_interface paints everything outside a circle
        # of radius 20 around the player black. When the player moves, the edge of the
        # circle changes many pixels while no sprite changes. This is written as one line:
        # the move of the bounding square (40x40) of the circle. The coordinates are its
        # top-left corner (center = player + 1.5, so px-18), clipped to the screen.
        if self.oeuabekjf and self.gudziatsk is not None:
            _fb = _before_sprites.get(id(self.gudziatsk))
            if _fb is not None and (_fb["x"], _fb["y"]) != (self.gudziatsk.x, self.gudziatsk.y):
                def _view_rect(gx: int, gy: int) -> tuple[int, int, int, int]:
                    """Bounding square (40x40) of the visible circle, clipped to the 64x64 screen."""
                    vx, vy = self._to_display_xy(gx - 18, gy - 18)
                    x1, y1 = max(0, vx), max(0, vy)
                    x2, y2 = min(64, vx + 40), min(64, vy + 40)
                    return x1, y1, max(0, x2 - x1), max(0, y2 - y1)
                _r1 = _view_rect(_fb["x"], _fb["y"])
                _r2 = _view_rect(self.gudziatsk.x, self.gudziatsk.y)
                _vx1, _vy1 = _r1[0], _r1[1]
                _vx2, _vy2 = _r2[0], _r2[1]
                _vw, _vh = _r2[2], _r2[3]
                if _r1 == _r2:
                    pass  # clipped rectangle unchanged: no visible change
                elif (_vx1, _vy1) == (_vx2, _vy2):
                    # screen edge: the top-left corner stays, only the visible size changes
                    self.action_log.append(
                        f"[move]:[view]:[sname(fog_view);position({_vx1}_{_vy1})_({_vx2}_{_vy2});bbox({_vw}_{_vh})]:"
                        f"The circular visible area around the player shifts at the screen edge; its visible part at ({_vx2},{_vy2}) is now {_vw}x{_vh}; everything outside it is hidden in black."
                        f"|The circular visible area around the Object shifts at the screen edge; its visible part at ({_vx2},{_vy2}) is now {_vw}x{_vh}; everything outside it is hidden in black."
                    )
                else:
                    self.action_log.append(
                        f"[move]:[view]:[sname(fog_view);position({_vx1}_{_vy1})_({_vx2}_{_vy2});bbox({_vw}_{_vh})]:"
                        f"The circular visible area around the player shifts from ({_vx1},{_vy1}) to ({_vx2},{_vy2}); everything outside it is hidden in black."
                        f"|The circular visible area around the Object shifts from ({_vx1},{_vy1}) to ({_vx2},{_vy2}); everything outside it is hidden in black."
                    )

        # Appear (new sprite, or hidden -> visible)
        # Sprites in _APPEAR_SUPPRESS are skipped
        for spr_id, spr in after_sprites.items():
            if spr.name in _APPEAR_SUPPRESS:
                continue
            b = _before_sprites.get(spr_id)
            if (b is None or not b["visible"]) and not self._is_visible_through_fog(spr):
                continue
            if b is None:
                dx, dy, dw, dh = self._to_display_bbox(spr)
                self.action_log.append(f"[appear]:[{spr.name}]:[sname({spr.name});position({dx}_{dy});bbox({dw}_{dh})]:{_role_en(spr.name)} appears at ({dx},{dy}).|Object appears at ({dx},{dy}).")
            elif not b["visible"] and spr.is_visible:
                dx, dy, dw, dh = self._to_display_bbox(spr)
                self.action_log.append(f"[appear]:[{spr.name}]:[sname({spr.name});position({dx}_{dy});bbox({dw}_{dh})]:{_role_en(spr.name)} appears at ({dx},{dy}).|Object appears at ({dx},{dy}).")

        # Disappear (sprite removed, or visible -> hidden)
        # The bbox comes from the snapshot (the sprite may already be removed)
        for spr_id, b in _before_sprites.items():
            if b["name"] in _APPEAR_SUPPRESS:
                continue
            spr = after_sprites.get(spr_id)
            gone = spr is None and b["visible"]
            hid  = spr is not None and b["visible"] and not spr.is_visible
            if (gone or hid) and b["fog_visible"]:
                bdx, bdy, bdw, bdh = b["display_bbox"]
                # Collected step_refill: when it is collected the player (5x5) stands on its
                # tile and covers the refill (3x3) completely, so its removal is not drawn.
                # The line says it is hidden under the player (state(hidden), ssub(player));
                # the removal becomes visible after the player leaves (handled below).
                if b["name"] == "step_refill" and self._player_covers_rect(
                        b["x"], b["y"], b["width"], b["height"]):
                    self.action_log.append(
                        f"[disappear]:[{b['name']}]:[sname({b['name']});position({bdx}_{bdy});bbox({bdw}_{bdh});state(hidden);ssub(player)]:"
                        f"{_role_en(b['name'])} at ({bdx},{bdy}) is hidden as the player moves over it.|"
                        f"The Object at ({bdx},{bdy}) is hidden as another Object moves over it.")
                    self._hidden_refills[spr_id] = {
                        "name": b["name"], "bbox": (bdx, bdy, bdw, bdh),
                        "gx": b["x"], "gy": b["y"],
                        "gw": b["width"], "gh": b["height"],
                    }
                    continue
                self.action_log.append(f"[disappear]:[{b['name']}]:[sname({b['name']});position({bdx}_{bdy});bbox({bdw}_{bdh})]:{_role_en(b['name'])} disappears from ({bdx},{bdy}).|Object disappears from ({bdx},{bdy}).")

        # Move and rotate (visible sprites only)
        for spr_id, spr in after_sprites.items():
            if not spr.is_visible:
                continue
            b = _before_sprites.get(spr_id)
            if b is None or not b["visible"]:
                continue
            if (spr.x, spr.y) != (b["x"], b["y"]):
                if not b["fog_visible"] and not self._is_visible_through_fog(spr):
                    continue
                bdx, bdy, _, _ = b["display_bbox"]
                adx, ady, adw, adh = self._to_display_bbox(spr)
                self.action_log.append(f"[move]:[{spr.name}]:[sname({spr.name});position({bdx}_{bdy})_({adx}_{ady});bbox({adw}_{adh})]:{_role_en(spr.name)} moves from ({bdx},{bdy}) to ({adx},{ady}).|Object moves from ({bdx},{bdy}) to ({adx},{ady}).")
            if spr.rotation != b["rotation"]:
                if not b["fog_visible"] and not self._is_visible_through_fog(spr):
                    continue
                # The rotation is described by its amount and direction. In arcengine a
                # positive rotation is clockwise (Sprite.render: k = -rotation, np.rot90 is
                # counterclockwise), so an increasing angle (mod 360) is clockwise. The
                # rotation changer always adds 90 degrees.
                _delta = (spr.rotation - b["rotation"]) % 360
                if _delta == 90:
                    _rot_en = "rotates 90° clockwise"
                elif _delta == 270:
                    _rot_en = "rotates 90° counterclockwise"
                else:
                    _rot_en = "rotates 180°"
                _rdx, _rdy, _rdw, _rdh = self._to_display_bbox(spr)
                self.action_log.append(f"[rotate]:[{spr.name}]:[sname({spr.name});position({_rdx}_{_rdy});bbox({_rdw}_{_rdh});angle({b['rotation']})_({spr.rotation})]:{_role_en(spr.name)} at ({_rdx},{_rdy}) {_rot_en} ({b['rotation']}°→{spr.rotation}°).|The Object at ({_rdx},{_rdy}) {_rot_en} ({b['rotation']}°→{spr.rotation}°).")
        # Hidden step_refill becomes visibly gone
        # Only when the player leaves can it be seen that nothing is left. state(revealed)
        # marks the moment the cover is removed; what appears is an empty tile, so the verb
        # stays [disappear], with the same sname / position as the hidden line.
        for _rid in list(getattr(self, "_hidden_refills", {})):
            _ri = self._hidden_refills[_rid]
            if _rid in after_sprites:
                # put back on the board (e.g. miss reset): still hidden, no line
                del self._hidden_refills[_rid]
                continue
            if self._player_covers_rect(_ri["gx"], _ri["gy"], _ri["gw"], _ri["gh"]):
                continue                      # still under the player
            if not self._rect_visible_through_fog(_ri["gx"], _ri["gy"], _ri["gw"], _ri["gh"]):
                continue                      # outside the fog circle: not visible yet
            del self._hidden_refills[_rid]
            _rdx, _rdy, _rdw, _rdh = _ri["bbox"]
            self.action_log.append(
                f"[disappear]:[{_ri['name']}]:[sname({_ri['name']});position({_rdx}_{_rdy});bbox({_rdw}_{_rdh});state(revealed);ssub(player)]:"
                f"{_role_en(_ri['name'])} at ({_rdx},{_rdy}) is gone once the player moves away — nothing is left at ({_rdx},{_rdy}).|"
                f"The Object at ({_rdx},{_rdy}) is gone once another Object moves away — nothing is left at ({_rdx},{_rdy}).")

        # Changes of the game status
        if self.aqygnziho != _before_lives:
            self._emit_life_change(_before_lives, self.aqygnziho)
        if self._step_counter_ui.current_steps != _before_steps:
            # The numbers are drawn pixels, computed as in StepCounterUI.render_interface
            # (max - i - 1 < current_steps -> lit pixels = clamp(steps, 0, max)).
            # No line when the drawn length does not change (e.g. 0 -> -1).
            _after_steps = self._step_counter_ui.current_steps
            _before_px = self._step_bar_pixel_len(_before_steps)
            _after_px  = self._step_bar_pixel_len(_after_steps)
            if _before_px != _after_px:
                if _after_px < _before_px:
                    self.action_log.append(f"[change]:[steps]:[sname(steps);count({_before_steps})_({_after_steps})]:The yellow step bar at the bottom shrinks from the left ({_before_px}→{_after_px} px).|The yellow Object at the bottom shrinks from the left ({_before_px}→{_after_px} px).")
                else:
                    self.action_log.append(f"[change]:[steps]:[sname(steps);count({_before_steps})_({_after_steps})]:The yellow step bar at the bottom extends to the left ({_before_px}→{_after_px} px).|The yellow Object at the bottom extends to the left ({_before_px}→{_after_px} px).")

        # Store the per-frame data
        if hasattr(self, "_frame_sprite_log"):
            self._frame_sprite_log.append(self.get_sprite_status())
        if hasattr(self, "_frame_nonsprite_log"):
            self._frame_nonsprite_log.append(self.get_nonsprite_status())
        self._log_state.snapshot_step()

    def _emit_life_change(self, before: int, after: int) -> None:
        """Write the line for a change of the life squares.

        The three life squares (life_0/1/2) are separate, so a change is written as a
        square disappearing or lighting up again, not as a bar length. The sname is the
        rightmost lit square on a loss and the leftmost empty square on a gain. The
        anonymized part does not use role words such as lives.
        """
        if after < before:
            _life_sname = f"life_{before - 1}"
            self.action_log.append(f"[change]:[life]:[sname({_life_sname});count({before})_({after})]:The rightmost red life square at the bottom-right disappears ({before}→{after} lives).|The rightmost red Object at the bottom-right disappears ({before}→{after}).")
        else:
            _life_sname = f"life_{before}"
            self.action_log.append(f"[change]:[life]:[sname({_life_sname});count({before})_({after})]:A red life square reappears at the bottom-right ({before}→{after} lives).|A red Object reappears at the bottom-right ({before}→{after}).")

    def _step_bar_pixel_len(self, steps: int) -> int:
        """Number of lit pixels of the step bar, as drawn by StepCounterUI.render_interface.

        Column i of x=13..13+max-1 is lit when max - i - 1 < current_steps, so the number of
        lit pixels is clamp(steps, 0, max). Steps can become negative in tick_step() while the
        bar stays at 0 px, so the bar lines compare pixel lengths.
        """
        return max(0, min(steps, self._step_counter_ui.max_steps))

    def _reset_piece_to_start(self) -> None:
        self.cklxociuu = self.dhksvilbb.index(self.current_level.get_data("StartRotation"))
        self.hiaauhahz = self.tnkekoeuk.index(self.current_level.get_data("StartColor"))
        self.fwckfzsyc = self.current_level.get_data("StartShape")
        self.htkmubhry.pixels = self.ijessuuig[self.fwckfzsyc].pixels.copy()
        self.htkmubhry.color_remap(epeqflmtfc, self.tnkekoeuk[self.hiaauhahz])
        self.htkmubhry.set_rotation(self.dhksvilbb[self.cklxociuu])

    def _check_goal_highlight(self) -> bool:
        """Show the goal highlight when the piece attributes match a lock."""
        if self.level_index > 0:
            return False
        # goal highlight on/off lines
        was_highlighted = self.tsynhckng.is_visible
        uhftkonsvn = False
        for wyhfvzxukh, spssohsnbq in enumerate(self.plrpelhym):
            pidqulszaw = self.current_level.get_sprite_at(spssohsnbq.x - 1, spssohsnbq.y - 1, "lock_highlight")
            if self._is_lock_matched(wyhfvzxukh) and (not self.lvrnuajbl[wyhfvzxukh]):
                uhftkonsvn = True
                if pidqulszaw:
                    was_lock_lit = pidqulszaw.is_visible
                    pidqulszaw.set_visible(True)
                    if not was_lock_lit:
                        # The white light is the highlight ring around the lock (lock_highlight,
                        # one pixel larger from (-1,-1)), not the lock itself; the [bright] bbox
                        # is the bbox of the ring. Called "the goal" without a number; several
                        # goals are told apart by their coordinates.
                        _kdx, _kdy, _kdw, _kdh = self._to_display_bbox(pidqulszaw)
                        self.action_log.append(f"[bright]:[lock_{wyhfvzxukh + 1}]:[sname(lock_{wyhfvzxukh + 1});position({_kdx}_{_kdy});bbox({_kdw}_{_kdh});state(flash)]:The goal at ({_kdx},{_kdy}) flashes white.|The Object at ({_kdx},{_kdy}) flashes white.")
            elif pidqulszaw:
                was_lock_lit = pidqulszaw.is_visible
                pidqulszaw.set_visible(False)
                if was_lock_lit:
                    _kdx, _kdy, _kdw, _kdh = self._to_display_bbox(spssohsnbq)
                    self.action_log.append(f"[bright]:[lock_{wyhfvzxukh + 1}]:[sname(lock_{wyhfvzxukh + 1});position({_kdx}_{_kdy});bbox({_kdw}_{_kdh});state(off)]:The goal at ({_kdx},{_kdy}) turns off.|The Object at ({_kdx},{_kdy}) turns off.")
        self.tsynhckng.set_visible(uhftkonsvn)
        # goal_highlight_border / _frame are called "the marker".
        if uhftkonsvn and not was_highlighted:
            _gdx, _gdy, _gdw, _gdh = self._to_display_bbox(self.tsynhckng)
            self.action_log.append(f"[bright]:[{self.tsynhckng.name}]:[sname({self.tsynhckng.name});position({_gdx}_{_gdy});bbox({_gdw}_{_gdh});state(flash)]:The marker at ({_gdx},{_gdy}) flashes white.|The Object at ({_gdx},{_gdy}) flashes white.")
        elif not uhftkonsvn and was_highlighted:
            _gdx, _gdy, _gdw, _gdh = self._to_display_bbox(self.tsynhckng)
            self.action_log.append(f"[bright]:[{self.tsynhckng.name}]:[sname({self.tsynhckng.name});position({_gdx}_{_gdy});bbox({_gdw}_{_gdh});state(off)]:The marker at ({_gdx},{_gdy}) turns off.|The Object at ({_gdx},{_gdy}) turns off.")
        return uhftkonsvn

    def _is_lock_matched(self, wyhfvzxukh: int) -> bool:
        return self.fwckfzsyc == self.ldxlnycps[wyhfvzxukh] and self.hiaauhahz == self.yjdexjsoa[wyhfvzxukh] and (self.cklxociuu == self.ehwheiwsk[wyhfvzxukh])

    def _check_win_condition(self) -> bool:
        for i, spssohsnbq in enumerate(self.plrpelhym):
            if not self.lvrnuajbl[i] and self.gudziatsk.x == spssohsnbq.x and (self.gudziatsk.y == spssohsnbq.y) and self._is_lock_matched(i):
                # Unlocking has no line of its own; its visible effects are logged:
                #   - the removal of lock_slot (5x5) / lock_key_display (3x3) is covered by
                #     the player standing exactly on the slot: no line
                #   - on single-lock levels (L1-5, L7) unlocking clears the level and is part
                #     of the [win] level change: no line
                #   - on the two-lock level (L6) lock_frame_hideable is hidden; the change
                #     detection in _append_frame_logs writes "The goal disappears from (x,y)."
                #     (the 1px ring around the player disappears)
                self.lvrnuajbl[i] = True
                self.byotxmvkt.append(self.plrpelhym[i])
                self.alsxlhizr.append(self.srgbthxut[i])
                self.current_level.remove_sprite(self.plrpelhym[i])
                self.current_level.remove_sprite(self.srgbthxut[i])
                opdsmckaqo = self.current_level.get_sprite_at(spssohsnbq.x - 1, spssohsnbq.y - 1, "lock_frame")
                if opdsmckaqo and "hideable" in opdsmckaqo.tags:
                    opdsmckaqo.set_visible(False)
                    pidqulszaw = self.current_level.get_sprite_at(spssohsnbq.x - 1, spssohsnbq.y - 1, "lock_highlight")
                    if pidqulszaw:
                        pidqulszaw.set_visible(False)
                    self.tsynhckng.set_visible(False)
        for i in range(len(self.lvrnuajbl)):
            if not self.lvrnuajbl[i]:
                return False
        return True

    def _get_hidden_state(self) -> np.ndarray:
        self.oeuabekjf = False
        return super()._get_hidden_state()

    def _set_event(self, key: str, value) -> None:
        """Set an event flag (not in the per-frame log; read by post_process in get_action_log())."""
        self._log_state.set_event(key, value)

    # action_log properties backed by ActionLogState
    @property
    def action_log(self) -> list[str]:
        return self._log_state._step_log
    @action_log.setter
    def action_log(self, value: list[str]) -> None:
        self._log_state._step_log = value

    @property
    def _frame_action_logs(self) -> list[list[str]]:
        return self._log_state._frames
    @_frame_action_logs.setter
    def _frame_action_logs(self, value: list[list[str]]) -> None:
        self._log_state._frames = value

    def _compose_summary(self, agg, events):
        """compose_default_summary without hud_piece [change] lines on a miss.

        On a miss the whole screen flashes yellow and the piece is reset, so a color or
        shape change of hud_piece in the same action is never drawn. When the miss event
        is set, the [change] lines of hud_piece are dropped.
        """
        if events.get("miss"):
            keep = [k for k, l in enumerate(agg) if not l.startswith("[change]:[hud_piece]")]
            agg = [agg[k] for k in keep]
        return compose_default_summary(agg, events)

    def reset_logs(self) -> None:
        self._log_state.reset()

    def get_action_log_frame(self) -> list[list[str]]:
        return self._log_state.get_frame_logs()

    def get_action_log(self) -> list[str]:
        return self._log_state.get_action_log()

    def get_sprite_status(self) -> list[dict]:
        """State of the visible sprites (sprite_status of the session record).
        Each entry: { spr_id, name, label, tags, x, y, width, height, rotation }
        """
        result = []
        for spr in self.current_level.get_sprites():
            if not spr.is_visible:
                continue
            tags     = list(spr._tags) if spr._tags else []
            label    = next(
                (TAG_DISPLAY_NAMES[t] for t in tags if t in TAG_DISPLAY_NAMES),
                spr.name,
            )
            result.append({
                "spr_id":   id(spr),
                "name":     spr.name,
                "label":    label,
                "tags":     tags,
                "x":        spr.x,
                "y":        spr.y,
                "width":    spr.width,
                "height":   spr.height,
                "rotation": spr.rotation,
            })
        return result

    def get_game_knowledge(self) -> dict:
        """Return GAME_KNOWLEDGE (the description of the game; not sent to the agents or the judges)."""
        return GAME_KNOWLEDGE

    def get_nonsprite_status(self) -> list[dict]:
        """State of the UI elements drawn without sprites (nonsprite_status of the session record).
        Each entry: { name, label, value, max, x, y, width, height }

        Lives: three red squares, one entry each (life_0 to life_2).
          - value=1: lit (red), value=0: off (gray)
          - position: x=56 (life_0), x=59 (life_1), x=62 (life_2), y=61, 2x2 px each
          - a lost life turns off the rightmost lit square (life_2, then life_1, then life_0)
        Step bar: one entry, a right-aligned yellow bar that shrinks from the left.
        """
        result = []
        # life squares: they turn off from the right (life_2 = x62)
        for i in range(3):
            result.append({
                "name":     f"life_{i}",
                "label":    f"Life {i + 1}",
                "value":    1 if self.aqygnziho > i else 0,
                "max":      1,
                "x":        56 + 3 * i, "y":      61,
                "width":    2,           "height": 2,
            })
        # step counter: x=13, y=61, right-aligned yellow bar
        sc = self._step_counter_ui
        if sc.max_steps > 0:
            result.append({
                "name":     "steps",
                "label":    "Remaining Steps",
                "value":    max(0, sc.current_steps),
                "max":      sc.max_steps,
                "x":        13, "y":      61,
                "width":    sc.max_steps, "height": 2,
            })
        return result
