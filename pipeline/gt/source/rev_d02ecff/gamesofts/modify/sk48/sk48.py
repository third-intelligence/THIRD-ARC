"""
sk48.py  --  Skewer 48
======================
A puzzle game in which skewers are moved to line up coloured blocks.

Action log
----------
  - self._log_state: ActionLogState holds the log buffers and the event flags
    (gamesofts/_action_log.py).
  - _step_log / _frame_action_logs are properties that delegate to _log_state.
  - The per-action log is built by _finalize_action_log() and stored in self.action_log
    (the game uses its own aggregation, not default_aggregator).
  - The wrapper calls reset_logs() / get_action_log_frame() / get_action_log().

Overview
--------
- Several skewers are placed vertically or horizontally on the screen.
- Each skewer is a chain of segments; an upper (or left) skewer and a lower (or right)
  skewer of the same colour form a pair.
- The player extends or retracts the selected skewer with the arrow keys and pushes the
  coloured blocks along it.
- A pair is matched when the blocks on the upper skewer have the same colours as the
  blocks at the same positions on the lower skewer.
- The level is cleared when all pairs are matched.
- The game is over when the remaining step count reaches 0.

Sprites
-------
  skewer         : skewer head (magenta / purple / light blue / yellow); the frame of the
                   selected skewer changes colour.
  skewer_segment : segment added when a skewer extends; striped (LIGHT_GRAY/GRAY) and
                   brighter when selected.
  color_block    : coloured block; its colour is checked when a skewer holds it.
  rail           : track a skewer moves along (LIGHT_GRAY/GRAY stripes).
  platform       : limits the movable range of the skewers.
  wall_block     : black obstacle; skewers cannot pass it.
  match_indicator: white square shown where the paired segments match in colour.
  drop_preview   : red-framed preview where a block drops during a push.
  floor_tile     : 1px floor tile (scaled by 64 to form a row).
  floor_strip    : 64px wide gray strip (divider at the bottom of the screen).
  boundary_wall  : large black frame around the play area.

Actions
-------
  ACTION1 (UP)    : move the skewer up (or backward)
  ACTION2 (DOWN)  : move the skewer down (or forward)
  ACTION3 (LEFT)  : move the skewer left (or backward)
  ACTION4 (RIGHT) : move the skewer right (or forward)
  ACTION6 (CLICK) : select another skewer
  ACTION7 (UNDO)  : return to the state before the last move

Directions
----------
  ROTATION_TO_DIRECTION: rotation (0/90/180/270) -> (dx, dy)
    0   -> (1, 0)  : skewer extends to the right
    90  -> (0, 1)  : skewer extends downward
    180 -> (-1, 0) : skewer extends to the left
    270 -> (0, -1) : skewer extends upward
"""

import math

import numpy as np
from arcengine import (
    ARCBaseGame,
    Camera,
    GameAction,
    Level,
    RenderableUserDisplay,
    Sprite,
)
from arcengine.enums import ActionInput

from gamesofts._action_log import ActionLogState

# Named constants of the 16 ARC palette colours
TRANSPARENT   = -1
WHITE         =  0
OFF_WHITE     =  1
LIGHT_GRAY    =  2
GRAY          =  3
DARK_GRAY     =  4
BLACK         =  5
MAGENTA       =  6
PINK          =  7
RED           =  8
BLUE          =  9
LIGHT_BLUE    = 10
YELLOW        = 11
ORANGE        = 12
MAROON        = 13
GREEN         = 14
PURPLE        = 15

# Game parameters
PROGRESS_BAR_ROW        = 53   # pixel row of the progress bar
PROGRESS_BAR_FILL_COLOR = LIGHT_GRAY  # colour of the remaining part of the bar
PROGRESS_BAR_BG_COLOR   = GRAY        # colour of the bar background
STEP_SIZE               = 6    # pixels a skewer moves per action

# Skewer frame colours: the sprites are defined with DARK_GRAY(4); selection remaps
# DARK_GRAY to WHITE and deselection remaps it back.
SKEWER_DEFAULT_BORDER   = DARK_GRAY   # frame colour of an unselected skewer
SKEWER_ACTIVE_BORDER    = WHITE       # frame colour of the selected skewer

# Segment stripe colours (selected / unselected)
SEGMENT_ACTIVE_BRIGHT   = OFF_WHITE   # bright stripe of a selected segment
SEGMENT_ACTIVE_DIM      = LIGHT_GRAY  # dim stripe of a selected segment
SEGMENT_INACTIVE_DIM    = LIGHT_GRAY  # bright stripe of an unselected segment
SEGMENT_INACTIVE_DARK   = GRAY        # dark stripe of an unselected segment

# Win effect
WIN_FLASH_COLOR         = WHITE       # colour of the blocks during the win flash

# rotation -> (dx, dy) direction vector
ROTATION_TO_DIRECTION: dict[int, tuple[int, int]] = {
    0:   (1, 0),
    90:  (0, 1),
    180: (-1, 0),
    270: (0, -1),
}

# Sprite definitions
sprites = {
    # Magenta skewer head (DARK_GRAY inside)
    "skewer_magenta": Sprite(
        pixels=[
            [MAGENTA, MAGENTA, MAGENTA, MAGENTA, MAGENTA, MAGENTA],
            [MAGENTA, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, MAGENTA],
            [MAGENTA, DARK_GRAY, MAGENTA, MAGENTA, DARK_GRAY, TRANSPARENT],
            [MAGENTA, DARK_GRAY, MAGENTA, MAGENTA, DARK_GRAY, TRANSPARENT],
            [MAGENTA, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, MAGENTA],
            [MAGENTA, MAGENTA, MAGENTA, MAGENTA, MAGENTA, MAGENTA],
        ],
        name="skewer_magenta",
        visible=True,
        collidable=True,
        tags=["skewer"],
        layer=2,
    ),
    # Coloured block (RED by default, recoloured with color_remap in the levels); the outer
    # ring is -2 (filled with the camera background colour).
    "color_block": Sprite(
        pixels=[
            [-2, -2, -2, -2, -2, -2],
            [-2, RED, RED, RED, RED, -2],
            [-2, RED, RED, RED, RED, -2],
            [-2, RED, RED, RED, RED, -2],
            [-2, RED, RED, RED, RED, -2],
            [-2, -2, -2, -2, -2, -2],
        ],
        name="color_block",
        visible=True,
        collidable=True,
        tags=["color_block"],
        layer=2,
    ),
    # 1x1 floor tile (scaled by 64 to form a row)
    "floor_tile": Sprite(
        pixels=[
            [DARK_GRAY],
        ],
        name="floor_tile",
        visible=True,
        collidable=True,
        layer=-1,
    ),
    # Rail segment (track of a skewer, LIGHT_GRAY/GRAY stripes, 2x8)
    "rail_segment": Sprite(
        pixels=[
            [LIGHT_GRAY, LIGHT_GRAY],
            [LIGHT_GRAY, LIGHT_GRAY],
            [GRAY, GRAY],
            [GRAY, GRAY],
            [GRAY, GRAY],
            [GRAY, GRAY],
            [LIGHT_GRAY, LIGHT_GRAY],
            [LIGHT_GRAY, LIGHT_GRAY],
        ],
        name="rail_segment",
        visible=True,
        collidable=True,
        tags=["rail"],
        layer=-1,
    ),
    # Large black frame (boundary of the play area, 11x12)
    "boundary_wall": Sprite(
        pixels=[
            [BLACK, BLACK, BLACK, BLACK, BLACK, BLACK, BLACK, BLACK, BLACK, BLACK, BLACK],
            [BLACK, BLACK, BLACK, BLACK, BLACK, BLACK, BLACK, BLACK, BLACK, BLACK, BLACK],
            [BLACK, BLACK, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, BLACK, BLACK],
            [BLACK, BLACK, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, BLACK, BLACK],
            [BLACK, BLACK, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, BLACK, BLACK],
            [BLACK, BLACK, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, BLACK, BLACK],
            [BLACK, BLACK, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, BLACK, BLACK],
            [BLACK, BLACK, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, BLACK, BLACK],
            [BLACK, BLACK, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, BLACK, BLACK],
            [BLACK, BLACK, BLACK, BLACK, BLACK, BLACK, BLACK, BLACK, BLACK, BLACK, BLACK],
            [BLACK, BLACK, BLACK, BLACK, BLACK, BLACK, BLACK, BLACK, BLACK, BLACK, BLACK],
            [BLACK, BLACK, BLACK, BLACK, BLACK, BLACK, BLACK, BLACK, BLACK, BLACK, BLACK],
        ],
        name="boundary_wall",
        visible=True,
        collidable=True,
        layer=-2,
    ),
    # 6x6 DARK_GRAY platform
    "platform_6x6": Sprite(
        pixels=[
            [DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY],
            [DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY],
            [DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY],
            [DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY],
            [DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY],
            [DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY],
        ],
        name="platform_6x6",
        visible=True,
        collidable=True,
        tags=["platform"],
        layer=-1,
    ),
    # Match indicator (white square shown where a pair matches in colour, 4x4); the outer
    # ring is -2 (filled with the camera background colour).
    "match_indicator": Sprite(
        pixels=[
            [-2, -2, -2, -2],
            [-2, WHITE, WHITE, -2],
            [-2, WHITE, WHITE, -2],
            [-2, -2, -2, -2],
        ],
        name="match_indicator",
        visible=True,
        collidable=True,
        layer=2,
    ),
    # 7x7 DARK_GRAY platform
    "platform_7x7": Sprite(
        pixels=[
            [DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY],
            [DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY],
            [DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY],
            [DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY],
            [DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY],
            [DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY],
            [DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY],
        ],
        name="platform_7x7",
        visible=True,
        collidable=True,
        tags=["platform"],
        layer=-1,
    ),
    # Black wall block (6x6); skewers cannot pass it.
    "wall_block": Sprite(
        pixels=[
            [BLACK, BLACK, BLACK, BLACK, BLACK, BLACK],
            [BLACK, BLACK, BLACK, BLACK, BLACK, BLACK],
            [BLACK, BLACK, BLACK, BLACK, BLACK, BLACK],
            [BLACK, BLACK, BLACK, BLACK, BLACK, BLACK],
            [BLACK, BLACK, BLACK, BLACK, BLACK, BLACK],
            [BLACK, BLACK, BLACK, BLACK, BLACK, BLACK],
        ],
        name="wall_block",
        visible=True,
        collidable=True,
        tags=["wall_block"],
    ),
    # Drop preview (red frame, 6x6); the left and right columns are -2 (camera background
    # colour).
    "drop_preview": Sprite(
        pixels=[
            [-2, RED, RED, RED, RED, -2],
            [-2, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, -2],
            [-2, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, -2],
            [-2, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, -2],
            [-2, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, -2],
            [-2, RED, RED, RED, RED, -2],
        ],
        name="drop_preview",
        visible=True,
        collidable=True,
        layer=3,
    ),
    # Skewer segment (6x6) added when a skewer extends: the two middle rows hold the
    # GRAY/LIGHT_GRAY stripes, the other rows are -2 (camera background colour).
    "skewer_segment": Sprite(
        pixels=[
            [-2, -2, -2, -2, -2, -2],
            [-2, -2, -2, -2, -2, -2],
            [GRAY, LIGHT_GRAY, LIGHT_GRAY, GRAY, LIGHT_GRAY, LIGHT_GRAY],
            [LIGHT_GRAY, LIGHT_GRAY, GRAY, LIGHT_GRAY, LIGHT_GRAY, GRAY],
            [-2, -2, -2, -2, -2, -2],
            [-2, -2, -2, -2, -2, -2],
        ],
        name="skewer_segment",
        visible=True,
        collidable=True,
        tags=["skewer_segment"],
    ),
    # 5x5 DARK_GRAY platform (not collidable)
    "platform_5x5": Sprite(
        pixels=[
            [DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY],
            [DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY],
            [DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY],
            [DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY],
            [DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY],
        ],
        name="platform_5x5",
        visible=True,
        collidable=False,
        tags=["platform"],
        layer=-1,
    ),
    # Purple skewer head
    "skewer_purple": Sprite(
        pixels=[
            [PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE],
            [PURPLE, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, PURPLE],
            [PURPLE, DARK_GRAY, PURPLE, PURPLE, DARK_GRAY, TRANSPARENT],
            [PURPLE, DARK_GRAY, PURPLE, PURPLE, DARK_GRAY, TRANSPARENT],
            [PURPLE, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, PURPLE],
            [PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE],
        ],
        name="skewer_purple",
        visible=True,
        collidable=True,
        tags=["skewer"],
        layer=2,
    ),
    # Light-blue skewer head; its DARK_GRAY(4) cells turn white when selected.
    "skewer_light_blue": Sprite(
        pixels=[
            [BLACK, BLACK, BLACK, BLACK, BLACK, BLACK],
            [BLACK, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, BLACK],
            [BLACK, DARK_GRAY, LIGHT_BLUE, LIGHT_BLUE, DARK_GRAY, TRANSPARENT],
            [BLACK, DARK_GRAY, LIGHT_BLUE, LIGHT_BLUE, DARK_GRAY, TRANSPARENT],
            [BLACK, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, BLACK],
            [BLACK, BLACK, BLACK, BLACK, BLACK, BLACK],
        ],
        name="skewer_light_blue",
        visible=True,
        collidable=True,
        tags=["skewer"],
        layer=2,
    ),
    # 64px wide gray strip (divider at the bottom of the screen, 1x64)
    "floor_strip": Sprite(
        pixels=[
            [GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY],
        ],
        name="floor_strip",
        visible=True,
        collidable=True,
        layer=-1,
    ),
    # Yellow skewer head; its DARK_GRAY(4) cells turn white when selected.
    "skewer_yellow": Sprite(
        pixels=[
            [BLACK, BLACK, BLACK, BLACK, BLACK, BLACK],
            [BLACK, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, BLACK],
            [BLACK, DARK_GRAY, YELLOW, YELLOW, DARK_GRAY, TRANSPARENT],
            [BLACK, DARK_GRAY, YELLOW, YELLOW, DARK_GRAY, TRANSPARENT],
            [BLACK, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, BLACK],
            [BLACK, BLACK, BLACK, BLACK, BLACK, BLACK],
        ],
        name="skewer_yellow",
        visible=True,
        collidable=True,
        tags=["skewer"],
        layer=2,
    ),
}

# Level definitions
levels = [
    # Level 1: two skewers, blocks in GREEN/BLUE/RED
    Level(
        sprites=[
            sprites["skewer_magenta"].clone().set_position(11, 36),
            sprites["skewer_magenta"].clone().set_position(20, 56),
            sprites["color_block"].clone().set_position(41, 30).color_remap(None, GREEN),
            sprites["color_block"].clone().set_position(41, 24).color_remap(None, BLUE),
            sprites["color_block"].clone().set_position(41, 18).color_remap(None, RED),
            sprites["color_block"].clone().set_position(26, 56),
            sprites["color_block"].clone().set_position(32, 56).color_remap(None, GREEN),
            sprites["color_block"].clone().set_position(38, 56).color_remap(None, BLUE),
            sprites["floor_tile"].clone().set_position(0, 54).set_scale(64),
            sprites["rail_segment"].clone().set_position(13, 32),
            sprites["rail_segment"].clone().set_position(13, 26),
            sprites["rail_segment"].clone().set_position(13, 20),
            sprites["rail_segment"].clone().set_position(13, 14),
            sprites["skewer_segment"].clone().set_position(17, 36),
            sprites["skewer_segment"].clone().set_position(20, 56),
            sprites["skewer_segment"].clone().set_position(26, 56),
            sprites["skewer_segment"].clone().set_position(32, 56),
            sprites["skewer_segment"].clone().set_position(38, 56),
            sprites["skewer_segment"].clone().set_position(11, 36),
            sprites["platform_5x5"].clone().set_position(17, 12).set_scale(6),
            sprites["floor_strip"].clone().set_position(0, 53),
        ],
        grid_size=(64, 64),
        data={
            "grouped_pauses": False,
            "lit_extension": True,
        },
    ),
    # Level 2: two skewers, blocks in ORANGE/BLUE/RED/GREEN
    Level(
        sprites=[
            sprites["skewer_magenta"].clone().set_position(5, 42),
            sprites["skewer_magenta"].clone().set_position(17, 56),
            sprites["color_block"].clone().set_position(41, 24).color_remap(None, ORANGE),
            sprites["color_block"].clone().set_position(35, 24).color_remap(None, BLUE),
            sprites["color_block"].clone().set_position(47, 24).color_remap(None, RED),
            sprites["color_block"].clone().set_position(23, 56),
            sprites["color_block"].clone().set_position(29, 56).color_remap(None, ORANGE),
            sprites["color_block"].clone().set_position(41, 56).color_remap(None, GREEN),
            sprites["color_block"].clone().set_position(35, 56).color_remap(None, BLUE),
            sprites["color_block"].clone().set_position(29, 24).color_remap(None, GREEN),
            sprites["floor_tile"].clone().set_position(0, 54).set_scale(64),
            sprites["rail_segment"].clone().set_position(7, 38),
            sprites["rail_segment"].clone().set_position(7, 32),
            sprites["rail_segment"].clone().set_position(7, 26),
            sprites["rail_segment"].clone().set_position(7, 20),
            sprites["rail_segment"].clone().set_position(7, 14),
            sprites["rail_segment"].clone().set_position(7, 8),
            sprites["platform_7x7"].clone().set_position(11, 6).set_scale(6),
            sprites["skewer_segment"].clone().set_position(11, 42),
            sprites["skewer_segment"].clone().set_position(17, 56),
            sprites["skewer_segment"].clone().set_position(23, 56),
            sprites["skewer_segment"].clone().set_position(29, 56),
            sprites["skewer_segment"].clone().set_position(35, 56),
            sprites["skewer_segment"].clone().set_position(5, 42),
            sprites["skewer_segment"].clone().set_position(41, 56),
            sprites["floor_strip"].clone().set_position(0, 53),
        ],
        grid_size=(64, 64),
        data={
            "grouped_pauses": False,
            "lit_extension": True,
        },
    ),
    # Level 3: vertical skewer and rotated segments
    Level(
        sprites=[
            sprites["skewer_magenta"].clone().set_position(5, 42),
            sprites["skewer_magenta"].clone().set_position(17, 56),
            sprites["color_block"].clone().set_position(29, 6).color_remap(None, GREEN),
            sprites["color_block"].clone().set_position(29, 18).color_remap(None, RED),
            sprites["color_block"].clone().set_position(29, 12).color_remap(None, BLUE),
            sprites["color_block"].clone().set_position(23, 56),
            sprites["color_block"].clone().set_position(29, 56).color_remap(None, ORANGE),
            sprites["color_block"].clone().set_position(35, 56).color_remap(None, BLUE),
            sprites["color_block"].clone().set_position(29, 24).color_remap(None, ORANGE),
            sprites["color_block"].clone().set_position(41, 56).color_remap(None, GREEN),
            sprites["floor_tile"].clone().set_position(0, 54).set_scale(64),
            sprites["rail_segment"].clone().set_position(7, 38),
            sprites["rail_segment"].clone().set_position(7, 32),
            sprites["rail_segment"].clone().set_position(7, 26),
            sprites["rail_segment"].clone().set_position(7, 20),
            sprites["rail_segment"].clone().set_position(7, 14),
            sprites["rail_segment"].clone().set_position(7, 8),
            sprites["platform_7x7"].clone().set_position(11, 6).set_scale(6),
            sprites["skewer_segment"].clone().set_position(11, 42),
            sprites["skewer_segment"].clone().set_position(17, 56),
            sprites["skewer_segment"].clone().set_position(23, 56),
            sprites["skewer_segment"].clone().set_position(29, 56),
            sprites["skewer_segment"].clone().set_position(35, 56),
            sprites["skewer_segment"].clone().set_position(29, 6).set_rotation(90),
            sprites["skewer_segment"].clone().set_position(29, 12).set_rotation(90),
            sprites["skewer_segment"].clone().set_position(29, 18).set_rotation(90),
            sprites["skewer_segment"].clone().set_position(29, 0).set_rotation(90),
            sprites["skewer_segment"].clone().set_position(5, 42),
            sprites["skewer_segment"].clone().set_position(29, 24).set_rotation(90),
            sprites["skewer_segment"].clone().set_position(41, 56),
            sprites["floor_strip"].clone().set_position(0, 53),
            sprites["skewer_yellow"].clone().set_position(29, 0).set_rotation(90),
        ],
        grid_size=(64, 64),
        data={
            "grouped_pauses": False,
            "lit_extension": True,
        },
    ),
    # Level 4: several skewers, light-blue skewers
    Level(
        sprites=[
            sprites["skewer_magenta"].clone().set_position(5, 42),
            sprites["color_block"].clone().set_position(23, 42).color_remap(None, RED),
            sprites["color_block"].clone().set_position(17, 42).color_remap(None, GREEN),
            sprites["color_block"].clone().set_position(29, 42).color_remap(None, ORANGE),
            sprites["color_block"].clone().set_position(17, 56),
            sprites["color_block"].clone().set_position(23, 56).color_remap(None, ORANGE),
            sprites["color_block"].clone().set_position(41, 56).color_remap(None, BLUE),
            sprites["color_block"].clone().set_position(47, 56).color_remap(None, GREEN),
            sprites["color_block"].clone().set_position(11, 42).color_remap(None, BLUE),
            sprites["floor_tile"].clone().set_position(0, 54).set_scale(64),
            sprites["rail_segment"].clone().set_position(7, 38),
            sprites["rail_segment"].clone().set_position(7, 32),
            sprites["rail_segment"].clone().set_position(7, 26),
            sprites["rail_segment"].clone().set_position(7, 20),
            sprites["rail_segment"].clone().set_position(7, 14),
            sprites["rail_segment"].clone().set_position(7, 8),
            sprites["platform_7x7"].clone().set_position(11, 6).set_scale(6),
            sprites["skewer_segment"].clone().set_position(11, 42),
            sprites["skewer_segment"].clone().set_position(11, 56),
            sprites["skewer_segment"].clone().set_position(17, 56),
            sprites["skewer_segment"].clone().set_position(23, 56),
            sprites["skewer_segment"].clone().set_position(41, 56),
            sprites["skewer_segment"].clone().set_position(23, 6).set_rotation(90),
            sprites["skewer_segment"].clone().set_position(23, 12).set_rotation(90),
            sprites["skewer_segment"].clone().set_position(23, 18).set_rotation(90),
            sprites["skewer_segment"].clone().set_position(17, 42),
            sprites["skewer_segment"].clone().set_position(23, 42),
            sprites["skewer_segment"].clone().set_position(29, 42),
            sprites["skewer_segment"].clone().set_position(23, 0).set_rotation(90),
            sprites["skewer_segment"].clone().set_position(5, 42),
            sprites["skewer_segment"].clone().set_position(47, 56),
            sprites["skewer_segment"].clone().set_position(35, 18).set_rotation(90),
            sprites["skewer_segment"].clone().set_position(35, 12).set_rotation(90),
            sprites["skewer_segment"].clone().set_position(35, 6).set_rotation(90),
            sprites["skewer_segment"].clone().set_position(35, 0).set_rotation(90),
            sprites["skewer_segment"].clone().set_position(35, 56),
            sprites["skewer_light_blue"].clone().set_position(23, 0).set_rotation(90),
            sprites["skewer_light_blue"].clone().set_position(35, 56),
            sprites["floor_strip"].clone().set_position(0, 53),
            sprites["skewer_yellow"].clone().set_position(11, 56),
            sprites["skewer_yellow"].clone().set_position(35, 0).set_rotation(90),
        ],
        grid_size=(64, 64),
        data={
            "grouped_pauses": False,
            "lit_extension": True,
        },
    ),
    # Level 5: horizontal skewers and a wall_block
    Level(
        sprites=[
            sprites["skewer_magenta"].clone().set_position(5, 24),
            sprites["skewer_magenta"].clone().set_position(20, 56),
            sprites["color_block"].clone().set_position(17, 24).color_remap(None, BLUE),
            sprites["color_block"].clone().set_position(41, 24).color_remap(None, RED),
            sprites["color_block"].clone().set_position(26, 56),
            sprites["color_block"].clone().set_position(32, 56).color_remap(None, BLUE),
            sprites["color_block"].clone().set_position(23, 24).color_remap(None, BLUE),
            sprites["color_block"].clone().set_position(35, 24).color_remap(None, RED),
            sprites["color_block"].clone().set_position(47, 24).color_remap(None, RED),
            sprites["color_block"].clone().set_position(11, 24).color_remap(None, BLUE),
            sprites["color_block"].clone().set_position(38, 56).color_remap(None, RED),
            sprites["floor_tile"].clone().set_position(0, 54).set_scale(64),
            sprites["rail_segment"].clone().set_position(7, 32),
            sprites["rail_segment"].clone().set_position(7, 26),
            sprites["rail_segment"].clone().set_position(7, 20),
            sprites["rail_segment"].clone().set_position(7, 14),
            sprites["rail_segment"].clone().set_position(7, 8),
            sprites["rail_segment"].clone().set_position(7, 38),
            sprites["platform_7x7"].clone().set_position(11, 6).set_scale(6),
            sprites["wall_block"].clone().set_position(29, 24),
            sprites["skewer_segment"].clone().set_position(17, 24),
            sprites["skewer_segment"].clone().set_position(26, 56),
            sprites["skewer_segment"].clone().set_position(32, 56),
            sprites["skewer_segment"].clone().set_position(23, 24),
            sprites["skewer_segment"].clone().set_position(5, 24),
            sprites["skewer_segment"].clone().set_position(20, 56),
            sprites["skewer_segment"].clone().set_position(11, 24),
            sprites["skewer_segment"].clone().set_position(38, 56),
            sprites["floor_strip"].clone().set_position(0, 53),
        ],
        grid_size=(64, 64),
        data={
            "grouped_pauses": False,
            "lit_extension": True,
        },
    ),
    # Level 6: large level with horizontal and vertical skewers and purple skewers
    Level(
        sprites=[
            sprites["skewer_magenta"].clone().set_position(5, 26),
            sprites["skewer_magenta"].clone().set_position(5, 56),
            sprites["color_block"].clone().set_position(29, 44).color_remap(None, RED),
            sprites["color_block"].clone().set_position(29, 38).color_remap(None, RED),
            sprites["color_block"].clone().set_position(11, 56).color_remap(None, BLUE),
            sprites["color_block"].clone().set_position(17, 56).color_remap(None, BLUE),
            sprites["color_block"].clone().set_position(23, 56).color_remap(None, BLUE),
            sprites["color_block"].clone().set_position(47, 26).color_remap(None, BLUE),
            sprites["color_block"].clone().set_position(29, 32).color_remap(None, RED),
            sprites["color_block"].clone().set_position(41, 26).color_remap(None, BLUE),
            sprites["color_block"].clone().set_position(35, 26).color_remap(None, BLUE),
            sprites["color_block"].clone().set_position(41, 56).color_remap(None, RED),
            sprites["color_block"].clone().set_position(47, 56).color_remap(None, RED),
            sprites["color_block"].clone().set_position(53, 56).color_remap(None, RED),
            sprites["floor_tile"].clone().set_position(0, 54).set_scale(64),
            sprites["rail_segment"].clone().set_position(7, 40),
            sprites["rail_segment"].clone().set_position(7, 22),
            sprites["rail_segment"].clone().set_position(7, 16),
            sprites["rail_segment"].clone().set_position(7, 10),
            sprites["rail_segment"].clone().set_position(13, 4).set_rotation(90),
            sprites["rail_segment"].clone().set_position(19, 4).set_rotation(90),
            sprites["rail_segment"].clone().set_position(25, 4).set_rotation(90),
            sprites["rail_segment"].clone().set_position(43, 4).set_rotation(90),
            sprites["rail_segment"].clone().set_position(7, 34),
            sprites["rail_segment"].clone().set_position(7, 28),
            sprites["rail_segment"].clone().set_position(31, 4).set_rotation(90),
            sprites["rail_segment"].clone().set_position(37, 4).set_rotation(90),
            sprites["platform_7x7"].clone().set_position(11, 8).set_scale(6),
            sprites["wall_block"].clone().set_position(29, 26),
            sprites["skewer_segment"].clone().set_position(5, 26),
            sprites["skewer_segment"].clone().set_position(11, 26),
            sprites["skewer_segment"].clone().set_position(5, 56),
            sprites["skewer_segment"].clone().set_position(11, 56),
            sprites["skewer_segment"].clone().set_position(17, 56),
            sprites["skewer_segment"].clone().set_position(23, 56),
            sprites["skewer_segment"].clone().set_position(29, 8).set_rotation(90),
            sprites["skewer_segment"].clone().set_position(29, 2).set_rotation(90),
            sprites["skewer_segment"].clone().set_position(35, 56),
            sprites["skewer_segment"].clone().set_position(41, 56),
            sprites["skewer_segment"].clone().set_position(47, 56),
            sprites["skewer_segment"].clone().set_position(53, 56),
            sprites["skewer_purple"].clone().set_position(29, 2).set_rotation(90),
            sprites["skewer_purple"].clone().set_position(35, 56),
            sprites["floor_strip"].clone().set_position(0, 53),
        ],
        grid_size=(64, 64),
        data={
            "grouped_pauses": False,
            "lit_extension": True,
        },
    ),
    # Level 7: large level like level 6 with other block colours
    Level(
        sprites=[
            sprites["skewer_magenta"].clone().set_position(5, 26),
            sprites["skewer_magenta"].clone().set_position(5, 56),
            sprites["color_block"].clone().set_position(23, 26).color_remap(None, BLUE),
            sprites["color_block"].clone().set_position(29, 20).color_remap(None, BLUE),
            sprites["color_block"].clone().set_position(11, 56).color_remap(None, BLUE),
            sprites["color_block"].clone().set_position(17, 56).color_remap(None, GREEN),
            sprites["color_block"].clone().set_position(23, 56).color_remap(None, BLUE),
            sprites["color_block"].clone().set_position(23, 20).color_remap(None, RED),
            sprites["color_block"].clone().set_position(29, 26).color_remap(None, RED),
            sprites["color_block"].clone().set_position(35, 32).color_remap(None, GREEN),
            sprites["color_block"].clone().set_position(41, 56).color_remap(None, RED),
            sprites["color_block"].clone().set_position(47, 56).color_remap(None, GREEN),
            sprites["color_block"].clone().set_position(53, 56).color_remap(None, RED),
            sprites["floor_tile"].clone().set_position(0, 54).set_scale(64),
            sprites["rail_segment"].clone().set_position(7, 40),
            sprites["rail_segment"].clone().set_position(7, 28),
            sprites["rail_segment"].clone().set_position(7, 22),
            sprites["rail_segment"].clone().set_position(7, 16),
            sprites["rail_segment"].clone().set_position(19, 4).set_rotation(90),
            sprites["rail_segment"].clone().set_position(25, 4).set_rotation(90),
            sprites["rail_segment"].clone().set_position(31, 4).set_rotation(90),
            sprites["rail_segment"].clone().set_position(43, 4).set_rotation(90),
            sprites["rail_segment"].clone().set_position(7, 34),
            sprites["rail_segment"].clone().set_position(7, 10),
            sprites["rail_segment"].clone().set_position(37, 4).set_rotation(90),
            sprites["rail_segment"].clone().set_position(13, 4).set_rotation(90),
            sprites["platform_7x7"].clone().set_position(11, 8).set_scale(6),
            sprites["skewer_segment"].clone().set_position(5, 26),
            sprites["skewer_segment"].clone().set_position(11, 26),
            sprites["skewer_segment"].clone().set_position(5, 56),
            sprites["skewer_segment"].clone().set_position(11, 56),
            sprites["skewer_segment"].clone().set_position(17, 56),
            sprites["skewer_segment"].clone().set_position(23, 56),
            sprites["skewer_segment"].clone().set_position(29, 8).set_rotation(90),
            sprites["skewer_segment"].clone().set_position(29, 2).set_rotation(90),
            sprites["skewer_segment"].clone().set_position(35, 56),
            sprites["skewer_segment"].clone().set_position(41, 56),
            sprites["skewer_segment"].clone().set_position(47, 56),
            sprites["skewer_segment"].clone().set_position(53, 56),
            sprites["skewer_purple"].clone().set_position(29, 2).set_rotation(90),
            sprites["skewer_purple"].clone().set_position(35, 56),
            sprites["floor_strip"].clone().set_position(0, 53),
        ],
        grid_size=(64, 64),
        data={
            "grouped_pauses": False,
            "lit_extension": True,
        },
    ),
    # Level 8: compact level with vertical and horizontal skewers
    Level(
        sprites=[
            sprites["skewer_magenta"].clone().set_position(5, 26),
            sprites["skewer_magenta"].clone().set_position(11, 56),
            sprites["color_block"].clone().set_position(29, 14).color_remap(None, BLUE),
            sprites["color_block"].clone().set_position(29, 38).color_remap(None, GREEN),
            sprites["color_block"].clone().set_position(17, 56).color_remap(None, BLUE),
            sprites["color_block"].clone().set_position(23, 56).color_remap(None, GREEN),
            sprites["color_block"].clone().set_position(17, 26).color_remap(None, RED),
            sprites["color_block"].clone().set_position(41, 26).color_remap(None, ORANGE),
            sprites["color_block"].clone().set_position(41, 56).color_remap(None, RED),
            sprites["color_block"].clone().set_position(47, 56).color_remap(None, ORANGE),
            sprites["floor_tile"].clone().set_position(0, 54).set_scale(64),
            sprites["rail_segment"].clone().set_position(7, 22),
            sprites["rail_segment"].clone().set_position(25, 4).set_rotation(90),
            sprites["rail_segment"].clone().set_position(7, 28),
            sprites["rail_segment"].clone().set_position(31, 4).set_rotation(90),
            sprites["platform_7x7"].clone().set_position(11, 8).set_scale(6),
            sprites["skewer_segment"].clone().set_position(5, 26),
            sprites["skewer_segment"].clone().set_position(11, 26),
            sprites["skewer_segment"].clone().set_position(11, 56),
            sprites["skewer_segment"].clone().set_position(17, 56),
            sprites["skewer_segment"].clone().set_position(23, 56),
            sprites["skewer_segment"].clone().set_position(29, 8).set_rotation(90),
            sprites["skewer_segment"].clone().set_position(29, 2).set_rotation(90),
            sprites["skewer_segment"].clone().set_position(35, 56),
            sprites["skewer_segment"].clone().set_position(41, 56),
            sprites["skewer_segment"].clone().set_position(47, 56),
            sprites["skewer_purple"].clone().set_position(29, 2).set_rotation(90),
            sprites["skewer_purple"].clone().set_position(35, 56),
            sprites["floor_strip"].clone().set_position(0, 53),
        ],
        grid_size=(64, 64),
        data={
            "grouped_pauses": False,
            "lit_extension": True,
        },
    ),
]

# Game-wide constants
BACKGROUND_COLOR = BLACK    # camera background colour
PADDING_COLOR    = GRAY     # letterbox colour

# Colour palette (index -> colour info)
COLOR_PALETTE: dict[int, dict] = {
    -1: {"name": "TRANSPARENT", "hex": None,       "label": "Transparent"},
     0: {"name": "WHITE",       "hex": "#FFFFFF",   "label": "White"},
     1: {"name": "OFF_WHITE",   "hex": "#CCCCCC",   "label": "Off White"},
     2: {"name": "LIGHT_GRAY",  "hex": "#999999",   "label": "Light Gray"},
     3: {"name": "GRAY",        "hex": "#666666",   "label": "Gray"},
     4: {"name": "DARK_GRAY",   "hex": "#333333",   "label": "Dark Gray"},
     5: {"name": "BLACK",       "hex": "#000000",   "label": "Black"},
     6: {"name": "MAGENTA",     "hex": "#E53AA3",   "label": "Magenta"},
     7: {"name": "PINK",        "hex": "#FF7BCC",   "label": "Pink"},
     8: {"name": "RED",         "hex": "#F93C31",   "label": "Red"},
     9: {"name": "BLUE",        "hex": "#1E93FF",   "label": "Blue"},
    10: {"name": "LIGHT_BLUE",  "hex": "#88D8F1",   "label": "Light Blue"},
    11: {"name": "YELLOW",      "hex": "#FFDC00",   "label": "Yellow"},
    12: {"name": "ORANGE",      "hex": "#FF851B",   "label": "Orange"},
    13: {"name": "MAROON",      "hex": "#921231",   "label": "Maroon"},
    14: {"name": "GREEN",       "hex": "#4FCC30",   "label": "Green"},
    15: {"name": "PURPLE",      "hex": "#A356D6",   "label": "Purple"},
}

# Sprite tag -> display name
TAG_DISPLAY_NAMES: dict[str, str] = {
    "skewer":          "Skewer",
    "skewer_segment":  "Skewer Segment",
    "color_block":     "Color Block",
    "rail":            "Rail",
    "platform":        "Platform",
    "wall_block":      "Wall Block",
    "sys_click":       "Clickable",
}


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
    grid = getattr(level, "grid_size", (64, 64)) or (64, 64)
    level_sprites_info: list[dict] = []
    for spr in getattr(level, "_sprites", []) or []:
        tags = list(spr._tags) if spr._tags else []
        level_sprites_info.append({
            "name":   spr.name,
            "x":      spr.x,
            "y":      spr.y,
            "width":  int(spr.width),
            "height": int(spr.height),
            "tags":   tags,
        })

    _analyses: list[dict] = [
        {
            "gimmicks":     ["Two skewers, three color blocks (GREEN/BLUE/RED)"],
            "subgoals":     ["Push skewer forward so segments align with matching-color blocks"],
            "goal_flow":    "Move the skewer forward/backward to align all colored blocks between the paired skewers.",
            "difficulty":   "easy",
        },
        {
            "gimmicks":     ["Two skewers, five color blocks (ORANGE/BLUE/RED/GREEN)"],
            "subgoals":     ["Coordinate both skewers to match all color positions"],
            "goal_flow":    "Use keyboard or click to switch between skewers and align all color block pairs.",
            "difficulty":   "easy",
        },
        {
            "gimmicks":     ["Rotated skewer segments, yellow skewer introduced"],
            "subgoals":     ["Manage both vertical and horizontal skewer orientations"],
            "goal_flow":    "Push horizontal and vertical skewers, aligning blocks along both axes.",
            "difficulty":   "medium",
        },
        {
            "gimmicks":     ["Multiple skewers, light-blue and yellow skewers, wall blocks"],
            "subgoals":     ["Navigate wall obstacles while aligning blocks for all skewer pairs"],
            "goal_flow":    "Carefully push each skewer around wall_block obstacles to connect all color pairs.",
            "difficulty":   "medium",
        },
        {
            "gimmicks":     ["Mixed horizontal/vertical skewers, wall_block in center"],
            "subgoals":     ["Route skewers around the wall block in the center"],
            "goal_flow":    "Push skewers around the central wall obstacle to align all color block pairs.",
            "difficulty":   "hard",
        },
        {
            "gimmicks":     ["Large level with purple skewer pair and wall_block"],
            "subgoals":     ["Coordinate all skewer pairs including the diagonal purple skewer"],
            "goal_flow":    "Manage multiple skewer pairs across the large grid, using undo when needed.",
            "difficulty":   "hard",
        },
        {
            "gimmicks":     ["Large grid, color variation from Level 6"],
            "subgoals":     ["Solve altered color arrangement using same multi-skewer strategy"],
            "goal_flow":    "Apply multi-skewer coordination strategy with different color targets.",
            "difficulty":   "hard",
        },
        {
            "gimmicks":     ["Compact level, vertical and horizontal skewer mix"],
            "subgoals":     ["Precisely align skewers in tight space"],
            "goal_flow":    "Use both keyboard navigation and click-to-select to efficiently solve this compact layout.",
            "difficulty":   "very_hard",
        },
    ]

    analysis = _analyses[level_index] if level_index < len(_analyses) else {}
    return {
        "level_index": level_index + 1,
        "grid_size":   list(grid),
        "sprites":     level_sprites_info,
        **analysis,
    }


# GAME_KNOWLEDGE: description of the game kept in the game source; not sent to the agents or the judges.
GAME_KNOWLEDGE: dict = {

    # [1] colour index -> {name, hex, label}
    "color_palette": {str(k): v for k, v in COLOR_PALETTE.items()},

    # [2] tag -> display name
    "tag_display_names": TAG_DISPLAY_NAMES,

    # [3] sprite definitions (pixels: colour values, mask_pixels: 0/1 mask)
    "sprites": {
        name: _build_sprite_knowledge(spr)
        for name, spr in sprites.items()
    },

    # [4] game-wide knowledge
    "global_knowledge": {
        "game_id":          "sk48",
        "title":            "Skewer 48",
        "description":      "A puzzle game where you push and retract skewers to align colored blocks between paired skewers. All pairs must match colors to win.",
        "default_grid_size": [64, 64],
        "num_levels":        len(levels),

        "goal":             "Align all paired skewers so that the color block at each skewer segment position matches between the top and bottom skewer of each pair.",
        "win_condition":    "All skewer pairs have matching color blocks at every segment position (gvtmoopqgy returns True).",
        "lose_condition":   "Move budget (steps remaining) reaches 0.",

        "actions": {
            "ACTION1": {
                "key":             "up",
                "effect":          "Move active skewer upward (or in the reverse direction).",
                "restrictions":    "Blocked by walls, platforms, and grid boundaries.",
                "step_cost":       1,
            },
            "ACTION2": {
                "key":             "down",
                "effect":          "Move active skewer downward (or in the forward direction), extending a new segment.",
                "restrictions":    "Blocked by walls, platforms, and grid boundaries.",
                "step_cost":       1,
            },
            "ACTION3": {
                "key":             "left",
                "effect":          "Move active skewer leftward.",
                "restrictions":    "Blocked by walls, platforms, and grid boundaries.",
                "step_cost":       1,
            },
            "ACTION4": {
                "key":             "right",
                "effect":          "Move active skewer rightward, extending a new segment.",
                "restrictions":    "Blocked by walls, platforms, and grid boundaries.",
                "step_cost":       1,
            },
            "ACTION6": {
                "key":             "click",
                "effect":          "Click on another skewer to select it as the active skewer.",
                "restrictions":    "Only available skewers (not wall-based) can be selected.",
                "step_cost":       0,
            },
            "ACTION7": {
                "key":             "undo",
                "effect":          "Undo the last move, restoring the previous board state.",
                "restrictions":    "Cannot undo if no history is available.",
                "step_cost":       0,
            },
        },

        "sprite_roles": {
            "skewer":          "Main skewer sprite. Pushed by keyboard to extend/retract through color blocks.",
            "skewer_segment":  "Segment of a skewer chain. Rendered with stripe pattern; bright when active.",
            "color_block":     "Colored target block. Skewer segments passing this position are checked for color match.",
            "rail":            "Rail sprite that guides skewer movement along its axis.",
            "platform":        "Boundary block. Skewer cannot pass through it.",
            "wall_block":      "Obstacle block. Skewer movement is blocked by it.",
            "match_indicator": "White square shown at a segment position when paired skewers have matching colors.",
            "drop_preview":    "Red-framed arrow preview shown where a new segment will drop during extension.",
            "floor_tile":      "1px floor tile scaled to fill the bottom row.",
            "floor_strip":     "64px horizontal gray strip at the bottom of the play area.",
        },

        "mechanics": {
            "skewer_extension":     "Moving a skewer in its forward direction adds a new segment sprite at the head position. Moving backward pops the tail segment.",
            "color_matching":       "After each move, each segment position is checked for a color_block. Paired skewers must have identical colors at each matching segment index.",
            "win_detection":        "Win is triggered when ALL pairs report full color match across all segment positions.",
            "undo_system":          "Each move saves a snapshot to seghobzez (history). ACTION7 pops the latest snapshot and restores the board.",
            "step_budget":          "vhzjwcpmk (total) and qiercdohl (remaining). Each valid move decrements qiercdohl. Game over when 0.",
            "drop_preview_system":  "When a segment would fall onto a new rail position, a drop_preview sprite is shown briefly before the segment is placed.",
        },
    },

    # [5] per-level knowledge
    "levels": [
        _build_level_knowledge(i, lv)
        for i, lv in enumerate(levels)
    ],
}


# Description helpers and the progress bar display


def _desc_display_name(name: str) -> str:
    """Subject of a description for a sprite name (observable words, no internal IDs)."""
    if name.startswith("skewer_segment"):
        return "A skewer segment"
    if name.startswith("skewer_"):
        en = _skewer_color_words(name)
        return f"The {en} skewer"
    return name


def _skewer_color_words(name: str) -> str:
    """Colour words of a skewer name, e.g. skewer_magenta_1 -> "magenta"."""
    body = name[len("skewer_"):] if name.startswith("skewer_") else name
    parts = body.split("_")
    if parts and parts[-1].isdigit():
        parts = parts[:-1]
    en = " ".join(parts)
    return en


# Blocks are named by their drawn colour; generic word for unknown colours.
_BLOCK_COLOR_FALLBACK = "colored"


def _palette_color_words(idx) -> str:
    """Palette index -> lower-case colour name (generic word for unknown values)."""
    try:
        info = COLOR_PALETTE.get(int(idx))
    except Exception:
        info = None
    if not info or info["hex"] is None:
        return _BLOCK_COLOR_FALLBACK
    return info["label"].lower()


def _count_tones(pixels) -> int:
    """Number of drawn colours in the pixels (-1 transparent and -2 background excluded).

    The skewer_segment stripes use two colours; with one colour the body looks like a plain bar.
    """
    try:
        vals = {int(v) for v in np.asarray(pixels).ravel().tolist() if int(v) >= 0}
    except Exception:
        return 0
    return len(vals)


def _block_color_words(spr) -> str:
    """Colour word of a color_block, read from pixels[1, 1].

    The outer ring of a color_block is -2 (background) and the inner 4x4 holds its colour.
    """
    try:
        return _palette_color_words(spr.pixels[1, 1])
    except Exception:
        return _BLOCK_COLOR_FALLBACK


class ProgressBarDisplay(RenderableUserDisplay):
    """Draws the remaining steps as a progress bar.

    Row PROGRESS_BAR_ROW is filled with PROGRESS_BAR_FILL_COLOR from the left in proportion
    to the remaining steps, and with PROGRESS_BAR_BG_COLOR elsewhere.
    """

    def __init__(self, game: "Sk48"):
        """Keep a reference to the game."""
        self.game = game

    def render_interface(self, frame: np.ndarray) -> np.ndarray:
        """Draw the progress bar into the frame and return it.

        Parameters
        ----------
        frame : np.ndarray
            pixel frame from the camera (shape: [height, width]).

        Returns
        -------
        np.ndarray
            the frame with the progress bar.
        """
        width = frame.shape[0]
        # fill width from the ratio of remaining steps
        ratio = self.game.qiercdohl / self.game.vhzjwcpmk
        fill_width = math.ceil(width * ratio)
        # background colour on the whole row, fill colour on the left part
        frame[PROGRESS_BAR_ROW, :] = PROGRESS_BAR_BG_COLOR
        frame[PROGRESS_BAR_ROW, 0:fill_width] = PROGRESS_BAR_FILL_COLOR
        return frame


# Main game class

class Sk48(ARCBaseGame):
    """Skewer 48 game.

    State
    -----
    vhzjwcpmk          : total step budget (set to 196 at level start)
    qiercdohl          : remaining steps
    mwfajkguqx         : skewer -> [segment sprites]
    vjfbwggsd          : skewer -> [color blocks held by its segments]
    vbelzuaian         : all color blocks
    xpmcmtbcv          : upper/left skewer -> paired lower/right skewer
    vzvypfsnt          : selected skewer
    jdojcthkf          : paired skewer -> [match indicators]
    lqwkgffeb          : platform sprite that bounds the movable range
    ljprkjlji          : (sprite, target position) list of the running animation
    hadfnehqh          : tail segment to remove when a skewer shrinks
    lgdrixfno          : win flash counter (-1 = inactive)
    yzyidartf          : (sprite, original colour) list of the win flash
    xsoixcero          : move mode flag (True after ACTION6: only moves are accepted)
    seghobzez          : undo history
    rztawzist          : pool of drop_preview sprites
    pzzwlsmdt          : sprites whose drop preview is shown in the next frame
    """

    def __init__(self) -> None:
        """Initialise the game and pass it to the base class."""
        # ActionLogState holds the step log and the frame list; the per-action log is built by
        # _finalize_action_log() and stored in self.action_log (no aggregator is passed).
        self._log_state = ActionLogState()
        self.action_log:               list[str]        = []
        self._frame_sprite_log:        list[list[dict]] = []
        self._frame_nonsprite_log:     list[list[dict]] = []
        # on_set_level() runs before the last frame of the win flash, so the names of the
        # flashing blocks are kept across actions for the aggregation.
        self._win_flash_target_names: set[str] = set()
        # original colour words of the flashing blocks (subjects of the summary lines)
        self._win_flash_color_words: dict[str, str] = {}
        self._runtime_segment_serial = 0

        camera = Camera(
            background=BACKGROUND_COLOR,
            letter_box=PADDING_COLOR,
            interfaces=[ProgressBarDisplay(self)],
        )
        super().__init__(
            game_id="sk48",
            levels=levels,
            camera=camera,
            available_actions=[1, 2, 3, 4, 6, 7],
        )

    def on_set_level(self, level: Level) -> None:
        """Initialise a level.

        - Build the skewer pairs.
        - Assign the initial segments of each skewer and select the first skewer.
        - Create the match indicators.
        - Save the first undo snapshot.
        """
        # reset the level to its clean state
        self._levels[self._current_level_index] = self._clean_levels[self._current_level_index].clone()
        # step budget
        self.vhzjwcpmk = 196
        self.qiercdohl = self.vhzjwcpmk

        # floor_strip is display only and is removed first
        self.current_level.remove_sprite(self.current_level.get_sprites_by_name("floor_strip")[0])

        # all skewers
        all_skewers = self.current_level.get_sprites_by_tag("skewer")

        # segment list and held-block list of each skewer
        self.mwfajkguqx: dict[Sprite, list[Sprite]] = {}
        self.vjfbwggsd: dict[Sprite, list[Sprite]] = {}
        self.vbelzuaian = self.current_level.get_sprites_by_tag("color_block")
        # upper skewer -> lower skewer
        self.xpmcmtbcv: dict[Sprite, Sprite] = {}

        for skewer in all_skewers:
            # skewers other than wall-based ones are clickable
            if not skewer.name.startswith("wallBase"):
                skewer.tags.append("sys_click")
            # find the pair of an upper skewer (inside the play area)
            if skewer.y < PROGRESS_BAR_ROW:
                # the other skewer with the same inner colour (pixels[2, 2]) is the pair
                paired = next(
                    (b for b in all_skewers if b != skewer and b.pixels[2, 2] == skewer.pixels[2, 2]),
                    None,
                )
                if paired:
                    self.xpmcmtbcv[skewer] = paired
            self.mwfajkguqx[skewer] = []
            self.vjfbwggsd[skewer] = []

            # register the segments found in the direction of the skewer
            dir_x, dir_y = ROTATION_TO_DIRECTION[skewer.rotation]
            is_horizontal = skewer.rotation in (0, 180)
            seg = self._find_segment_at(skewer.x, skewer.y, is_horizontal)
            while seg is not None:
                # segment layer (horizontal: 1, vertical: 0)
                seg.set_layer(1 if seg.rotation in (0, 180) else 0)
                self.mwfajkguqx[skewer].append(seg)
                # next segment one step further
                step_x, step_y = (dir_x * STEP_SIZE, dir_y * STEP_SIZE)
                seg = self._find_segment_at(seg.x + step_x, seg.y + step_y, is_horizontal)

        # select the first skewer
        self.vzvypfsnt = all_skewers[0]
        self._select_skewer(self.vzvypfsnt, initial=True)

        # match indicators at the segment positions of each paired skewer
        self.jdojcthkf: dict[Sprite, list[Sprite]] = {}
        for paired_skewer in self.xpmcmtbcv.values():
            self.jdojcthkf[paired_skewer] = []
            for seg in self.mwfajkguqx[paired_skewer][1:]:
                # indicator at the segment position (added hidden)
                indicator = sprites["match_indicator"].clone().set_position(seg.x + 1, seg.y + 1)
                self.current_level.add_sprite(indicator.set_visible(False))
                self.jdojcthkf[paired_skewer].append(indicator)

        # initial colour check and indicator update
        self._check_win_and_update_indicators()

        # Sprites that share a name get a numeric suffix so that their lines are not merged as
        # one sprite (a name used only once is kept).
        _name_counts: dict[str, int] = {}
        for spr in self.current_level.get_sprites():
            _name_counts[spr.name] = _name_counts.get(spr.name, 0) + 1
        _to_rename = {n for n, c in _name_counts.items() if c >= 2}
        if _to_rename:
            _idx_per_name: dict[str, int] = {n: 0 for n in _to_rename}
            for spr in self.current_level.get_sprites():
                if spr.name in _to_rename:
                    _idx_per_name[spr.name] += 1
                    spr.set_name(f"{spr.name}_{_idx_per_name[spr.name]}")

        # platform that bounds the movable range of the skewers
        self.lqwkgffeb = self.current_level.get_sprites_by_tag("platform")[0]

        # animation state
        self.ljprkjlji: list[tuple[Sprite, tuple[int, int]]] = []
        self.hadfnehqh: Sprite | None = None
        self.lgdrixfno = -1
        self.yzyidartf: list[tuple[Sprite, int]] = []
        self.xsoixcero = False
        self.seghobzez: list[list[tuple[Sprite, int, int, int]]] = []
        self._save_undo_state()
        self.rztawzist: list[Sprite] = []
        self.pzzwlsmdt: list[Sprite] = []
        # True while an [extend]/[shrink] animation runs: _post_step then suppresses the
        # move/appear/disappear lines of skewer_segment sprites (one [extend]/[shrink] line
        # describes the change).
        self._extend_anim_active = False
        # True in a frame where an undo extent change is logged as [extend]/[shrink]: the
        # appear/disappear lines of skewer_segment sprites are suppressed.
        self._undo_seg_suppress = False
        # (skewer, verb) of the [extend]/[shrink] line that _post_step computes from the segments
        self._extend_emit_info: tuple[Sprite, str] | None = None   # (active, verb)
        self._extend_reemit: tuple[Sprite, str] | None = None      # (skewer, verb) logged again in the last animation frame
        # visible length (display px) before the extent change, the p of "from length p to q";
        # recorded at the start of _apply_move / _undo.
        self._pre_extent_len: dict[int, int] = {}

        self._emit_initial_layout()

    # [layout] lines of the initial placement
    def _emit_initial_layout(self) -> None:
        """Store the placement of the main sprites at level start as [layout] lines.

        Always called at the end of on_set_level (no flag is read); the wrapper removes the
        [layout] lines from the action log unless the layout option is on.

        Targets:
          skewer          : skewer heads (moved by the player)
          skewer_segment  : skewer segments
          color_block     : coloured blocks (their colours are compared)
          rail            : tracks the skewers move along
          platform        : bounds of the movable range
          match_indicator : match indicators visible at level start
          remaining_step  : remaining step bar (non-sprite)
        floor_tile and wall_block are background and walls and are not listed.
        """
        _layout_rows: list[dict] = []

        for _tag, _role in (
            ("skewer",         "skewer"),
            ("skewer_segment", "skewer_segment"),
            ("color_block",    "color_block"),
            ("rail",           "rail"),
            ("platform",       "platform"),
        ):
            for _spr in self.current_level.get_sprites_by_tag(_tag):
                if not _spr.is_visible:
                    continue
                _dx, _dy, _dw, _dh = self._to_display_bbox(_spr)
                # color_block is named by its drawn colour; the target (_role) is unchanged
                if _tag == "color_block":
                    _cen = _block_color_words(_spr)
                    _role_en_disp = f"{_cen.title()} Block"
                else:
                    _role_en_disp = None
                _layout_rows.append({
                    "role":    _role,
                    "role_en": _role_en_disp,
                    "sname":   _spr.name,
                    "dx":      _dx, "dy": _dy,
                    "dw":      _dw, "dh": _dh,
                })

        # match_indicator sprites have no tag, so the visible ones are taken from the list
        # kept when they were created
        for _indicators in self.jdojcthkf.values():
            for _indicator in _indicators:
                if not _indicator.is_visible:
                    continue
                _dx, _dy, _dw, _dh = self._to_display_bbox(_indicator)
                _layout_rows.append({
                    "role":    "match_indicator",
                    "role_en": "Reference Marker",
                    "sname":   _indicator.name,
                    "dx":      _dx, "dy": _dy,
                    "dw":      _dw, "dh": _dh,
                })

        # remaining step bar (non-sprite; x/y/width/height are already 64x64 display coordinates)
        try:
            _ns_status = self.get_nonsprite_status() or []
        except Exception:
            _ns_status = []
        for _ns in _ns_status:
            if _ns.get("name") != "steps_remaining":
                continue
            _layout_rows.append({
                "role":    "remaining_step",
                "sname":   "steps_remaining",
                "dx":      int(_ns.get("x", 0)),
                "dy":      int(_ns.get("y", 0)),
                "dw":      int(_ns.get("width", 0)),
                "dh":      int(_ns.get("height", 0)),
            })

        if _layout_rows:
            self._set_event("initial_layout", _layout_rows)

    def step(self) -> None:
        """Run the game logic of one frame.

        - Take a snapshot of the sprites before the frame.
        - Run the game logic (input, animation, win check).
        - Log the sprite and display differences of the frame.
        - Append the state of the frame to the per-frame buffers.
        """
        # start of frame: clear the step log and take a snapshot
        # the per-action log is not cleared here (the wrapper resets it at the start of an action)
        self._step_log    = []

        # sprites before the frame (id(spr) -> {name, x, y, rotation, visible}); grid coordinates,
        # converted to 64x64 display coordinates by _to_display_xy() when logged
        _before_sprites: dict[int, dict] = {}
        for spr in self.current_level.get_sprites():
            _before_sprites[id(spr)] = {
                "name":     spr.name,
                "x":        spr.x,
                "y":        spr.y,
                "width":    spr.width,
                "height":   spr.height,
                "rotation": spr.rotation,
                "visible":  spr.is_visible,
            }
            # pixels of skewer_segment sprites are copied to detect stripe changes at the same
            # position (log only, no effect on drawing or behaviour)
            if spr.name == "skewer_segment" or spr.name.startswith("skewer_segment_"):
                _before_sprites[id(spr)]["pixels"] = np.array(spr.pixels, copy=True)
        # non-sprite state before the frame
        _before_steps = self.qiercdohl

        # game logic
        if self.action.id._value_ not in self._available_actions:
            self.complete_action()
            self._post_step(_before_sprites, _before_steps)
            return

        # win flash animation
        if self.lgdrixfno >= 0:
            blink_on = self.lgdrixfno // 5 % 2 == 0 or self.lgdrixfno >= 25
            for target_spr, original_color in self.yzyidartf:
                target_spr.color_remap(None, WIN_FLASH_COLOR if blink_on else original_color)
            # one [bright] line per block on the frames where the colour changes
            if self.lgdrixfno == 0:
                _is_transition = True
            else:
                _prev_blink = (self.lgdrixfno - 1) // 5 % 2 == 0 or (self.lgdrixfno - 1) >= 25
                _is_transition = blink_on != _prev_blink
            if _is_transition:
                for _tspr, _torig in self.yzyidartf:
                    _tdx, _tdy, _tdw, _tdh = self._to_display_bbox(_tspr)
                    # the blocks are drawn white during the flash; the original colour comes
                    # from yzyidartf
                    _bcen = _palette_color_words(_torig)
                    if blink_on:
                        self._log(f"[bright]:[{_tspr.name}]:[sname({_tspr.name});position({_tdx}_{_tdy});bbox({_tdw}_{_tdh});state(flash)]:The {_bcen} block at ({_tdx},{_tdy}) turns white.|The {_bcen} Object at ({_tdx},{_tdy}) turns white.")
                    else:
                        self._log(f"[bright]:[{_tspr.name}]:[sname({_tspr.name});position({_tdx}_{_tdy});bbox({_tdw}_{_tdh});state(off)]:The block at ({_tdx},{_tdy}) returns to {_bcen}.|The Object at ({_tdx},{_tdy}) returns to {_bcen}.")
            self.lgdrixfno += 1
            if self.lgdrixfno >= 35:
                self.complete_action()
                self.next_level()
            self._post_step(_before_sprites, _before_steps)
            return

        # move animation running or drop preview shown
        if self.ljprkjlji or self.pzzwlsmdt:
            if self.ljprkjlji:
                # one step of the move animation
                self._animate_sprites()
                if self.hadfnehqh:
                    self.current_level.remove_sprite(self.hadfnehqh)
                    self.hadfnehqh = None
                self.ljprkjlji.clear()
                # last animation frame: the extend/shrink line is computed again from the segments
                if self._extend_anim_active and self._extend_reemit:
                    self._emit_extent_log_current(*self._extend_reemit)
                    self._extend_reemit = None
                if self.pzzwlsmdt:
                    self._post_step(_before_sprites, _before_steps)
                    return
            else:
                # the blocks return to their normal shape (drop preview hidden)
                for _block in self.pzzwlsmdt:
                    _bx, _by, _bw, _bh = self._to_display_bbox(_block)
                    _sen, _cen2 = self._subject_words(_block)
                    self._log(
                        f"[change]:[{_block.name}]:[position({_bx}_{_by});bbox({_bw}_{_bh});shape(extended)_(normal)]:{_sen} at ({_bx},{_by}) returns to its normal shape.|{_cen2} at ({_bx},{_by}) returns to its normal shape."
                    )
                # hide and clear the drop previews
                for preview_spr in self.rztawzist:
                    preview_spr.set_visible(False)
                self.pzzwlsmdt.clear()
            # win check after the move
            win = self._check_win_and_update_indicators()
            if win:
                self.lgdrixfno = 0
                # in the last frame next_level() calls on_set_level() first, so the names of the
                # flashing blocks are kept for the aggregation
                self._win_flash_target_names = set()
                self._win_flash_color_words = {}
                for color_blocks in self.vjfbwggsd.values():
                    for block in color_blocks:
                        self.yzyidartf.append((block, block.pixels[1, 1]))
                        self._win_flash_target_names.add(block.name)
                        # original colour words for the summary lines
                        self._win_flash_color_words[block.name] = _block_color_words(block)
                for indicators in self.jdojcthkf.values():
                    for indicator in indicators:
                        indicator.set_visible(False)
            else:
                self._save_undo_state()
                self.complete_action()
                if self.qiercdohl == 0:
                    self.lose()
            self._post_step(_before_sprites, _before_steps)
            return

        # ACTION6: select another skewer (by click position)
        if self.action.id == GameAction.ACTION6:
            click_x, click_y = (
                self.action.data.get("x", -1),
                self.action.data.get("y", -1),
            )
            if clicked := self.current_level.get_sprite_at(click_x, click_y, "sys_click"):
                for top_skewer, bottom_skewer in self.xpmcmtbcv.items():
                    if clicked in [top_skewer, bottom_skewer] and top_skewer != self.vzvypfsnt:
                        self._select_skewer(top_skewer)
                        self.xsoixcero = True
                        break
        # ACTION7: undo
        elif self.action.id == GameAction.ACTION7:
            self._undo()
        # ACTION1-4: directional move
        else:
            self.xsoixcero = False
            self._apply_move()
            if self.ljprkjlji:
                self._post_step(_before_sprites, _before_steps)
                return

        # out of steps
        if self.qiercdohl == 0:
            self.lose()
        self.complete_action()

        # end of frame: log the differences
        self._post_step(_before_sprites, _before_steps)

    def _to_display_xy(self, x: int, y: int) -> tuple[int, int]:
        """Grid coordinates -> 64x64 display coordinates (same integer formula as the camera).

        All positions in the action log parameters and descriptions use this conversion.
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
        return dx, dy, dw, dh

    # log helpers
    def _log(self, en: str) -> None:
        """Append a line to the step log (per-frame log); the action log is built by
        _finalize_action_log()."""
        self._step_log.append(en)

    def _set_event(self, key: str, value) -> None:
        """Set an event flag (win/gameover); it appears only in the action log, added by
        _finalize_action_log()."""
        self._log_state.set_event(key, value)

    def _finalize_action_log(self) -> None:
        """Build the per-action log (action_log) from the frame logs.

        - moves: consecutive moves of the same target are merged (start -> end)
        - extend/shrink: only the last line per (verb, target) is kept
        - win flash [bright] lines: one summary line per block (state(off) lines are dropped)
        - other lines: duplicates removed, first occurrence kept
        - event lines (reset/win/gameover/layout) are added by compose_default_summary
        """
        import re
        _RE_POS = re.compile(
            r'(\[.+?\]):\[(.+?)\]:\[([^\]]*?)position\((-?\d+)_(-?\d+)\)_\((-?\d+)_(-?\d+)\)([^\]]*)\]:(.*)')

        seen: set[str] = set()
        # extend/shrink: (verb, target) -> last line
        extent_last: dict[tuple[str, str], str] = {}
        # move chains: target -> [x1, y1, x2, y2, template]
        move_chains: dict[str, list] = {}
        move_order: list[str] = []  # targets in order of appearance
        result_en: list[str] = []

        all_en = [e for fr in self._frame_action_logs for e in fr]

        # per-block [bright] lines of the win flash are collected here and added as one line
        # per block; state(flash) lines are used, state(off) lines are not aggregated
        _win_flash_names = self._win_flash_target_names
        _win_flash_seen: set[str] = set()
        _win_flash_entries: list[str] = []

        for en in all_en:
            # [bright] filter:
            #   - [bright]:[game]:... lines (no position) are dropped
            #   - win flash [bright] lines of a block (yzyidartf) become one summary line per block
            #   - other [bright]:[<sprite>]:[...;state(...)] lines are kept
            if en.startswith("[bright]:[game]:"):
                continue
            if (
                en.startswith("[bright]:")
                and "position(" in en
                and "state(flash)" in en
            ):
                _tname_match = re.match(r'^\[bright\]:\[([^\]]+)\]:', en)
                if _tname_match:
                    _tname = _tname_match.group(1)
                    if _tname in _win_flash_names and _tname not in _win_flash_seen:
                        _win_flash_seen.add(_tname)
                        # keep the [bright]:[<tile>]:[<params>] part and replace the description
                        _params_re = re.compile(
                            r'^(\[bright\]:\[[^\]]+\]:\[[^\]]+\]):.*$'
                        )
                        _bcen = self._win_flash_color_words.get(
                            _tname, _BLOCK_COLOR_FALLBACK)
                        # the description includes the position from the position(...) parameter
                        _pm = re.search(r'position\((-?\d+)_(-?\d+)\)', en)
                        _at_en = f" at ({_pm.group(1)},{_pm.group(2)})" if _pm else ""
                        _en_summary = _params_re.sub(
                            rf"\1:The {_bcen} block{_at_en} blinks white during the win flash animation."
                            rf"|The {_bcen} Object{_at_en} blinks white.",
                            en, count=1,
                        )
                        _win_flash_entries.append(_en_summary)
                    continue
            # state(off) lines of the flashing blocks are per-frame only
            if (
                en.startswith("[bright]:")
                and "state(off)" in en
            ):
                _tname_match = re.match(r'^\[bright\]:\[([^\]]+)\]:', en)
                if _tname_match and _tname_match.group(1) in _win_flash_names:
                    continue

            # extend/shrink -> last line kept
            _es = re.match(r'(\[(?:extend|shrink)\]):\[(.+?)\]:', en)
            if _es:
                extent_last[(_es.group(1), _es.group(2))] = en
                continue

            # move -> chain [x1_start, y1_start, x2_end, y2_end, template]
            m = _RE_POS.fullmatch(en)
            if m and m.group(1) == "[move]":
                tgt = m.group(2)
                x1, y1 = int(m.group(4)), int(m.group(5))
                x2, y2 = int(m.group(6)), int(m.group(7))
                if tgt in move_chains:
                    mc = move_chains[tgt]
                    mc[2] = x2       # update end x
                    mc[3] = y2       # update end y
                    mc[4] = en       # update template
                else:
                    move_chains[tgt] = [x1, y1, x2, y2, en]
                    move_order.append(tgt)
                continue

            # other lines -> duplicates removed
            if en not in seen:
                seen.add(en)
                result_en.append(en)

        # move chains
        _RE_POS_SUB = re.compile(r'position\(-?\d+_-?\d+\)_\(-?\d+_-?\d+\)')
        for tgt in move_order:
            mc = move_chains[tgt]
            x1, y1, x2, y2, tmpl_en = mc
            # position from start to end
            en_out = _RE_POS_SUB.sub(f"position({x1}_{y1})_({x2}_{y2})", tmpl_en, count=1)
            # description
            en_out = re.sub(r'from \(\d+,\d+\) to \(\d+,\d+\)', f'from ({x1},{y1}) to ({x2},{y2})', en_out)
            result_en.append(en_out)

        # extend/shrink (last line)
        for en in extent_last.values():
            result_en.append(en)

        # win flash summary lines (one per block)
        for en in _win_flash_entries:
            result_en.append(en)

        # event lines (action log only)
        from gamesofts._action_log import compose_default_summary
        result_en = compose_default_summary(
            result_en, self._log_state._events
        )

        self.action_log = result_en

    def _bar_pixel_len(self, steps: int) -> int:
        """Fill width of the PROGRESS_BAR_ROW bar (same formula as render_interface):
        `fill_width = ceil(64 * steps / max_steps)`. A step change that keeps the same fill
        width is not logged.
        """
        total = self.vhzjwcpmk
        if total == 0:
            return 0
        s = steps
        if s < 0:
            s = 0
        if s > total:
            s = total
        # frame.shape[0] == 64 (width of the PROGRESS_BAR_ROW row)
        return math.ceil(64 * s / total)

    @staticmethod
    def _subject_words(spr) -> tuple[str, str]:
        """Subject of the description and subject of the anonymized description.

        A color_block is named by its drawn colour ("The green block"); the anonymized part
        replaces only the role word with Object and keeps the colour.
        """
        name = getattr(spr, "name", "")
        if name == "color_block" or name.startswith("color_block_"):
            cen = _block_color_words(spr)
            return (f"The {cen} block",
                    f"The {cen} Object")
        return name, "Object"

    def _post_step(self, before_sprites: dict, before_steps: int) -> None:
        """Log the differences of the frame into the step log and append the frame buffers.

        All lines go to the step log (per-frame log); the action log is built by
        _finalize_action_log() when the action is complete.

        - appear/disappear/move/rotate of sprites as [appear]/[disappear]/[move]/[rotate]
        - change of the remaining steps as [change]:[steps]
        - win and game over as event flags
        - all positions in 64x64 display coordinates (_to_display_xy())
        """
        after_sprites: dict[int, Sprite] = {id(spr): spr for spr in self.current_level.get_sprites()}

        # [extend]/[shrink] line computed from the segment positions
        if self._extend_emit_info:
            self._emit_extent_log_current(*self._extend_emit_info)
            self._extend_reemit = self._extend_emit_info
            self._extend_emit_info = None

        # suppression helpers
        # skewer_segment lines are suppressed during an extend/shrink animation
        def _is_segment_name(n: str) -> bool:
            return n == "skewer_segment" or n.startswith("skewer_segment_")
        # and in a frame where an undo extent change is logged as [extend]/[shrink]
        _suppress_seg = bool(getattr(self, "_extend_anim_active", False)
                             or getattr(self, "_undo_seg_suppress", False))
        self._undo_seg_suppress = False
        # drop_preview: its shape change is logged in step()/_apply_move() instead
        def _is_drop_preview(n: str) -> bool:
            return n == "drop_preview" or n.startswith("drop_preview_")
        # match_indicator: shown/hidden is logged as [bright]
        def _is_match_indicator(n: str) -> bool:
            return n == "match_indicator" or n.startswith("match_indicator_")

        # appear
        for spr_id, spr in after_sprites.items():
            b = before_sprites.get(spr_id)
            if (b is None and spr.is_visible) or (b is not None and not b["visible"] and spr.is_visible):
                if _suppress_seg and _is_segment_name(spr.name):
                    continue
                if _is_drop_preview(spr.name):
                    continue
                dx, dy, dw, dh = self._to_display_bbox(spr)
                if _is_match_indicator(spr.name):
                    # named "reference marker" with its position; a white 2x2 square appears
                    # on the block below it
                    self._log(f"[bright]:[{spr.name}]:[sname({spr.name});position({dx}_{dy});bbox({dw}_{dh});state(on)]:The reference marker at ({dx},{dy}) lights up as a white square.|The Object at ({dx},{dy}) lights up as a white square.")
                    continue
                _dn_en = _desc_display_name(spr.name)
                self._log(f"[appear]:[{spr.name}]:[sname({spr.name});position({dx}_{dy});bbox({dw}_{dh})]:{_dn_en} appears at ({dx},{dy}).|Object appears at ({dx},{dy}).")

        # disappear
        _arc_scale_d = min(64 // self.camera.width, 64 // self.camera.height)
        for spr_id, b in before_sprites.items():
            spr = after_sprites.get(spr_id)
            gone = spr is None and b["visible"]
            hid  = spr is not None and b["visible"] and not spr.is_visible
            if gone or hid:
                if _suppress_seg and _is_segment_name(b["name"]):
                    continue
                if _is_drop_preview(b["name"]):
                    continue
                bdx, bdy = self._to_display_xy(b["x"], b["y"])
                bdw = int(b.get("width", 0))  * _arc_scale_d
                bdh = int(b.get("height", 0)) * _arc_scale_d
                if _is_match_indicator(b["name"]):
                    # the white 2x2 square is no longer drawn and the block below it is visible
                    self._log(f"[bright]:[{b['name']}]:[sname({b['name']});position({bdx}_{bdy});bbox({bdw}_{bdh});state(off)]:The white square on the reference marker at ({bdx},{bdy}) is no longer drawn.|The white square on the Object at ({bdx},{bdy}) is no longer drawn.")
                    continue
                _dn_en = _desc_display_name(b["name"])
                self._log(f"[disappear]:[{b['name']}]:[sname({b['name']});position({bdx}_{bdy});bbox({bdw}_{bdh})]:{_dn_en} disappears from ({bdx},{bdy}).|Object disappears from ({bdx},{bdy}).")

        # moves and rotations: collect the candidates first
        _moved: list[tuple[int, dict, Sprite]] = []
        _rotated: list[tuple[int, dict, Sprite]] = []
        for spr_id, spr in after_sprites.items():
            if not spr.is_visible:
                continue
            b = before_sprites.get(spr_id)
            if b is None or not b["visible"]:
                continue
            if (spr.x, spr.y) != (b["x"], b["y"]):
                _moved.append((spr_id, b, spr))
            if spr.rotation != b["rotation"]:
                _rotated.append((spr_id, b, spr))

        # group move: one line when a skewer and all its segments move by the same offset
        _handled_ids: set[int] = set()
        _moved_id_set = {m[0] for m in _moved}

        for skewer, segs in self.mwfajkguqx.items():
            skewer_id = id(skewer)
            if skewer_id not in _moved_id_set:
                continue
            skewer_b = before_sprites.get(skewer_id)
            if skewer_b is None:
                continue
            delta_gx = skewer.x - skewer_b["x"]
            delta_gy = skewer.y - skewer_b["y"]

            group_ids = {skewer_id}
            all_same = True
            for seg in segs:
                seg_id = id(seg)
                seg_b = before_sprites.get(seg_id)
                if seg_b is None or seg_id not in _moved_id_set:
                    all_same = False
                    break
                if (seg.x - seg_b["x"], seg.y - seg_b["y"]) != (delta_gx, delta_gy):
                    all_same = False
                    break
                group_ids.add(seg_id)

            if all_same and len(group_ids) > 1:
                _handled_ids.update(group_ids)
                all_group = [skewer] + list(segs)
                a_min_x = min(s.x for s in all_group)
                a_min_y = min(s.y for s in all_group)
                a_max_x = max(s.x + s.width for s in all_group)
                a_max_y = max(s.y + s.height for s in all_group)
                b_min_x = a_min_x - delta_gx
                b_min_y = a_min_y - delta_gy
                gw = (a_max_x - a_min_x) * _arc_scale_d
                gh = (a_max_y - a_min_y) * _arc_scale_d
                gdx_b, gdy_b = self._to_display_xy(b_min_x, b_min_y)
                gdx_a, gdy_a = self._to_display_xy(a_min_x, a_min_y)
                sn = skewer.name
                _cen = _skewer_color_words(sn)
                self._log(
                    f"[move]:[{sn}]:[position({gdx_b}_{gdy_b})_({gdx_a}_{gdy_a});bbox({gw}_{gh})]:The {_cen} skewer moves from ({gdx_b},{gdy_b}) to ({gdx_a},{gdy_a}).|The {_cen} Object moves from ({gdx_b},{gdy_b}) to ({gdx_a},{gdy_a})."
                )

        # single moves (not part of a group)
        for spr_id, b, spr in _moved:
            if spr_id in _handled_ids:
                continue
            if _suppress_seg and _is_segment_name(spr.name):
                continue
            if _is_drop_preview(spr.name):
                continue
            bdx, bdy = self._to_display_xy(b["x"], b["y"])
            adx, ady, adw, adh = self._to_display_bbox(spr)
            # the subject is named by its drawn colour; the anonymized part keeps the colour
            _sen, _sec_en = self._subject_words(spr)
            self._log(f"[move]:[{spr.name}]:[sname({spr.name});position({bdx}_{bdy})_({adx}_{ady});bbox({adw}_{adh})]:{_sen} moves from ({bdx},{bdy}) to ({adx},{ady}).|{_sec_en} moves from ({bdx},{bdy}) to ({adx},{ady}).")

        # rotations
        for spr_id, b, spr in _rotated:
            _rdx, _rdy, _rdw, _rdh = self._to_display_bbox(spr)
            self._log(f"[rotate]:[{spr.name}]:[sname({spr.name});position({_rdx}_{_rdy});bbox({_rdw}_{_rdh});angle({b['rotation']})_({spr.rotation})]:{spr.name} at ({_rdx},{_rdy}) rotates from {b['rotation']}° to {spr.rotation}°.|Object at ({_rdx},{_rdy}) rotates from {b['rotation']}° to {spr.rotation}°.")

        # Stripe restyle: when undo reuses segment sprites, the stripes of a segment can change
        # while its position stays the same. No appear/disappear/move line covers this, so one
        # [change] line over the whole skewer body is logged per skewer, unless a [bright] line of
        # the same skewer (selection change) is already in this frame.
        for _skw, _segs in getattr(self, "mwfajkguqx", {}).items():
            _restyled = False
            _tones_before = _tones_after = 0
            for _seg in _segs:
                _sb = before_sprites.get(id(_seg))
                if _sb is None or not _sb.get("visible") or not _seg.is_visible:
                    continue
                if (_seg.x, _seg.y) != (_sb["x"], _sb["y"]):
                    continue
                _bpix = _sb.get("pixels")
                if _bpix is not None and not np.array_equal(np.asarray(_seg.pixels), _bpix):
                    _restyled = True
                    _tones_before = _count_tones(_bpix)
                    _tones_after  = _count_tones(_seg.pixels)
                    break
            if not _restyled:
                continue
            if any(l.startswith(f"[bright]:[{_skw.name}]:") for l in self._step_log):
                continue  # covered by the [bright] line of a selection change
            _sdx, _sdy, _sdw, _sdh = self._skewer_full_rect(_skw)
            _cen = _skewer_color_words(_skw.name)
            # the light and dark stripe colours of the body merge into one colour (the dashes
            # disappear) or split again; the line depends on the number of drawn colours
            if _tones_after < _tones_before:
                _en = (f"The dashes along the {_cen} skewer's body disappear and it becomes a plain bar."
                       f"|The dashes along the {_cen} Object's body disappear and it becomes a plain bar.")
            elif _tones_after > _tones_before:
                _en = (f"The dashes along the {_cen} skewer's body come back."
                       f"|The dashes along the {_cen} Object's body come back.")
            else:
                _en = (f"The dashes along the {_cen} skewer's body change shade."
                       f"|The dashes along the {_cen} Object's body change shade.")
            self._log(
                f"[change]:[{_skw.name}]:[sname({_skw.name});position({_sdx}_{_sdy});bbox({_sdw}_{_sdh})]:{_en}",
            )

        # remaining steps
        if before_steps != self.qiercdohl and self._bar_pixel_len(before_steps) != self._bar_pixel_len(self.qiercdohl):
            # The budget (196) is larger than the 64px bar, so the description gives the drawn
            # bar length (P->Q px); a budget of 64 or less gives the step counts.
            if self.vhzjwcpmk > 64:
                _rng_en_s = f"{self._bar_pixel_len(before_steps)}→{self._bar_pixel_len(self.qiercdohl)} px"
                _rng_en_e = _rng_anon = _rng_en_s
            else:
                _rng_en_s = f"{before_steps}→{self.qiercdohl} steps remain"
                _rng_en_e = f"{before_steps}→{self.qiercdohl} steps"
                _rng_anon = f"{before_steps}→{self.qiercdohl}"
            if self.qiercdohl < before_steps:
                self._log(f"[change]:[steps]:[sname(steps_remaining);count({before_steps})_({self.qiercdohl})]:The light-gray step bar near the bottom (y={PROGRESS_BAR_ROW}) shrinks from the right ({_rng_en_s}).|The light-gray Object near the bottom (y={PROGRESS_BAR_ROW}) shrinks from the right ({_rng_anon}).")
            else:
                self._log(f"[change]:[steps]:[sname(steps_remaining);count({before_steps})_({self.qiercdohl})]:The light-gray step bar near the bottom (y={PROGRESS_BAR_ROW}) extends to the right ({_rng_en_e}).|The light-gray Object near the bottom (y={PROGRESS_BAR_ROW}) extends to the right ({_rng_anon}).")

        # win (action log only: set with _set_event, added in _finalize_action_log)
        if getattr(self, "lgdrixfno", -1) == 0:
            self._set_event("win", {
                "en": "[win]:[game]:[]:For every pair of same-coloured skewers, the blocks on the upper skewer match the colours of the blocks on the skewer at the bottom one by one from their anchors, the level is cleared.|For every pair of same-coloured Objects, the Objects held by the upper one match the colours of the Objects held by the one at the bottom one by one from their anchors, the level is cleared.",
            })
            # the win flash itself is logged per block in step() as [bright] lines with state(flash)

        # game over (action log only)
        if self.qiercdohl == 0 and getattr(self, "lgdrixfno", -1) < 0:
            self._set_event("gameover", {
                "en": "[gameover]:[game]:[]:Step counter reached zero, game over.|The Object reached zero, game over.",
            })

        # clear the flag when the extend/shrink animation has ended
        if self._extend_anim_active and not self.ljprkjlji and not self.pzzwlsmdt:
            self._extend_anim_active = False
            self._extend_reemit = None

        # per-frame buffers
        if hasattr(self, "_frame_sprite_log"):
            self._frame_sprite_log.append(self.get_sprite_status())
        if hasattr(self, "_frame_nonsprite_log"):
            self._frame_nonsprite_log.append(self.get_nonsprite_status())
        self._log_state.snapshot_step()

        # When the action is complete, build the action log from the frame logs. _action_complete
        # is read directly because is_action_complete() is False in the last win flash step,
        # where complete_action() and next_level() are both called.
        if self._action_complete:
            self._finalize_action_log()

    def _skewer_extent_geom(self, active: Sprite):
        """Anchor (fixed end), tip (moving end), bbox, running direction and visible length of a
        skewer, from the sprite positions.

        Returns ((fdx, fdy), (tdx, tdy), (bdw, bdh), run_en, length), all in 64x64 display
        coordinates. length is the Manhattan distance between anchor and tip, i.e. the
        visible length of the skewer. The anchor does not move when the skewer extends or
        shrinks; "anchored at" in the descriptions refers to it.
        """
        segs = self.mwfajkguqx[active]
        rot  = active.rotation
        s    = STEP_SIZE
        last = segs[-1]

        # Anchor, tip and bbox per rotation. bbox is the signed vector from the tip to the
        # opposite corner of the rectangle (anchor - tip), so it is negative for skewers that run
        # right or down. run_en is the direction the skewer runs from its anchor, not the
        # direction of the change.
        if rot == 0:      # runs right
            from_x, from_y = active.x, active.y
            tip_x,  tip_y  = last.x + s, active.y
            bbox_w, bbox_h = from_x - tip_x, s
            run_en = "right"
        elif rot == 90:   # runs down
            from_x, from_y = active.x, active.y
            tip_x,  tip_y  = active.x, last.y + s
            bbox_w, bbox_h = s, from_y - tip_y
            run_en = "down"
        elif rot == 180:  # runs left
            from_x, from_y = active.x + s, active.y
            tip_x,  tip_y  = last.x, active.y
            bbox_w, bbox_h = from_x - tip_x, s
            run_en = "left"
        else:             # 270: runs up
            from_x, from_y = active.x, active.y + s
            tip_x,  tip_y  = active.x, last.y
            bbox_w, bbox_h = s, from_y - tip_y
            run_en = "up"

        fdx, fdy = self._to_display_xy(from_x, from_y)
        tdx, tdy = self._to_display_xy(tip_x,  tip_y)
        cam = self.camera
        arc_scale = min(64 // cam.width, 64 // cam.height)
        bdw = bbox_w * arc_scale
        bdh = bbox_h * arc_scale
        length = abs(fdx - tdx) + abs(fdy - tdy)
        return (fdx, fdy), (tdx, tdy), (bdw, bdh), run_en, length

    def _skewer_extent_len(self, active: Sprite) -> int:
        """Current visible length of the skewer (display px)."""
        return self._skewer_extent_geom(active)[4]

    def _emit_extent_log_current(self, active: Sprite, verb: str) -> None:
        """Log an [extend]/[shrink] line computed from the current segment positions.

        Called from _post_step and from the last animation frame, so the line uses the
        positions of that frame. The description gives the anchor, the running direction, the
        change (extends/shrinks) and the length p -> q.
        """
        (fdx, fdy), (tdx, tdy), (bdw, bdh), run_en, cur_len = \
            self._skewer_extent_geom(active)

        # length p before the change, recorded by _apply_move() / _undo()
        pre_len = getattr(self, "_pre_extent_len", {}).get(id(active))
        if pre_len is None:
            cam = self.camera
            _step_disp = STEP_SIZE * min(64 // cam.width, 64 // cam.height)
            pre_len = cur_len - _step_disp if verb == "extend" else cur_len + _step_disp

        sname = active.name
        _cen = _skewer_color_words(sname)
        _verb_en = "extends" if verb == "extend" else "shrinks"
        en_desc = (
            f"The {_cen} skewer, anchored at ({fdx},{fdy}) and running {run_en}, "
            f"{_verb_en} from length {pre_len} to {cur_len}."
            f"|The {_cen} Object, anchored at ({fdx},{fdy}) and running {run_en}, "
            f"{_verb_en} from length {pre_len} to {cur_len}."
        )
        _emit = self._log
        _emit(
            f"[{verb}]:[{sname}]:[sname({sname});position({fdx}_{fdy})_({tdx}_{tdy});bbox({bdw}_{bdh})]:{en_desc}"
        )

    def _skewer_full_rect(self, skewer: Sprite,
                          extra: tuple[int, int, int, int] | None = None
                          ) -> tuple[int, int, int, int]:
        """Display rectangle of the whole skewer (head and all segments, optionally joined with
        an extra rectangle)."""
        segs = self.mwfajkguqx.get(skewer) or []
        xs0 = [skewer.x] + [g.x for g in segs]
        ys0 = [skewer.y] + [g.y for g in segs]
        xs1 = [skewer.x + int(skewer.width)] + [g.x + int(g.width) for g in segs]
        ys1 = [skewer.y + int(skewer.height)] + [g.y + int(g.height) for g in segs]
        if extra is not None:
            ex, ey, ew, eh = extra
            xs0.append(ex); ys0.append(ey)
            xs1.append(ex + ew); ys1.append(ey + eh)
        gx0, gy0, gx1, gy1 = min(xs0), min(ys0), max(xs1), max(ys1)
        dx, dy = self._to_display_xy(gx0, gy0)
        cam = self.camera
        arc_scale = min(64 // cam.width, 64 // cam.height)
        return dx, dy, (gx1 - gx0) * arc_scale, (gy1 - gy0) * arc_scale

    def _apply_move(self) -> None:
        """Move the selected skewer according to the action.

        - forward: a new segment is added at the head -> [extend] line
        - backward: the tail segment is removed -> [shrink] line
        - sideways: the whole skewer moves along the rail -> [move] line
        """
        self.qiercdohl -= 1
        move_x, move_y = self._action_to_direction(self.action.id)
        dx, dy = (move_x * STEP_SIZE, move_y * STEP_SIZE)
        active = self.vzvypfsnt
        # visible length p before the change ("from length p to q")
        try:
            self._pre_extent_len = {id(active): self._skewer_extent_len(active)}
        except (IndexError, KeyError):
            self._pre_extent_len = {}
        base_dir_x, base_dir_y = ROTATION_TO_DIRECTION[active.rotation]
        sprites_to_move: set[Sprite] = set()

        if (move_x, move_y) == (base_dir_x, base_dir_y):
            # forward: add a segment unless the cell beyond the head segment is blocked
            if self._is_out_of_bounds(self.mwfajkguqx[active][-1], move_x, move_y):
                return
            for seg in self.mwfajkguqx[active]:
                self._collect_movable(seg, move_x, move_y, sprites_to_move)
            # new segment at the head, inserted at the front of the list
            new_seg = self._new_segment(active.rotation, active.x, active.y)
            new_seg.set_layer(1 if active.rotation in (0, 180) else 0)
            new_seg.color_remap(SEGMENT_INACTIVE_DIM, SEGMENT_ACTIVE_BRIGHT)
            new_seg.color_remap(SEGMENT_INACTIVE_DARK, SEGMENT_ACTIVE_DIM)
            self.current_level.add_sprite(new_seg.set_rotation(active.rotation))
            self.mwfajkguqx[active].insert(0, new_seg)
            # the skewer extends: _post_step logs [extend] from the segment positions and suppresses
            # the skewer_segment lines during the animation
            self._extend_emit_info = (active, "extend")
            self._extend_anim_active = True
        elif (move_x, move_y) == (-base_dir_x, -base_dir_y):
            # backward: a skewer with one segment does not shrink
            if len(self.mwfajkguqx[active]) == 1:
                return
            self.hadfnehqh = self.mwfajkguqx[active].pop(0)
            for seg in self.mwfajkguqx[active]:
                self._collect_movable(seg, move_x, move_y, sprites_to_move)
            # the skewer shrinks: _post_step logs [shrink] from the segment positions
            self._extend_emit_info = (active, "shrink")
            self._extend_anim_active = True
        elif self.current_level.get_sprite_at(active.x + 2 + dx // 2, active.y + 2 + dy // 2, "rail"):
            # sideways: move the whole skewer when the rail continues (logged as [move])
            for seg in self.mwfajkguqx[active]:
                if not self._collect_movable(seg, move_x, move_y, sprites_to_move):
                    return
            sprites_to_move.add(active)
        else:
            return

        # drop previews at the target blocks
        if self.pzzwlsmdt:
            for i, target in enumerate(self.pzzwlsmdt):
                preview = self.rztawzist[i]
                preview.set_position(target.x, target.y)
                preview.set_visible(True).color_remap(None, target.pixels[1, 1])
                preview.set_rotation(0 if move_x != 0 else 90)
            # blocks with a drop preview look stretched
            for _block in self.pzzwlsmdt:
                _bx, _by, _bw, _bh = self._to_display_bbox(_block)
                _sen, _cen2 = self._subject_words(_block)
                self._log(
                    f"[change]:[{_block.name}]:[position({_bx}_{_by});bbox({_bw}_{_bh});shape(normal)_(extended)]:{_sen} at ({_bx},{_by}) appears to stretch as the skewer pushes through.|{_cen2} at ({_bx},{_by}) appears to stretch."
                )

        # start the animation of the sprites to move
        if sprites_to_move:
            for spr in sprites_to_move:
                self.ljprkjlji.append((spr, (spr.x + dx, spr.y + dy)))
            self._animate_sprites()

    def _animate_sprites(self) -> None:
        """Move the sprites in ljprkjlji by 3px per frame towards their targets."""
        for spr, (target_x, target_y) in self.ljprkjlji:
            dx, dy = (target_x - spr.x, target_y - spr.y)
            spr.move(3 * np.sign(dx), 3 * np.sign(dy))
            # the drop preview follows its block
            if spr in self.pzzwlsmdt:
                index = self.pzzwlsmdt.index(spr)
                self.rztawzist[index].set_position(spr.x, spr.y)

    def _select_skewer(self, target: Sprite, initial: bool = False) -> None:
        """Select a skewer and update the highlight colours.

        Parameters
        ----------
        target  : skewer to select (upper skewer).
        initial : True to skip the deselection of the previous skewer.

        One [bright] line is logged per skewer head of the pair (upper and lower); the
        segments are covered by the line of their skewer.
        """
        def _emit_skewer_bright(skewer: Sprite, state_en: str,
                                  desc_kind_en: str) -> None:
            """Log one [bright] line for a skewer.

            The bbox is the union of the head and its visible segments, since the highlight
            colours change on the whole body. The anonymized part states only the visible
            change (highlight on/off).
            """
            _dx, _dy, _dw, _dh = self._to_display_bbox(skewer)
            _x2, _y2 = _dx + _dw, _dy + _dh
            for _seg in self.mwfajkguqx.get(skewer, []):
                if not _seg.is_visible:
                    continue
                _sx, _sy, _sw, _sh = self._to_display_bbox(_seg)
                _dx, _dy = min(_dx, _sx), min(_dy, _sy)
                _x2, _y2 = max(_x2, _sx + _sw), max(_y2, _sy + _sh)
            _dw, _dh = _x2 - _dx, _y2 - _dy
            if state_en == "selected":
                _sec_en = "lights up as a highlight"
            else:
                _sec_en = "turns off its highlight"
            _dn_en = _desc_display_name(skewer.name)
            self._log(
                f"[bright]:[{skewer.name}]:[sname({skewer.name});position({_dx}_{_dy});bbox({_dw}_{_dh});state({state_en})]:"
                f"{_dn_en} at ({_dx},{_dy}) {desc_kind_en}.|Object at ({_dx},{_dy}) {_sec_en}.",
            )

        if not initial and self.vzvypfsnt:
            # previous skewer pair back to the unselected colours (WHITE -> DARK_GRAY)
            old_active = self.vzvypfsnt
            for skewer in (old_active, self.xpmcmtbcv.get(old_active)):
                if not skewer:
                    continue
                skewer.color_remap(SKEWER_ACTIVE_BORDER, SKEWER_DEFAULT_BORDER)
                for seg in self.mwfajkguqx[skewer]:
                    seg.color_remap(SEGMENT_ACTIVE_DIM, SEGMENT_INACTIVE_DARK)
                    seg.color_remap(SEGMENT_ACTIVE_BRIGHT, SEGMENT_INACTIVE_DIM)
            # [bright] off for both heads of the previous pair
            for sk in (old_active, self.xpmcmtbcv.get(old_active)):
                if sk:
                    _emit_skewer_bright(
                        sk, "off",
                        "is deselected and its highlight turns off",
                    )

        # highlight colours for the new skewer pair (DARK_GRAY -> WHITE)
        self.vzvypfsnt = target
        for skewer in (self.vzvypfsnt, self.xpmcmtbcv.get(self.vzvypfsnt)):
            if not skewer:
                continue
            skewer.color_remap(SKEWER_DEFAULT_BORDER, SKEWER_ACTIVE_BORDER)
            for seg in self.mwfajkguqx[skewer]:
                seg.color_remap(SEGMENT_INACTIVE_DIM, SEGMENT_ACTIVE_BRIGHT)
                seg.color_remap(SEGMENT_INACTIVE_DARK, SEGMENT_ACTIVE_DIM)
        if not initial:
            # [bright] selected for both heads of the new pair
            for sk in (target, self.xpmcmtbcv.get(target)):
                if sk:
                    _emit_skewer_bright(
                        sk, "selected",
                        "is selected and highlighted",
                    )

    def _check_win_and_update_indicators(self) -> bool:
        """Check the colours of all skewer pairs and update the match indicators.

        The color blocks at the segment positions of each skewer are stored in vjfbwggsd.
        An indicator is shown where the pair has the same colour.

        Returns
        -------
        bool
            True when all skewer pairs match at every position.
        """
        # color blocks at the segment positions of each skewer
        for skewer, segs in self.mwfajkguqx.items():
            self.vjfbwggsd[skewer].clear()
            for seg in segs:
                block = self._find_color_block_at(seg.x, seg.y)
                if block:
                    self.vjfbwggsd[skewer].append(block)

        all_matched = True
        for top_skewer, bottom_skewer in self.xpmcmtbcv.items():
            for i, indicator in enumerate(self.jdojcthkf[bottom_skewer]):
                if i >= len(self.vjfbwggsd[top_skewer]):
                    # the upper skewer holds fewer blocks
                    indicator.set_visible(False)
                    all_matched = False
                elif (
                    self.vjfbwggsd[top_skewer][i].pixels[1, 1]
                    == self.vjfbwggsd[bottom_skewer][i].pixels[1, 1]
                ):
                    # same colour: show the indicator
                    indicator.set_visible(True)
                else:
                    # different colour: hide the indicator
                    indicator.set_visible(False)
                    all_matched = False
        return all_matched

    def _save_undo_state(self) -> None:
        """Save the skewer and block positions and the segment counts to the undo history."""
        snapshot: list[tuple[Sprite, int, int, int]] = []
        for skewer, segs in self.mwfajkguqx.items():
            snapshot.append((skewer, skewer.x, skewer.y, len(segs)))
        for block in self.vbelzuaian:
            snapshot.append((block, block.x, block.y, 0))
        self.seghobzez.append(snapshot)

    def _undo(self) -> None:
        """Restore the previous undo snapshot.

        - Segments that stay are reused.
        - Only the net added or removed segments are created or removed.
        - New segments of the selected pair get the selected colours.
        """
        self._undo_seg_suppress = False
        if len(self.seghobzez) < 2:
            return
        # visible lengths p before the restore (taken before the positions are set)
        _pre = {}
        for _s in self.mwfajkguqx:
            try:
                _pre[id(_s)] = self._skewer_extent_len(_s)
            except (IndexError, KeyError):
                pass
        self._pre_extent_len = _pre
        self.seghobzez.pop()  # drop the current state
        snapshot = self.seghobzez[-1]

        # extent changes of an undo are logged as [extend]/[shrink]; _post_step suppresses the
        # appear/disappear lines of the segments in that frame
        _undo_extent: list[tuple[Sprite, str]] = []

        # Only segments created by the undo get the selected colours (same remap as when a
        # skewer extends); existing segments keep their colours.
        _active_pair = {
            id(_s) for _s in (self.vzvypfsnt, self.xpmcmtbcv.get(self.vzvypfsnt))
            if _s is not None
        }

        # restore positions and segments from the snapshot; existing segments are reused from
        # the front, so no disappear/appear pair is made at the same position
        for spr, x, y, seg_count in snapshot:
            spr.set_position(x, y)
            if "skewer" in spr.tags:
                dir_x, dir_y = ROTATION_TO_DIRECTION[spr.rotation]
                dx, dy = (dir_x * STEP_SIZE, dir_y * STEP_SIZE)
                segs = self.mwfajkguqx[spr]
                _before_count = len(segs)
                if seg_count < _before_count:
                    _undo_extent.append((spr, "shrink"))
                elif seg_count > _before_count:
                    _undo_extent.append((spr, "extend"))
                for i, seg in enumerate(segs[:seg_count]):
                    seg.set_position(spr.x + i * dx, spr.y + i * dy)
                for seg in segs[seg_count:]:
                    self.current_level.remove_sprite(seg)
                del segs[seg_count:]
                for i in range(len(segs), seg_count):
                    seg = self._new_segment(spr.rotation, spr.x + i * dx, spr.y + i * dy)
                    seg.set_layer(1 if spr.rotation in (0, 180) else 0)
                    if id(spr) in _active_pair:
                        # a new clone has the unselected colours; remap it for the selected
                        # pair in the same order as when a skewer extends
                        seg.color_remap(SEGMENT_INACTIVE_DIM, SEGMENT_ACTIVE_BRIGHT)
                        seg.color_remap(SEGMENT_INACTIVE_DARK, SEGMENT_ACTIVE_DIM)
                    self.current_level.add_sprite(seg)
                    segs.append(seg)

        # the selected skewer does not change on undo, so existing segments keep their colours
        self._check_win_and_update_indicators()

        # [extend]/[shrink] lines of the extent changes
        if _undo_extent:
            self._undo_seg_suppress = True
            for _skw, _verb in _undo_extent:
                self._emit_extent_log_current(_skw, _verb)

    def _new_segment(self, rotation: int, x: int, y: int) -> Sprite:
        """New segment sprite with a unique name."""
        self._runtime_segment_serial += 1
        return (
            sprites["skewer_segment"].clone()
            .set_name(f"skewer_segment_runtime_{self._runtime_segment_serial}")
            .set_rotation(rotation)
            .set_position(x, y)
        )

    def _collect_movable(
        self,
        sprite: Sprite,
        dir_x: int,
        dir_y: int,
        result: set[Sprite],
        exclude: Sprite | None = None,
    ) -> bool:
        """Check whether a sprite can move; if so, add it to result.

        Color blocks in the way are checked recursively. A collision or a boundary
        violation returns False and cancels the move.

        Parameters
        ----------
        sprite  : sprite to check.
        dir_x   : x direction (-1, 0, 1).
        dir_y   : y direction (-1, 0, 1).
        result  : set of sprites to move (updated).
        exclude : sprite ignored in the collision check (e.g. the calling segment).

        Returns
        -------
        bool
            True if the sprite can move.
        """
        if sprite in result:
            return True
        # segments are recognised by tag, since their names get numeric suffixes in on_set_level
        is_segment = "skewer_segment" in sprite.tags
        # boundary and obstacle check
        if self._is_out_of_bounds(sprite, dir_x, dir_y):
            if not (
                is_segment
                and (
                    ROTATION_TO_DIRECTION[sprite.rotation] == (-dir_x, -dir_y)
                    or self._is_out_of_bounds(sprite, 0, 0)
                )
            ):
                return False
        dx, dy = (dir_x * STEP_SIZE, dir_y * STEP_SIZE)

        if is_segment:
            # check the color blocks at the segment position and at the target position
            for offset_x, offset_y in ((0, 0), (dx, dy)):
                block = self._find_color_block_at(sprite.x + offset_x, sprite.y + offset_y)
                if block:
                    seg_dir_x, _ = ROTATION_TO_DIRECTION[sprite.rotation]
                    if self._collect_movable(block, dir_x, dir_y, result, exclude=sprite):
                        result.add(block)
                    elif (seg_dir_x == 0) != (dir_x == 0):
                        return False
                    elif not self._find_segment_at(block.x, block.y, dir_x != 0):
                        self.pzzwlsmdt.append(block)
        else:
            # check the segments at the block position and at the target position
            is_horiz = dir_x != 0
            for offset_x, offset_y in ((0, 0), (dx, dy)):
                seg = self._find_segment_at(
                    sprite.x + offset_x,
                    sprite.y + offset_y,
                    not is_horiz,
                    exclude=exclude,
                )
                if seg:
                    seg_dir_x, _ = ROTATION_TO_DIRECTION[seg.rotation]
                    if (seg_dir_x == 0) != (dir_x == 0):
                        return False
            # a color block at the target position is checked recursively
            next_block = self._find_color_block_at(sprite.x + dx, sprite.y + dy)
            if next_block and not self._collect_movable(next_block, dir_x, dir_y, result):
                return False
            # drop: no segment at the current position and a segment at the target position
            if (
                not self._find_segment_at(sprite.x, sprite.y, is_horiz)
                and self._find_segment_at(sprite.x + dx, sprite.y + dy, is_horiz)
            ):
                self.pzzwlsmdt.append(sprite)

        # add a drop_preview sprite when the pool is too small
        if len(self.pzzwlsmdt) > len(self.rztawzist):
            self.rztawzist.append(sprites["drop_preview"].clone().set_visible(False))
            self.current_level.add_sprite(self.rztawzist[-1])

        result.add(sprite)
        return True

    def _find_color_block_at(self, x: int, y: int) -> Sprite | None:
        """Color block at the given position, or None."""
        for block in self.vbelzuaian:
            if block.x == x and block.y == y:
                return block
        return None

    def _find_segment_at(
        self,
        x: int,
        y: int,
        is_horizontal: bool,
        exclude: Sprite | None = None,
    ) -> Sprite | None:
        """skewer_segment sprite at the given position, or None.

        Parameters
        ----------
        x, y          : position.
        is_horizontal : True for horizontal segments only (rotation 0 or 180), else vertical.
        exclude       : sprite to skip (e.g. the sprite itself).

        Segments are queried by tag, since their names get numeric suffixes in on_set_level.
        """
        for seg in self.current_level.get_sprites_by_tag("skewer_segment"):
            if seg == exclude:
                continue
            if seg.x == x and seg.y == y and (is_horizontal == (seg.rotation in (0, 180))):
                return seg
        return None

    def _is_out_of_bounds(self, sprite: Sprite, dir_x: int, dir_y: int) -> bool:
        """Check whether a sprite moving in direction (dir_x, dir_y) hits a boundary or an obstacle.

        Returns
        -------
        bool
            True on a collision (outside the platform or a wall block).
        """
        dx, dy = (dir_x * STEP_SIZE, dir_y * STEP_SIZE)
        # right and bottom edges of the platform
        platform_right  = self.lqwkgffeb.x + self.lqwkgffeb.pixels.shape[1] * STEP_SIZE
        platform_bottom = self.lqwkgffeb.y + self.lqwkgffeb.pixels.shape[0] * STEP_SIZE
        x, y = (sprite.x + dx, sprite.y + dy)
        # outside the platform
        if x < self.lqwkgffeb.x or x + sprite.width > platform_right:
            return True
        if y < self.lqwkgffeb.y or y + sprite.height > platform_bottom:
            return True
        # wall block
        if self.current_level.get_sprite_at(x, y, "wall_block"):
            return True
        return False

    def _action_to_direction(self, action: GameAction) -> tuple[int, int]:
        """GameAction -> (dx, dy) direction vector.

        Returns
        -------
        tuple[int, int]
            (dx, dy) direction (values -1, 0 or 1).
        """
        if action == GameAction.ACTION1:
            return (0, -1)
        elif action == GameAction.ACTION2:
            return (0, 1)
        elif action == GameAction.ACTION3:
            return (-1, 0)
        elif action == GameAction.ACTION4:
            return (1, 0)
        return (0, 0)

    def _get_hidden_state(self) -> np.ndarray:
        """Hidden state for arcengine: remaining steps and the move mode flag."""
        return np.array([self.qiercdohl, self.xsoixcero])

    def _get_valid_actions(self) -> list[ActionInput]:
        """Valid actions.

        In move mode (xsoixcero=True) only the directional actions; otherwise also clicks on
        the other selectable skewers.
        """
        direction_actions = [
            ActionInput(id=action)
            for action in (
                GameAction.ACTION1,
                GameAction.ACTION2,
                GameAction.ACTION3,
                GameAction.ACTION4,
            )
        ]
        if self.xsoixcero:
            return direction_actions

        # skewer selection: clicks on the selectable skewers other than the selected one
        click_actions = []
        for top_skewer in self.xpmcmtbcv.keys():
            if top_skewer != self.vzvypfsnt and not top_skewer.name.startswith("wallBase"):
                click_actions.append(
                    ActionInput(
                        id=GameAction.ACTION6,
                        data={"x": top_skewer.x + 2, "y": top_skewer.y + 2},
                    )
                )
        return direction_actions + click_actions

    # Log state: _step_log / _frame_action_logs delegate to ActionLogState; action_log is a
    # plain attribute written by _finalize_action_log().
    @property
    def _step_log(self) -> list[str]:
        return self._log_state._step_log
    @_step_log.setter
    def _step_log(self, value: list[str]) -> None:
        self._log_state._step_log = value

    @property
    def _frame_action_logs(self) -> list[list[str]]:
        return self._log_state._frames
    @_frame_action_logs.setter
    def _frame_action_logs(self, value: list[list[str]]) -> None:
        self._log_state._frames = value

    def reset_logs(self) -> None:
        self._log_state.reset()
        self.action_log    = []

    def get_action_log_frame(self) -> list[list[str]]:
        return self._log_state.get_frame_logs()

    def get_action_log(self) -> list[str]:
        """Action log of the last action.

        _finalize_action_log() is called again here so that the log right after loading
        (no step() yet) also contains the initial_layout event set in on_set_level. The
        [reset] line is added by compose_default_summary().
        """
        self._finalize_action_log()
        return list(self.action_log)

    def get_sprite_status(self) -> list[dict]:
        """Status of the visible sprites (sprite_status of the session record).

        Each item: { spr_id, name, label, tags, x, y, width, height, rotation }

        spr_id: id(spr), stable while the sprite exists; the front end uses it as the key of
                its checkbox state.
        """
        result = []
        for spr in self.current_level.get_sprites():
            if not spr.is_visible:
                continue
            tags = list(spr._tags) if spr._tags else []
            label = next(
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

    def get_nonsprite_status(self) -> list[dict]:
        """Status of the non-sprite UI elements drawn directly (nonsprite_status of the session record).

        Each item: { name, label, value, max, x, y, width, height }

        - remaining step bar: one item (row y=PROGRESS_BAR_ROW)
        """
        result = []
        # remaining step bar
        result.append({
            "name":     "steps_remaining",
            "label":    "Steps Remaining",
            "value":    self.qiercdohl,
            "max":      self.vhzjwcpmk,
            "x":        0, "y":      PROGRESS_BAR_ROW,
            "width":    64, "height": 1,
        })
        return result

    def get_game_knowledge(self) -> dict:
        """Return GAME_KNOWLEDGE (the description of the game; not sent to the agents or the judges)."""
        return GAME_KNOWLEDGE
