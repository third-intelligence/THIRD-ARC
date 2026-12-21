"""
m0r0.py  --  M0r0 (Mirror Orb Puzzle)
======================================
A puzzle in which orbs move in mirrored directions and each pair has to be made to overlap.

Overview
--------
- The screen holds two or more orbs (light-blue 1x1 sprites) in a "normal" pair and a
  "mirror" pair.
- ACTION1-4 (up/down/left/right) move all orbs at the same time; the direction is flipped
  per orb:
    orb-normal-left  -> as input
    orb-normal-right -> horizontal flip
    orb-mirror-left  -> vertical flip
    orb-mirror-right -> horizontal and vertical flip
- When two orbs reach the same cell they match and are set to INTANGIBLE. An INTANGIBLE
  sprite stays visible but cannot be collided with, so the two orbs overlap and look like
  one square. Matched orbs no longer respond to input.
- When every orb pair overlaps, the next level starts.
- ACTION6 (click) selects a token (blue dot); the direction keys then move only that token,
  one cell at a time. A move into a maze wall or a barrier is cancelled.
- The game is lost when the step count exceeds 150.

Sprites
-------
  orb          : light-blue (10) 1x1 cell, the main object controlled by the player.
                 "normal" and "mirror" pairs move differently along x and y.
  token        : blue (9) 1x1 cell; selected by click and moved with the direction keys.
                 Stopped by barriers and obstacle-tagged sprites.
  maze_wall    : maze wall sprite of white (0) and transparent (-1) pixels; blocks orbs
                 and tokens.
  barrier      : coloured vertical 3-cell sprite (purple/green/orange); removed while an
                 orb is on the matching sensor.
  sensor       : coloured 1x1 sprite; an orb on it removes the matching barrier.
  trap         : red (8) 1x1 cell; an orb on it starts a flash, after which all clickable
                 sprites return to their initial positions.

Tags
----
  maze_wall  : maze wall
  obstacle   : obstacle that stops tokens
  normal_mode: tag of the orbs of the "normal" pair
  sys_click  : clickable sprite (reserved engine tag)
  trap       : trap tile

Coordinates
-----------
- Grid coordinates (x, y) with (0,0) at the top left.

Level data keys
---------------
  "npwxa" : [color1, color2] the two background colours.
"""

import numpy as np
from arcengine import (
    ARCBaseGame,
    Camera,
    GameAction,
    InteractionMode,
    Level,
    RenderableUserDisplay,
    Sprite,
)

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

# Colour palette (index -> colour info)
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
    "sys_click":   "Clickable",
    "maze_wall":   "Maze Wall",
    "obstacle":    "Obstacle",
    "normal_mode": "Normal Mode Orb",
    "trap":        "Trap Tile",
    # entries matched by sprite name
    "token":                "Token",
    "token-blue":           "Blue Token",
    "token-yellow":         "Yellow Token",
    "barrier-purple":       "Barrier (Purple)",
    "barrier-green":        "Barrier (Green)",
    "barrier-orange":       "Barrier (Orange)",
    "sensor-purple":        "Sensor (Purple)",
    "sensor-green":         "Sensor (Green)",
    "sensor-orange":        "Sensor (Orange)",
    "orb-normal-left":      "Orb (Normal Left)",
    "orb-normal-right":     "Orb (Normal Right)",
    "orb-mirror-left":      "Orb (Mirror Left)",
    "orb-mirror-right":     "Orb (Mirror Right)",
}

# Names used in the GT descriptions: sprite name -> (target, label).
# The target is a cross-game ID and stays fixed; only the label in the description
# differs, so the targets are listed here instead of being derived from TAG_DISPLAY_NAMES.
# Orbs: the orb that moves in the input direction (orb-normal-left) is the main player,
# the other orbs are sub players. Tokens are called small blocks; the colour
# (yellow/blue) shows the selection state and stays in the label.
_DISPLAY_LABELS: dict[str, tuple[str, str]] = {
    "orb-normal-left":  ("orb_normal_left",  "The main player"),
    "orb-normal-right": ("orb_normal_right", "The sub player"),
    "orb-mirror-left":  ("orb_mirror_left",  "The sub player"),
    "orb-mirror-right": ("orb_mirror_right", "The sub player"),
    "token":            ("token",            "The small block"),
    "token-yellow":     ("yellow_token",     "The yellow small block"),
    "token-blue":       ("blue_token",       "The blue small block"),
}

# Sprite definitions
# sprite name = dict key = name= field
sprites = {
    # Token: blue (9) 1x1 cell. Selected by click, moved with the direction keys.
    # The obstacle tag gives it a collision check separate from the maze walls.
    "token": Sprite(
        pixels=[
            [BLUE],
        ],
        name="token",
        visible=True,
        collidable=True,
        tags=["sys_click", "obstacle"],
    ),
    # Barrier (purple): vertical 3 cells, purple (15). Removed while an orb is on the matching sensor.
    "barrier-purple": Sprite(
        pixels=[
            [PURPLE],
            [PURPLE],
            [PURPLE],
        ],
        name="barrier-purple",
        visible=True,
        collidable=True,
    ),
    # Barrier (green): vertical 3 cells, green (14).
    "barrier-green": Sprite(
        pixels=[
            [GREEN],
            [GREEN],
            [GREEN],
        ],
        name="barrier-green",
        visible=True,
        collidable=True,
    ),
    # Barrier (orange): vertical 3 cells, orange (12).
    "barrier-orange": Sprite(
        pixels=[
            [ORANGE],
            [ORANGE],
            [ORANGE],
        ],
        name="barrier-orange",
        visible=True,
        collidable=True,
    ),
    # Sensor (purple): 1x1 cell, purple (15). An orb on it removes barrier-purple.
    "sensor-purple": Sprite(
        pixels=[
            [PURPLE],
        ],
        name="sensor-purple",
        visible=True,
        collidable=True,
    ),
    # Sensor (green): 1x1 cell, green (14).
    "sensor-green": Sprite(
        pixels=[
            [GREEN],
        ],
        name="sensor-green",
        visible=True,
        collidable=True,
    ),
    # Sensor (orange): 1x1 cell, orange (12).
    "sensor-orange": Sprite(
        pixels=[
            [ORANGE],
        ],
        name="sensor-orange",
        visible=True,
        collidable=True,
    ),
    # Maze wall (Level1): 13x13 maze pattern. White (0) walls, transparent (-1) paths.
    "maze-Level1": Sprite(
        pixels=[
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, -1, 0, 0, 0, 0, -1, -1, -1, -1, -1, 0],
            [0, -1, -1, -1, 0, -1, -1, -1, 0, 0, 0, -1, 0],
            [0, -1, 0, -1, 0, -1, 0, 0, 0, -1, 0, -1, 0],
            [0, -1, 0, -1, 0, -1, 0, -1, -1, -1, -1, -1, 0],
            [0, -1, 0, -1, -1, -1, 0, -1, 0, 0, 0, 0, 0],
            [0, -1, 0, 0, 0, 0, 0, -1, -1, -1, -1, -1, 0],
            [-1, -1, -1, -1, -1, -1, 0, 0, 0, 0, -1, -1, 0],
            [0, 0, 0, 0, 0, -1, 0, -1, -1, 0, -1, 0, 0],
            [0, 0, -1, -1, -1, -1, 0, -1, -1, -1, -1, -1, 0],
            [0, 0, -1, -1, -1, -1, 0, -1, -1, -1, -1, -1, 0],
            [0, 0, -1, -1, -1, -1, 0, -1, -1, -1, -1, -1, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ],
        name="maze-Level1",
        visible=True,
        collidable=True,
        tags=["maze_wall"],
    ),
    # Maze wall (Level2): 15x15 maze pattern.
    "maze-Level2": Sprite(
        pixels=[
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [0, 0, 0, -1, -1, -1, 0, 0, 0, 0, -1, -1, -1, 0, 0],
            [-1, -1, -1, -1, -1, -1, -1, 0, -1, -1, -1, -1, -1, -1, -1],
            [-1, -1, -1, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1, 0],
            [-1, -1, -1, -1, -1, -1, -1, 0, -1, -1, -1, -1, -1, -1, -1],
            [0, 0, -1, -1, -1, 0, 0, 0, 0, 0, -1, -1, -1, 0, 0],
            [-1, -1, -1, -1, -1, -1, -1, 0, -1, -1, -1, -1, -1, -1, -1],
            [-1, -1, -1, 0, -1, -1, -1, 0, -1, -1, -1, -1, -1, -1, -1],
            [-1, -1, -1, -1, -1, -1, -1, 0, -1, -1, -1, -1, -1, -1, -1],
            [-1, -1, -1, -1, -1, -1, -1, 0, -1, -1, -1, -1, -1, -1, -1],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ],
        name="maze-Level2",
        visible=True,
        collidable=True,
        tags=["maze_wall"],
    ),
    # Maze wall (Level3): 16x16 maze pattern.
    "maze-Level3": Sprite(
        pixels=[
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, -1, 0],
            [0, 0, 0, -1, -1, -1, 0, 0, 0, 0, -1, -1, -1, -1, -1, 0],
            [0, 0, -1, -1, -1, -1, -1, -1, -1, 0, -1, 0, 0, 0, 0, 0],
            [0, 0, 0, -1, -1, -1, 0, 0, -1, 0, -1, 0, -1, -1, -1, -1],
            [-1, -1, -1, -1, -1, -1, 0, 0, 0, 0, -1, 0, 0, -1, 0, 0],
            [-1, -1, -1, -1, -1, 0, 0, 0, 0, -1, -1, -1, -1, -1, 0, -1],
            [-1, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1, -1, 0, 0, 0, -1],
            [-1, -1, -1, -1, 0, -1, -1, -1, -1, -1, -1, 0, 0, -1, -1, -1],
            [-1, -1, -1, 0, 0, -1, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1],
            [-1, -1, -1, 0, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1, -1, -1],
            [-1, 0, 0, 0, -1, -1, -1, 0, 0, -1, -1, -1, -1, 0, 0, -1],
            [-1, -1, -1, -1, -1, -1, -1, 0, 0, 0, -1, -1, -1, 0, 0, 0],
            [0, 0, 0, -1, -1, -1, -1, 0, 0, 0, -1, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, -1, -1, 0, 0, 0, -1, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ],
        name="maze-Level3",
        visible=True,
        collidable=True,
        tags=["maze_wall"],
    ),
    # Maze wall (Level4): 16x16 maze pattern.
    "maze-Level4": Sprite(
        pixels=[
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, -1, 0, 0, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1, -1, 0],
            [0, -1, -1, 0, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1, -1, 0],
            [0, 0, -1, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0],
            [0, 0, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1, 0, -1, 0, 0],
            [0, 0, -1, -1, -1, 0, -1, -1, -1, -1, -1, -1, 0, -1, 0, 0],
            [0, 0, -1, -1, -1, 0, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0],
            [0, -1, -1, -1, 0, 0, -1, 0, 0, -1, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, -1, -1, 0, 0, -1, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0],
            [0, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0],
            [0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0],
            [0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0],
            [0, -1, -1, 0, -1, -1, -1, 0, 0, -1, -1, -1, 0, -1, -1, 0],
            [0, -1, 0, 0, -1, -1, -1, 0, 0, -1, -1, -1, 0, -1, -1, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ],
        name="maze-Level4",
        visible=True,
        collidable=True,
        tags=["maze_wall"],
    ),
    # Maze wall (Level5): 16x16 maze pattern.
    "maze-Level5": Sprite(
        pixels=[
            [0, 0, -1, -1, 0, 0, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0],
            [0, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1, 0],
            [-1, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [-1, -1, -1, -1, 0, 0, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1],
            [-1, -1, 0, 0, 0, -1, -1, -1, -1, -1, 0, 0, 0, 0, -1, -1],
            [-1, 0, 0, 0, -1, -1, -1, -1, -1, -1, 0, 0, 0, -1, -1, -1],
            [-1, -1, -1, -1, -1, -1, 0, -1, -1, -1, -1, 0, 0, -1, -1, -1],
            [-1, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, -1, -1],
            [0, 0, 0, 0, 0, 0, 0, -1, -1, -1, 0, 0, 0, 0, -1, -1],
            [0, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1, 0, 0, -1, -1],
            [0, -1, -1, -1, -1, -1, 0, -1, -1, -1, -1, -1, 0, 0, -1, -1],
            [0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, -1, -1, 0],
            [0, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, -1, -1, -1, 0],
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, -1, -1, -1, -1, 0],
            [-1, -1, -1, -1, -1, -1, 0, -1, 0, 0, 0, -1, -1, -1, -1, 0],
            [-1, -1, -1, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, -1, 0, 0],
        ],
        name="maze-Level5",
        visible=True,
        collidable=True,
        tags=["maze_wall"],
    ),
    # Maze wall (Level6): 11x11 maze pattern (small).
    "maze-Level6": Sprite(
        pixels=[
            [0, 0, -1, -1, -1, 0, -1, -1, -1, -1, 0],
            [0, -1, -1, -1, -1, 0, -1, -1, -1, -1, 0],
            [0, -1, -1, -1, -1, 0, -1, -1, -1, -1, 0],
            [0, -1, -1, 0, 0, 0, 0, -1, -1, -1, 0],
            [0, -1, 0, 0, 0, 0, 0, 0, -1, 0, 0],
            [0, -1, 0, 0, 0, 0, 0, 0, -1, 0, 0],
            [0, -1, -1, 0, 0, 0, 0, 0, -1, -1, 0],
            [0, -1, -1, -1, 0, 0, 0, -1, -1, -1, 0],
            [0, -1, -1, -1, -1, 0, -1, -1, -1, 0, 0],
            [0, 0, -1, -1, -1, -1, -1, -1, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ],
        name="maze-Level6",
        visible=True,
        collidable=True,
        tags=["maze_wall"],
    ),
    # Maze wall (Level7): 11x11 maze pattern (symmetric).
    "maze-Level7": Sprite(
        pixels=[
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0],
            [0, -1, -1, -1, 0, 0, 0, -1, -1, -1, 0],
            [0, -1, -1, -1, 0, 0, 0, -1, -1, -1, 0],
            [0, 0, 0, 0, 0, 0, 0, -1, -1, -1, 0],
            [0, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0],
            [0, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0],
            [0, -1, -1, -1, 0, 0, 0, -1, -1, -1, 0],
            [0, -1, -1, -1, 0, 0, 0, -1, -1, -1, 0],
            [0, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ],
        name="maze-Level7",
        visible=True,
        collidable=True,
        tags=["maze_wall"],
    ),
    # Maze wall (Level8): 14x14 maze pattern.
    "maze-Level8": Sprite(
        pixels=[
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [-1, -1, -1, -1, -1, -1, 0, -1, -1, -1, -1, 0, 0, 0],
            [-1, -1, -1, -1, -1, -1, 0, -1, -1, -1, -1, -1, -1, 0],
            [0, -1, -1, -1, -1, -1, 0, -1, -1, -1, -1, 0, -1, 0],
            [0, 0, 0, -1, -1, -1, 0, 0, -1, -1, -1, 0, 0, 0],
            [-1, -1, -1, -1, -1, -1, 0, 0, -1, -1, -1, 0, 0, 0],
            [-1, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1, -1, 0],
            [-1, -1, -1, -1, 0, 0, 0, -1, -1, -1, -1, -1, -1, -1],
            [-1, -1, 0, 0, 0, 0, -1, -1, -1, -1, -1, -1, 0, 0],
            [-1, 0, 0, 0, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0],
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0],
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0],
            [0, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ],
        name="maze-Level8",
        visible=True,
        collidable=True,
        tags=["maze_wall"],
    ),
    # Maze wall (Level9): 11x11 square maze pattern.
    "maze-Level9": Sprite(
        pixels=[
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, -1, -1, -1, 0, 0, 0, -1, -1, -1, 0],
            [0, -1, -1, -1, 0, 0, 0, -1, -1, -1, 0],
            [0, -1, -1, -1, 0, 0, 0, -1, -1, -1, 0],
            [0, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0],
            [0, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0],
            [0, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0],
            [0, -1, -1, -1, 0, 0, 0, -1, -1, -1, 0],
            [0, -1, -1, -1, 0, 0, 0, -1, -1, -1, 0],
            [0, -1, -1, -1, 0, 0, 0, -1, -1, -1, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ],
        name="maze-Level9",
        visible=True,
        collidable=True,
        tags=["maze_wall"],
    ),
    # Maze wall (Level10): 13x13 S-shaped maze pattern.
    "maze-Level10": Sprite(
        pixels=[
            [0, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, 0, 0],
            [0, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0],
            [0, 0, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, 0, 0],
            [0, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0],
            [0, 0, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, 0, 0],
            [0, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0],
            [0, 0, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0],
        ],
        name="maze-Level10",
        visible=True,
        collidable=True,
        tags=["maze_wall"],
    ),
    # Maze wall (Level11): 9x10 T-shaped maze pattern.
    "maze-Level11": Sprite(
        pixels=[
            [-1, -1, -1, -1, 0, -1, -1, -1, -1],
            [-1, -1, -1, -1, 0, -1, -1, -1, -1],
            [-1, -1, -1, -1, 0, -1, -1, -1, -1],
            [0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, -1, 0, 0, 0, 0, 0, 0, 0],
            [-1, -1, -1, -1, 0, -1, -1, -1, -1],
            [-1, -1, -1, -1, 0, -1, -1, -1, -1],
            [-1, -1, -1, -1, 0, -1, -1, -1, -1],
            [-1, -1, -1, -1, 0, -1, -1, -1, -1],
            [-1, -1, -1, -1, 0, -1, -1, -1, -1],
        ],
        name="maze-Level11",
        visible=True,
        collidable=True,
        tags=["maze_wall"],
    ),
    # Orb (mirror right): light blue (10), sys_click tag only.
    # Movement: horizontal and vertical flip (-dx, -dy).
    "orb-mirror-right": Sprite(
        pixels=[
            [LIGHT_BLUE],
        ],
        name="orb-mirror-right",
        visible=True,
        collidable=True,
        tags=["sys_click"],
        layer=2,
    ),
    # Orb (mirror left): light blue (10), sys_click tag only.
    # Movement: vertical flip (+dx, -dy).
    "orb-mirror-left": Sprite(
        pixels=[
            [LIGHT_BLUE],
        ],
        name="orb-mirror-left",
        visible=True,
        collidable=True,
        tags=["sys_click"],
        layer=2,
    ),
    # Orb (normal right): light blue (10), normal_mode tag.
    # Movement: horizontal flip (-dx, +dy).
    "orb-normal-right": Sprite(
        pixels=[
            [LIGHT_BLUE],
        ],
        name="orb-normal-right",
        visible=True,
        collidable=True,
        tags=["sys_click", "normal_mode"],
        layer=2,
    ),
    # Orb (normal left): light blue (10), normal_mode tag.
    # Movement: as input (+dx, +dy).
    "orb-normal-left": Sprite(
        pixels=[
            [LIGHT_BLUE],
        ],
        name="orb-normal-left",
        visible=True,
        collidable=True,
        tags=["sys_click", "normal_mode"],
        layer=2,
    ),
    # Trap tile: red (8) 1x1 cell.
    # An orb on it starts a flash, then all clickable sprites return to their initial positions.
    "trap": Sprite(
        pixels=[
            [RED],
        ],
        name="trap",
        visible=True,
        collidable=True,
        tags=["trap"],
    ),
}

# Level definitions
# Each level places clones of the sprites.
# data["npwxa"] = [color1, color2]: the two background colour indices.
levels = [
    # Level 1: 11x11, maze-Level6 rotated 180 degrees, two normal orbs
    Level(
        sprites=[
            sprites["maze-Level6"].clone().set_rotation(180),
            sprites["orb-normal-right"].clone().set_position(7, 9),
            sprites["orb-normal-left"].clone().set_position(3, 9),
        ],
        grid_size=(11, 11),
        data={
            "npwxa": [YELLOW, ORANGE],
        },
    ),
    # Level 2: 13x13, maze-Level11, two normal orbs, many trap tiles
    Level(
        sprites=[
            sprites["maze-Level11"].clone().set_position(2, 0),
            sprites["orb-normal-right"].clone().set_position(8, 1),
            sprites["orb-normal-left"].clone().set_position(4, 1),
            sprites["trap"].clone().set_position(5, 5),
            sprites["trap"].clone().set_position(5, 6),
            sprites["trap"].clone().set_position(12, 8),
            sprites["trap"].clone().set_position(11, 8),
            sprites["trap"].clone().set_position(10, 8),
            sprites["trap"].clone().set_position(9, 8),
            sprites["trap"].clone().set_position(8, 8),
            sprites["trap"].clone().set_position(4, 8),
            sprites["trap"].clone().set_position(2, 8),
            sprites["trap"].clone().set_position(1, 8),
            sprites["trap"].clone().set_position(0, 8),
            sprites["trap"].clone().set_position(5, 8),
            sprites["trap"].clone().set_position(5, 7),
            sprites["trap"].clone().set_position(4, 12),
            sprites["trap"].clone().set_position(3, 12),
            sprites["trap"].clone().set_position(2, 12),
            sprites["trap"].clone().set_position(1, 12),
            sprites["trap"].clone().set_position(0, 12),
            sprites["trap"].clone().set_position(9, 12),
            sprites["trap"].clone().set_position(8, 12),
            sprites["trap"].clone().set_position(7, 12),
            sprites["trap"].clone().set_position(6, 12),
            sprites["trap"].clone().set_position(5, 12),
            sprites["trap"].clone().set_position(12, 12),
            sprites["trap"].clone().set_position(11, 12),
            sprites["trap"].clone().set_position(10, 12),
        ],
        grid_size=(13, 13),
        data={
            "npwxa": [MAGENTA, PURPLE],
        },
    ),
    # Level 3: 13x13, maze-Level1, three tokens, two normal orbs
    Level(
        sprites=[
            sprites["token"].clone().set_position(1, 3),
            sprites["token"].clone().set_position(6, 2),
            sprites["token"].clone().set_position(8, 6),
            sprites["maze-Level1"].clone(),
            sprites["orb-normal-right"].clone().set_position(8, 10),
            sprites["orb-normal-left"].clone().set_position(4, 10),
        ],
        grid_size=(13, 13),
        data={
            "npwxa": [PURPLE, RED],
        },
    ),
    # Level 4: 11x11, maze-Level9, one token, two normal orbs, many trap tiles
    Level(
        sprites=[
            sprites["token"].clone().set_position(5, 5),
            sprites["maze-Level9"].clone(),
            sprites["orb-normal-right"].clone().set_position(8, 4),
            sprites["orb-normal-left"].clone().set_position(2, 6),
            sprites["trap"].clone().set_position(1, 1),
            sprites["trap"].clone().set_position(2, 1),
            sprites["trap"].clone().set_position(3, 1),
            sprites["trap"].clone().set_position(9, 1),
            sprites["trap"].clone().set_position(8, 1),
            sprites["trap"].clone().set_position(7, 1),
            sprites["trap"].clone().set_position(7, 9),
            sprites["trap"].clone().set_position(9, 9),
            sprites["trap"].clone().set_position(8, 9),
            sprites["trap"].clone().set_position(3, 9),
            sprites["trap"].clone().set_position(2, 9),
            sprites["trap"].clone().set_position(1, 9),
            sprites["trap"].clone().set_position(4, 6),
            sprites["trap"].clone().set_position(5, 6),
            sprites["trap"].clone().set_position(6, 6),
            sprites["trap"].clone().set_position(4, 4),
            sprites["trap"].clone().set_position(5, 4),
            sprites["trap"].clone().set_position(6, 4),
        ],
        grid_size=(11, 11),
        data={
            "npwxa": [YELLOW, PURPLE],
        },
    ),
    # Level 5: 15x15, maze-Level2, one normal orb pair, barriers and sensors
    Level(
        sprites=[
            sprites["barrier-purple"].clone().set_position(10, 9).set_rotation(90),
            sprites["barrier-purple"].clone().set_position(10, 5).set_rotation(90),
            sprites["barrier-green"].clone().set_position(3, 5).set_rotation(90),
            sprites["barrier-orange"].clone().set_position(2, 9).set_rotation(90),
            sprites["sensor-purple"].clone().set_position(3, 12),
            sprites["sensor-purple"].clone().set_position(3, 1),
            sprites["sensor-green"].clone().set_position(8, 6),
            sprites["sensor-orange"].clone().set_position(14, 6),
            sprites["maze-Level2"].clone(),
            sprites["orb-normal-right"].clone().set_position(1, 12),
            sprites["orb-normal-left"].clone().set_position(13, 12),
        ],
        grid_size=(15, 15),
        data={
            "npwxa": [MAGENTA, PINK],
        },
    ),
    # Level 6: 13x13, one token, barriers and sensors, one normal orb pair, many trap tiles
    Level(
        sprites=[
            sprites["token"].clone().set_position(6, 9),
            sprites["barrier-green"].clone().set_position(2, 6).set_rotation(90),
            sprites["barrier-orange"].clone().set_position(8, 6).set_rotation(90),
            sprites["sensor-green"].clone().set_position(9, 2),
            sprites["sensor-green"].clone().set_position(3, 9),
            sprites["sensor-orange"].clone().set_position(3, 2),
            sprites["orb-normal-right"].clone().set_position(9, 4),
            sprites["orb-normal-left"].clone().set_position(3, 4),
            sprites["trap"].clone(),
            sprites["trap"].clone().set_position(1, 0),
            sprites["trap"].clone().set_position(2, 0),
            sprites["trap"].clone().set_position(3, 0),
            sprites["trap"].clone().set_position(4, 0),
            sprites["trap"].clone().set_position(5, 0),
            sprites["trap"].clone().set_position(6, 0),
            sprites["trap"].clone().set_position(7, 0),
            sprites["trap"].clone().set_position(8, 0),
            sprites["trap"].clone().set_position(9, 0),
            sprites["trap"].clone().set_position(10, 0),
            sprites["trap"].clone().set_position(11, 0),
            sprites["trap"].clone().set_position(12, 0),
            sprites["trap"].clone().set_position(0, 12),
            sprites["trap"].clone().set_position(1, 12),
            sprites["trap"].clone().set_position(2, 12),
            sprites["trap"].clone().set_position(3, 12),
            sprites["trap"].clone().set_position(4, 12),
            sprites["trap"].clone().set_position(5, 12),
            sprites["trap"].clone().set_position(6, 12),
            sprites["trap"].clone().set_position(7, 12),
            sprites["trap"].clone().set_position(8, 12),
            sprites["trap"].clone().set_position(9, 12),
            sprites["trap"].clone().set_position(10, 12),
            sprites["trap"].clone().set_position(11, 12),
            sprites["trap"].clone().set_position(12, 12),
            sprites["trap"].clone().set_position(0, 11),
            sprites["trap"].clone().set_position(0, 9),
            sprites["trap"].clone().set_position(0, 10),
            sprites["trap"].clone().set_position(0, 5),
            sprites["trap"].clone().set_position(0, 6),
            sprites["trap"].clone().set_position(0, 7),
            sprites["trap"].clone().set_position(0, 8),
            sprites["trap"].clone().set_position(0, 1),
            sprites["trap"].clone().set_position(0, 2),
            sprites["trap"].clone().set_position(0, 3),
            sprites["trap"].clone().set_position(0, 4),
            sprites["trap"].clone().set_position(12, 11),
            sprites["trap"].clone().set_position(12, 9),
            sprites["trap"].clone().set_position(12, 10),
            sprites["trap"].clone().set_position(12, 5),
            sprites["trap"].clone().set_position(12, 6),
            sprites["trap"].clone().set_position(12, 7),
            sprites["trap"].clone().set_position(12, 8),
            sprites["trap"].clone().set_position(12, 1),
            sprites["trap"].clone().set_position(12, 2),
            sprites["trap"].clone().set_position(12, 3),
            sprites["trap"].clone().set_position(12, 4),
            sprites["trap"].clone().set_position(6, 11),
            sprites["trap"].clone().set_position(6, 10),
            sprites["trap"].clone().set_position(6, 5),
            sprites["trap"].clone().set_position(6, 6),
            sprites["trap"].clone().set_position(6, 7),
            sprites["trap"].clone().set_position(6, 8),
            sprites["trap"].clone().set_position(6, 1),
            sprites["trap"].clone().set_position(6, 2),
            sprites["trap"].clone().set_position(6, 3),
            sprites["trap"].clone().set_position(6, 4),
            sprites["trap"].clone().set_position(5, 6),
            sprites["trap"].clone().set_position(1, 6),
            sprites["trap"].clone().set_position(7, 6),
            sprites["trap"].clone().set_position(11, 6),
        ],
        grid_size=(13, 13),
        data={
            "npwxa": [MAGENTA, PINK],
        },
    ),
]

# Background and padding colours
BACKGROUND_COLOR = BLACK    # background outside the grid
PADDING_COLOR    = WHITE    # letterbox padding colour


# Helpers that build the game knowledge (module internal)

def _pixel_list_to_mask(pixels: list) -> list:
    """Return a 0/1 mask of a pixel list (-1 -> 0, other values -> 1)."""
    if pixels and isinstance(pixels[0], list):
        return [[0 if v == -1 else 1 for v in row] for row in pixels]
    return [0 if v == -1 else 1 for v in pixels]


def _build_sprite_knowledge(spr: Sprite) -> dict:
    """Convert a Sprite into a dict for GAME_KNOWLEDGE."""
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


def _build_level_knowledge(level_index: int, level: Level) -> dict:
    """Build the GAME_KNOWLEDGE dict of a Level."""
    npwxa = None
    try:
        npwxa = level.get_data("npwxa")
    except Exception:
        pass

    grid = getattr(level, "grid_size", (11, 11)) or (11, 11)

    level_sprites_info: list[dict] = []
    for spr in getattr(level, "_sprites", []) or []:
        tags = list(spr._tags) if spr._tags else []
        level_sprites_info.append({
            "name":     spr.name,
            "x":        spr.x,
            "y":        spr.y,
            "width":    int(spr.width),
            "height":   int(spr.height),
            "rotation": spr.rotation,
            "tags":     tags,
        })

    # Static description per level
    _analyses: list[dict] = [
        # Level 1: 11x11, maze-Level6 (rotated 180 degrees), two normal orbs
        {
            "gimmicks":    ["Maze rotated 180 degrees. One normal orb pair. No traps."],
            "subgoals":    ["Move orbs so the normal-left and normal-right overlap at the same cell."],
            "difficulty":  "easy",
        },
        # Level 2: 13x13, maze-Level11, many trap tiles
        {
            "gimmicks":    ["Many trap tiles form a fence pattern. Avoid landing orbs on traps."],
            "subgoals":    ["Navigate the orbs through the T-shaped maze without touching traps."],
            "difficulty":  "medium",
        },
        # Level 3: 13x13, maze-Level1, three tokens
        {
            "gimmicks":    ["Three tokens act as movable obstacles. Click a token to move it individually and clear a path."],
            "subgoals":    ["Rearrange tokens to open a path, then merge the normal orb pair."],
            "difficulty":  "medium",
        },
        # Level 4: 11x11, maze-Level9, one token, many traps
        {
            "gimmicks":    ["One token, many traps at corners and center rows. Square-shaped maze."],
            "subgoals":    ["Use the token to block or redirect one orb, then merge the pair in the safe zone."],
            "difficulty":  "hard",
        },
        # Level 5: 15x15, maze-Level2, barriers and sensors, one normal orb pair
        {
            "gimmicks":    ["One normal orb pair. Barriers block paths; orbs landing on sensors remove the matching barrier."],
            "subgoals":    ["Trigger sensors to open paths through barriers, then merge the normal orb pair."],
            "difficulty":  "hard",
        },
        # Level 6: 13x13, token, barriers and sensors, one normal orb pair, many traps
        {
            "gimmicks":    ["Dense trap border. Token, two barrier types, sensors, and one normal orb pair."],
            "subgoals":    ["Carefully move token to open routes, trigger sensors, and merge the normal orb pair."],
            "difficulty":  "very_hard",
        },
    ]

    analysis = _analyses[level_index] if level_index < len(_analyses) else {}

    return {
        "level_index":   level_index + 1,
        "grid_size":     list(grid),
        "bg_colors":     npwxa,
        "sprites":       level_sprites_info,
        **analysis,
    }


# GAME_KNOWLEDGE: description of the game kept in the game source; not sent to the agents or the judges.
GAME_KNOWLEDGE: dict = {

    # [1] colour index -> {name, hex, label}
    "color_palette": {str(k): v for k, v in COLOR_PALETTE.items()},

    # [2] tag -> display name
    "tag_display_names": TAG_DISPLAY_NAMES,

    # [3] sprite definitions
    "sprites": {
        name: _build_sprite_knowledge(spr)
        for name, spr in sprites.items()
    },

    # [4] knowledge common to the whole game
    "global_knowledge": {
        "game_id":        "m0r0",
        "title":          "M0r0 (Mirror Orb)",
        "description":    "Move mirrored orb pairs so they overlap at the same cell to clear each pair.",
        "num_levels":     len(levels),

        "goal":           "Make every orb pair (normal-left+normal-right, mirror-left+mirror-right) meet at the same cell.",
        "win_condition":  "Every orb pair overlaps at the same cell. The two orbs stay visible and appear as one; they are set to INTANGIBLE so they no longer respond to input.",
        "lose_condition": "Action count exceeds 150 steps.",

        # actions
        "actions": {
            "ACTION1": {
                "key":             "Up",
                "effect":          "Move all active orbs up by 1 cell (mirror-right and orb-mirror-left move DOWN)",
                "step_cost":       1,
            },
            "ACTION2": {
                "key":             "Down",
                "effect":          "Move all active orbs down by 1 cell (mirror pairs inverted)",
                "step_cost":       1,
            },
            "ACTION3": {
                "key":             "Left",
                "effect":          "Move all active orbs left by 1 cell (orb-normal-right and orb-mirror-right move RIGHT)",
                "step_cost":       1,
            },
            "ACTION4": {
                "key":             "Right",
                "effect":          "Move all active orbs right by 1 cell (right variants inverted)",
                "step_cost":       1,
            },
            "ACTION5": {
                "key":             "Space / Action5",
                "effect":          "No effect in this game (unused)",
                "step_cost":       0,
            },
            "ACTION6": {
                "key":             "Click",
                "effect":          "Click a token to enter individual-move mode; subsequent directional actions move only that token",
                "step_cost":       1,
            },
        },

        # sprite roles
        "sprite_roles": {
            "orb-normal-left":     "Orb that moves in the same direction as input (+dx, +dy). Blue (9) when selected.",
            "orb-normal-right":    "Orb that moves with horizontal flip (-dx, +dy).",
            "orb-mirror-left":     "Orb that moves with vertical flip (+dx, -dy).",
            "orb-mirror-right":    "Orb that moves with both flips (-dx, -dy).",
            "token":               "Movable blue dot. Click to select, then use directional actions to push it. Blocked by maze walls and obstacle-tagged sprites.",
            "maze_wall":           "Static maze structure. Orbs and tokens cannot pass through solid (0/white) pixels.",
            "barrier":             "Collidable vertical strip (3 cells). Removed when a matching sensor is activated.",
            "sensor":              "1x1 colored cell. When an active orb occupies the same position, the matching barrier is removed.",
            "trap":                "Red (8) 1x1 tile. If an orb lands on a trap, all clickable sprites flash and reset to initial positions.",
        },

        # game-specific mechanics
        "mechanics": {
            "mirror_movement":        "Each orb pair has a 'left' and 'right' variant. Action1-4 moves all active orbs simultaneously but with direction transforms per variant.",
            "orb_matching":           "When two orbs of a pair occupy the exact same grid cell after movement, they 'match' and are set to INTANGIBLE. Both orbs remain visible and overlap, so on screen they look like a single square; INTANGIBLE only removes collision and takes them out of input. Overlapping all pairs advances to next level.",
            "collision_model":        "Orbs cannot move into maze_wall solid pixels (0). They also cannot cross barrier sprites. Token blocks with 'obstacle' tag.",
            "trap_reset":             "If an orb lands on a trap tile, a 6-frame flash animation plays, then all clickable sprites return to their original positions from when the level started.",
            "sensor_barrier":         "Sensors and barriers are color-coded (purple/green/orange). An orb landing on a sensor of color X removes all barrier-X sprites.",
            "token_individual_move":  "Clicking a token enters individual-move mode. Directional actions then move only the token (not orbs). Clicking empty space or a non-token sprite exits this mode.",
            "step_limit":             "The level has a 150-step budget. Exceeding it causes an immediate loss.",
            "background_coloring":    "Background cells are colored using two colors from level data['npwxa']. When all 4 orb types are active, the background uses a 2x2 quadrant pattern; otherwise a 2-column split.",
        },
    },

    # [5] knowledge per level
    "levels": [
        _build_level_knowledge(i, lv)
        for i, lv in enumerate(levels)
    ],
}


# Step progress bar (UI component)

class StepProgressBar(RenderableUserDisplay):
    """UI component that shows the remaining steps as progress bars on two rows.

    The remaining steps are drawn in black (5) / white (0) on the top row (y=0) and on the
    bottom row (y=63).

    Attributes:
        max_steps:     number of steps at the start of the level.
        current_steps: current number of remaining steps.
    """

    def __init__(self, max_steps: int):
        """Set the maximum number of steps."""
        self.max_steps = max_steps
        self.current_steps = max_steps

    def set_steps(self, steps: int) -> None:
        """Update the remaining steps (clamped to 0..max_steps)."""
        self.current_steps = max(0, min(steps, self.max_steps))

    def render_interface(self, frame: np.ndarray) -> np.ndarray:
        """Draw the step progress bars on the top and bottom rows."""
        if self.max_steps == 0:
            return frame
        ratio = self.current_steps / self.max_steps
        filled = round(64 * ratio)
        filled = min(filled, 64)
        # top row
        for x in range(64):
            frame[0, x] = BLACK if x < filled else WHITE
        # bottom row (mirrored: filled from the right end)
        for x in range(64):
            frame[63, x] = BLACK if 63 - x < filled else WHITE
        return frame


# Background colouring (UI component)

class BackgroundColorizer(RenderableUserDisplay):
    """UI component that repaints white (0) background pixels with the npwxa colours of the level.

    It also draws the token outlines and the checker pattern of the trap tiles.

    Attributes:
        game: reference to the M0r0 instance.
    """

    def __init__(self, game: "M0r0") -> None:
        self.game = game

    def render_interface(self, frame: np.ndarray) -> np.ndarray:
        """Draw the background, token and trap effects."""
        # background colours
        npwxa = self.game.current_level.get_data("npwxa")
        if npwxa and len(npwxa) >= 2:
            color1, color2 = (npwxa[0], npwxa[1])
            white_mask = frame == WHITE
            if np.any(white_mask):
                # the background pattern depends on the number of remaining orbs
                active_orb_count = 0
                for orb_name in [
                    "orb-normal-left",
                    "orb-normal-right",
                    "orb-mirror-left",
                    "orb-mirror-right",
                ]:
                    if orb_name not in self.game.matched_orbs:
                        orb_list = self.game.current_level.get_sprites_by_name(orb_name)
                        if orb_list and orb_list[0].interaction != InteractionMode.REMOVED:
                            active_orb_count += 1
                bg_canvas = np.zeros((64, 64), dtype=np.int8)
                if active_orb_count == 4:
                    # all 4 orbs remain -> 2x2 quadrant pattern
                    bg_canvas[:32, :32] = color1
                    bg_canvas[:32, 32:] = color2
                    bg_canvas[32:, :32] = color2
                    bg_canvas[32:, 32:] = color1
                else:
                    # left/right split
                    bg_canvas[:, :32] = color1
                    bg_canvas[:, 32:] = color2
                frame[white_mask] = bg_canvas[white_mask]

        # grid scale
        grid_width, grid_height = self.game.current_level.grid_size or (64, 64)
        scale_x = 64 // grid_width
        scale_y = 64 // grid_height
        scale = min(scale_x, scale_y)
        scaled_width = grid_width * scale
        scaled_height = grid_height * scale
        x_offset = (64 - scaled_width) // 2
        y_offset = (64 - scaled_height) // 2

        # token outlines
        # Tokens are renamed "token-blue" / "token-yellow" to expose their colour state;
        # the obstacle tag is used only by tokens, so they are looked up by that tag.
        for token_spr in self.game.current_level.get_sprites_by_tag("obstacle"):
            if token_spr.is_visible:
                px = token_spr.x * scale + x_offset
                py = token_spr.y * scale + y_offset
                for y in range(py, min(py + scale, 64)):
                    for x in range(px, min(px + scale, 64)):
                        # outline only, drawn in black
                        if y == py or y == py + scale - 1 or x == px or x == px + scale - 1:
                            frame[y, x] = BLACK

        # checker pattern of the trap tiles
        for trap_spr in self.game.current_level.get_sprites_by_name("trap"):
            # skip cells occupied by a normal_mode orb
            if self.game.current_level.get_sprite_at(trap_spr.x, trap_spr.y, "normal_mode"):
                continue
            px = trap_spr.x * scale + x_offset
            py = trap_spr.y * scale + y_offset
            for y in range(py, min(py + scale, 64)):
                for x in range(px, min(px + scale, 64)):
                    if (x + y) % 2 == 1:
                        frame[y, x] = BLACK

        return frame


# Main game class

class M0r0(ARCBaseGame):
    """M0r0 -- main class of the mirror orb puzzle.

    Game flow:
        1. ACTION1-4 move all orbs at the same time (direction transformed per variant).
        2. After the move, a pair on the same cell becomes INTANGIBLE (no collision).
           The orbs stay visible and overlap, appearing as one.
        3. An orb on a trap tile starts a flash and a reset.
        4. An orb on a sensor removes the matching barrier.
        5. When all pairs overlap, the next level starts.

    Main attributes:
        self.bwyvb           : {orb_name: (prev_x, prev_y)} previous orb positions
        self.matched_orbs    : names of matched orbs
        self.erwkb           : BackgroundColorizer instance
        self.tmbjb           : StepProgressBar instance
        self.cfwgj           : selected token sprite (or None)
        self.vmcbq           : True = all orbs move, False = only the selected token moves
        self.yvmbd           : sprites of the flash animation
        self.zgdmc           : flash counter (-1 = no flash)
        self.myxvz           : [(sprite, init_x, init_y)] initial positions of clickable sprites
    """

    # The wrapper reads the logs through get_action_log_frame() and get_action_log().

    def __init__(self) -> None:
        """Initialize the game, the camera, the UI components and the log buffers."""
        # The camera is created first; its interface is replaced after super().__init__.
        camera = Camera(background=BACKGROUND_COLOR, letter_box=PADDING_COLOR)

        # game state
        self.bwyvb: dict[str, tuple[int, int]] = {}       # previous orb positions
        self.matched_orbs: set[str] = set()               # matched orb names
        self.erwkb = BackgroundColorizer(self)            # background and effects UI
        self.tmbjb = StepProgressBar(max_steps=150)       # step progress bar
        self.cfwgj: Sprite | None = None                  # selected token
        self.vmcbq = True                                 # True = all orbs, False = token only

        # Action log / per-frame log: ActionLogState (gamesofts/_action_log.py) holds the
        # step log, the per-frame snapshots and the event flags. The standard aggregator
        # merges move chains (keeping the anonymized descriptions); the summary lines of
        # this game are added by the post_process.
        from gamesofts._action_log import ActionLogState, default_aggregator
        self._log_state = ActionLogState(
            aggregator   = default_aggregator,
            post_process = self._compose_summary,
        )
        # per-frame sprite and nonsprite status (reset by the wrapper)
        self._frame_sprite_log:      list[list[dict]] = []
        self._frame_nonsprite_log:   list[list[dict]] = []

        # ARCBaseGame._set_action() increments _action_count before step() is called, so the
        # step bar change is computed from the action count of the last logged change.
        self._last_logged_action_count: int = 0

        super().__init__(
            game_id="m0r0",
            levels=levels,
            camera=camera,
            available_actions=[1, 2, 3, 4, 5, 6],
        )
        # replace the camera interface after super().__init__
        self._camera.replace_interface([self.erwkb, self.tmbjb])

    # Level setup

    def on_set_level(self, level: Level) -> None:
        """Reset the game state when a level is set."""
        self.bwyvb = {}
        self.matched_orbs = set()
        self.tmbjb.set_steps(150)
        # The bar is redrawn full in the transition frame of a level change or reset; the
        # tracked count is synchronized here so that the next action does not log an
        # extend line without a visible change. set_level resets _action_count to 0
        # before on_set_level is called.
        self._last_logged_action_count = self._action_count
        # tokens start blue (9) and are named "token-blue" to expose their colour state
        for token_spr in self.current_level.get_sprites_by_tag("obstacle"):
            token_spr.color_remap(None, BLUE)
            token_spr.set_name("token-blue")
        self.cfwgj = None
        self.vmcbq = True
        # flash animation
        self.yvmbd: list[Sprite] = []
        self.zgdmc = -1
        # initial positions of the clickable sprites (used by the trap reset)
        self.myxvz = [(s, s.x, s.y) for s in self.current_level.get_sprites_by_tag("sys_click")]

        # [layout] (initial placement of the level): one row per visible controllable
        # object, board structure and gimmick. Orbs and tokens share the sys_click tag but
        # differ in look and role, so they get separate roles.
        _layout_rows: list[dict] = []
        for _spr in self.current_level.get_sprites():
            if not _spr.is_visible:
                continue
            _tags = set(_spr._tags or [])
            _role_en: str | None = None
            if _spr.name.startswith("orb-"):
                # The target (role) stays "orb" (cross-game ID); only the label is
                # Main / Sub player.
                _role = "orb"
                if _spr.name == "orb-normal-left":
                    _role_en = "Main player"
                else:
                    _role_en = "Sub player"
            elif _spr.name.startswith("token"):
                _role = "token"
                _role_en = "Small block"
            elif _spr.name.startswith("barrier-"):
                _role = "barrier"
            elif _spr.name.startswith("sensor-"):
                _role = "sensor"
            elif "trap" in _tags:
                _role = "trap_tile"
            elif "maze_wall" in _tags:
                _role = "maze_wall"
            else:
                continue
            # Tokens use the bbox of their visible colour pixels (the core inside the
            # outline), the same coordinates as their move / change lines.
            _dx, _dy, _dw, _dh = self._to_display_bbox_visible(_spr)
            _layout_rows.append({
                "role":    _role,
                "role_en": _role_en,
                "sname":   _spr.name,
                "dx":      _dx, "dy": _dy,
                "dw":      _dw, "dh": _dh,
            })
        if _layout_rows:
            self._set_event("initial_layout", _layout_rows)

    # Hidden state

    def _get_hidden_state(self) -> np.ndarray:
        """Hidden state for the graph builder of arcengine (action count)."""
        state = np.zeros((4, 4), dtype=np.int16)
        state[0, 0] = int(self._action_count)
        return state

    # Main loop

    def step(self) -> None:
        """Process the game logic of one frame.

        During the flash animation (zgdmc >= 0) the orbs flash.
        ACTION6: select / deselect a token by click.
        ACTION1-4:
          - vmcbq=True (all orbs): move all orbs with the mirror transforms, then check matches.
          - vmcbq=False (token): move only the selected token.
        """
        # Snapshot before the step (for diff detection), keyed by id(spr) so that clones
        # with the same name are tracked separately. Positions are grid coordinates and are
        # converted to 64x64 display coordinates by _to_display_xy() when logged.
        _before_sprites = {
            id(spr): {
                "name":    spr.name,
                "x":       spr.x,
                "y":       spr.y,
                "width":   spr.width,
                "height":  spr.height,
                "rotation": spr.rotation,
                "visible": spr.is_visible,
                # representative colour for colour-change detection: the centre pixel
                # (orbs and tokens are single-coloured)
                "pixels_repr": int(spr.pixels[1, 1]) if (spr.pixels.shape[0] > 1 and spr.pixels.shape[1] > 1) else int(spr.pixels.flat[0]),
            }
            for spr in self.current_level.get_sprites()
        }
        _before_action_count = self._action_count

        # Flash animation (after a trap hit): YELLOW (11) on even frames and LIGHT_BLUE (10)
        # on odd frames; from zgdmc 5 on, both frames are LIGHT_BLUE. The colours before and
        # after color_remap are captured in each frame and logged as [change] colour lines,
        # so the per-frame log records the yellow <-> light blue transitions.
        if self.zgdmc >= 0:
            flash_yellow = self.zgdmc % 2 == 0 and self.zgdmc < 5
            flash_color = YELLOW if flash_yellow else LIGHT_BLUE
            after_name    = COLOR_PALETTE[flash_color]["label"].lower()
            for flash_spr in self.yvmbd:
                # centre pixel (main colour of the orb); 1x1 sprites use flat[0]
                if flash_spr.pixels.shape[0] > 1 and flash_spr.pixels.shape[1] > 1:
                    before_color = int(flash_spr.pixels[1, 1])
                else:
                    before_color = int(flash_spr.pixels.flat[0])
                flash_spr.color_remap(None, flash_color)
                if before_color != flash_color and before_color >= 0:
                    before_name    = COLOR_PALETTE.get(before_color, {}).get("label", str(before_color)).lower()
                    fdx, fdy, fdw, fdh = self._to_display_bbox(flash_spr)
                    _t, _le = self._display_for(flash_spr.name)
                    self._step_log.append(
                        f"[change]:[{_t}]:[sname({flash_spr.name});color({before_name})_({after_name});position({fdx}_{fdy});bbox({fdw}_{fdh})]:"
                        f"{_le} at ({fdx},{fdy}) flashes from {before_name} to {after_name}."
                        f"|Object at ({fdx},{fdy}) flashes from {before_name} to {after_name}."
                    )
            self.zgdmc += 1
            if self.zgdmc > 6:
                # end of the flash -> all clickable sprites return to their initial positions
                for spr, init_x, init_y in self.myxvz:
                    spr.set_position(init_x, init_y)
                self.zgdmc = -1
                self.yvmbd = []
                self.complete_action()
                # The reset moves are logged per frame: _before_sprites holds the orb
                # positions before the flash, so _log_diffs logs [move] lines from the trap
                # positions to the initial positions.
                self._log_diffs(_before_sprites, _before_action_count)
                # No [reset] line is emitted for this reset: the [move] lines above describe
                # it. The [reset] line of a RESET action is added by the wrapper.
            self._append_frame_logs()
            return

        # Game logic

        # update the remaining steps
        steps_remaining = 150 - self._action_count
        self.tmbjb.set_steps(steps_remaining)
        if self._action_count > 150:
            # out of steps -> game over
            self._set_event("gameover", {
                "en": "[gameover]:[game]:[]:Step limit (150) exceeded, game over.|Game over.",
            })
            self.lose()
            self._append_frame_logs()
            self.complete_action()
            return

        # ACTION6: select a token by click
        if self.action.id == GameAction.ACTION6:
            click_x = self.action.data["x"]
            click_y = self.action.data["y"]
            grid_pos = self.camera.display_to_grid(click_x, click_y)
            if grid_pos:
                grid_col, grid_row = grid_pos
                clicked_spr = self.current_level.get_sprite_at(grid_col, grid_row, tag="sys_click")
                if clicked_spr and clicked_spr.name in ("token", "token-blue", "token-yellow"):
                    if clicked_spr is self.cfwgj:
                        # A selected token stays selected; re-selecting it gives no visible
                        # change, so nothing is logged.
                        self._log_diffs(_before_sprites, _before_action_count)
                        self._append_frame_logs()
                        self.complete_action()
                        return
                    # select the token -> token mode
                    self.vmcbq = False
                    # colour all orbs OFF_WHITE (1) (token mode)
                    for orb_name in [
                        "orb-normal-left",
                        "orb-normal-right",
                        "orb-mirror-left",
                        "orb-mirror-right",
                    ]:
                        orb_list = self.current_level.get_sprites_by_name(orb_name)
                        if orb_list and orb_name not in self.matched_orbs:
                            orb_list[0].color_remap(None, OFF_WHITE)
                    # the previously selected token returns to BLUE (9)
                    if self.cfwgj:
                        prev_token = self.cfwgj
                        prev_dx, prev_dy, prev_dw, prev_dh = self._to_display_bbox_visible(prev_token)
                        prev_token.color_remap(None, BLUE)
                        prev_token.set_name("token-blue")
                        self._step_log.append(f"[change]:[blue_token]:[sname(token-blue);color(yellow)_(blue);position({prev_dx}_{prev_dy});bbox({prev_dw}_{prev_dh})]:The small block at ({prev_dx},{prev_dy}) recolors from yellow to blue.|Object at ({prev_dx},{prev_dy}) recolors from yellow to blue.")
                    # select the new token and colour it YELLOW (11)
                    self.cfwgj = clicked_spr
                    self.set_placeable_sprite(self.cfwgj)
                    self.cfwgj.color_remap(None, YELLOW)
                    self.cfwgj.set_name("token-yellow")
                    sdx, sdy, sdw, sdh = self._to_display_bbox_visible(self.cfwgj)
                    self._step_log.append(f"[change]:[yellow_token]:[sname(token-yellow);color(blue)_(yellow);position({sdx}_{sdy});bbox({sdw}_{sdh})]:The small block at ({sdx},{sdy}) recolors from blue to yellow.|Object at ({sdx},{sdy}) recolors from blue to yellow.")
                else:
                    # click on something other than a token -> all-orbs mode
                    self.vmcbq = True
                    for orb_name in [
                        "orb-normal-left",
                        "orb-normal-right",
                        "orb-mirror-left",
                        "orb-mirror-right",
                    ]:
                        orb_list = self.current_level.get_sprites_by_name(orb_name)
                        if orb_list and orb_name not in self.matched_orbs:
                            orb_list[0].color_remap(None, LIGHT_BLUE)
                    if self.cfwgj:
                        prev_token = self.cfwgj
                        prev_dx, prev_dy, prev_dw, prev_dh = self._to_display_bbox_visible(prev_token)
                        prev_token.color_remap(None, BLUE)
                        prev_token.set_name("token-blue")
                        self.cfwgj = None
                        self.set_placeable_sprite(self.cfwgj)
                        self._step_log.append(f"[change]:[blue_token]:[sname(token-blue);color(yellow)_(blue);position({prev_dx}_{prev_dy});bbox({prev_dw}_{prev_dh})]:The small block at ({prev_dx},{prev_dy}) recolors from yellow to blue.|Object at ({prev_dx},{prev_dy}) recolors from yellow to blue.")
            self._log_diffs(_before_sprites, _before_action_count)
            self._append_frame_logs()
            self.complete_action()
            return

        # direction keys (ACTION1-4)
        dx = 0  # horizontal move (+1 = right, -1 = left)
        dy = 0  # vertical move (+1 = down, -1 = up)
        if self.action.id == GameAction.ACTION1:
            dy = -1   # up
            self.set_placeable_sprite(None)
        elif self.action.id == GameAction.ACTION2:
            dy = 1    # down
            self.set_placeable_sprite(None)
        elif self.action.id == GameAction.ACTION3:
            dx = -1   # left
            self.set_placeable_sprite(None)
        elif self.action.id == GameAction.ACTION4:
            dx = 1    # right
            self.set_placeable_sprite(None)

        # token mode: move only the selected token
        if self.cfwgj and (not self.vmcbq):
            grid_width, grid_height = self.current_level.grid_size or (64, 64)
            new_x = self.cfwgj.x + dx
            new_y = self.cfwgj.y + dy
            if new_x < 0 or new_x >= grid_width or new_y < 0 or new_y >= grid_height:
                # no move outside the grid
                self._log_diffs(_before_sprites, _before_action_count)
                self._append_frame_logs()
                self.complete_action()
                return
            self.try_move_sprite(self.cfwgj, dx, dy)
            # update sensors and barriers after the move
            self._check_sensors()
            # the position change is logged as [move] by _log_diffs
            self._log_diffs(_before_sprites, _before_action_count)
            self._append_frame_logs()
            self.complete_action()
            return

        # all-orbs mode: move all orbs with the mirror transforms
        if self.vmcbq:
            # collect the active orbs
            active_orbs = []
            for orb_name in [
                "orb-normal-left",
                "orb-normal-right",
                "orb-mirror-left",
                "orb-mirror-right",
            ]:
                orb_list = self.current_level.get_sprites_by_name(orb_name)
                if orb_list and orb_name not in self.matched_orbs:
                    active_orbs.append((orb_name, orb_list[0]))
            # store the previous positions
            for name, spr in active_orbs:
                self.bwyvb[name] = (spr.x, spr.y)

            # movement of each orb from the mirror transform table
            move_queue = []
            for name, spr in active_orbs:
                if "orb-normal-left" in name:
                    # as input
                    move_queue.append((spr, dx, dy))
                elif "orb-normal-right" in name:
                    # horizontal flip
                    move_queue.append((spr, -dx, dy))
                elif "orb-mirror-left" in name:
                    # vertical flip
                    move_queue.append((spr, dx, -dy))
                elif "orb-mirror-right" in name:
                    # horizontal and vertical flip
                    move_queue.append((spr, -dx, -dy))

            # move each orb (blocked by walls, barriers and the grid edge)
            for spr, move_dx, move_dy in move_queue:
                if move_dx != 0 or move_dy != 0:
                    self._move_orb(spr, move_dx, move_dy)

            # trap check -> start the flash animation
            for orb_name, orb_spr in active_orbs:
                if self.current_level.get_sprite_at(orb_spr.x, orb_spr.y, "trap"):
                    self.yvmbd.append(orb_spr)
            if self.yvmbd:
                # The flash event stores (name, pos_grid) of every orb on a trap; the lines
                # are built by _compose_summary. Its [bright] state(flash) lines appear only
                # in the action log (the [change] colour lines of the following frames give
                # the per-frame transitions), one line per orb.
                self._set_event("flash", {
                    "orbs": [
                        {"name": _o.name, "pos_grid": (_o.x, _o.y)}
                        for _o in self.yvmbd
                    ],
                })
                self.zgdmc = 0
                self._log_diffs(_before_sprites, _before_action_count)
                self._append_frame_logs()
                return

            # pairs that swap positions (previously adjacent, positions exchanged)
            active_pair = [(name, spr) for name, spr in active_orbs if name not in self.matched_orbs and spr.interaction != InteractionMode.REMOVED]
            for i, (name_a, spr_a) in enumerate(active_pair):
                if name_a in self.matched_orbs:
                    continue
                for name_b, spr_b in active_pair[i + 1:]:
                    if name_b in self.matched_orbs:
                        continue
                    if name_a in self.bwyvb and name_b in self.bwyvb:
                        prev_ax, prev_ay = self.bwyvb[name_a]
                        prev_bx, prev_by = self.bwyvb[name_b]
                        # Previously adjacent (horizontally or vertically) and crossed:
                        # - horizontal: the x mirror of a pair swaps the two orbs
                        # - vertical: both orbs move in the same y direction and the rear orb
                        #   lands on the previous position of the front orb (partial cross)
                        horizontal_adj = abs(prev_ax - prev_bx) == 1 and prev_ay == prev_by
                        vertical_adj   = abs(prev_ay - prev_by) == 1 and prev_ax == prev_bx
                        if horizontal_adj or vertical_adj:
                            crossed = (
                                (spr_a.x == prev_bx and spr_a.y == prev_by) or
                                (spr_b.x == prev_ax and spr_b.y == prev_ay)
                            )
                            if crossed:
                                # move both to the midpoint so that they match
                                mid_x = (spr_a.x + spr_b.x) // 2
                                mid_y = (spr_a.y + spr_b.y) // 2
                                spr_a.set_position(mid_x, mid_y)
                                spr_b.set_position(mid_x, mid_y)

            # orbs on the same cell match (set to INTANGIBLE = no collision;
            # they stay visible and overlap, appearing as one)
            pos_map: dict[tuple[int, int], list[tuple[str, Sprite]]] = {}
            for name, spr in active_pair:
                pos = (spr.x, spr.y)
                if pos not in pos_map:
                    pos_map[pos] = []
                pos_map[pos].append((name, spr))
            # A pair overlap is stored as an [overlap] event and added at the end of the
            # action log by _compose_summary; the per-frame log only has the [move] lines.
            _pair_events: list[dict] = []
            for pos, orb_group in pos_map.items():
                if len(orb_group) == 2:
                    # exactly two orbs -> match
                    # display position and bbox from the sprite (orbs are 1x1 grid cells)
                    mpx, mpy, mpw, mph = self._to_display_bbox(orb_group[0][1])
                    for name, spr in orb_group:
                        self.matched_orbs.add(name)
                        spr.set_interaction(InteractionMode.INTANGIBLE)
                    _pair_events.append({
                        "a": orb_group[0][0], "b": orb_group[1][0],
                        "dx": mpx, "dy": mpy, "dw": mpw, "dh": mph,
                    })
                elif len(orb_group) > 2:
                    # three or more: the first two match, the others return to their previous positions
                    mpx, mpy, mpw, mph = self._to_display_bbox(orb_group[0][1])
                    for name, spr in orb_group[:2]:
                        self.matched_orbs.add(name)
                        spr.set_interaction(InteractionMode.INTANGIBLE)
                    _pair_events.append({
                        "a": orb_group[0][0], "b": orb_group[1][0],
                        "dx": mpx, "dy": mpy, "dw": mpw, "dh": mph,
                    })
                    for name, spr in orb_group[2:]:
                        if name in self.bwyvb:
                            prev_x, prev_y = self.bwyvb[name]
                            spr.set_position(prev_x, prev_y)
            if _pair_events:
                # several pairs can match in one action: the events are accumulated in a list
                prev = self._log_state.get_event("orb_pair_overlap", [])
                self._set_event("orb_pair_overlap", list(prev) + _pair_events)

            # update sensors and barriers
            self._check_sensors()

            # all orbs matched -> next level
            remaining = sum(
                1 for name, spr in active_orbs
                if name not in self.matched_orbs and spr.interaction != InteractionMode.INTANGIBLE
            )
            if remaining == 0:
                # The description states what is visible: the two orbs overlap at the same
                # position and appear as one (both stay visible; INTANGIBLE only removes
                # collision).
                self._set_event("win", {
                    "en": "[win]:[game]:[]:The two players end up overlapping at the same position, appearing as one, and the level is cleared."
                          "|The two Objects end up overlapping at the same position, appearing as one, and the level is cleared.",
                })
                self._log_diffs(_before_sprites, _before_action_count)
                self._append_frame_logs()
                self.next_level()
                # complete the action, as in the other branches
                self.complete_action()
                return

        self._log_diffs(_before_sprites, _before_action_count)
        self._append_frame_logs()
        self.complete_action()

    # Orb movement (with collision checks)

    def _move_orb(self, spr: Sprite, dx: int, dy: int) -> None:
        """Move an orb by one cell in direction (dx, dy).

        The move is cancelled (the orb returns to its position) at the grid edge, on a maze
        wall, an obstacle-tagged sprite or a barrier.
        """
        grid_width, grid_height = self.current_level.grid_size or (64, 64)
        new_x = spr.x + dx
        new_y = spr.y + dy
        # grid edge
        if new_x < 0 or new_x >= grid_width or new_y < 0 or new_y >= grid_height:
            return
        orig_x, orig_y = spr.x, spr.y
        spr.move(dx, dy)
        # maze walls
        for wall_spr in self.current_level.get_sprites_by_tag("maze_wall"):
            if spr.collides_with(wall_spr):
                spr.set_position(orig_x, orig_y)
                return
        # obstacle-tagged sprites (tokens)
        for obs_spr in self.current_level.get_sprites_by_tag("obstacle"):
            if spr.collides_with(obs_spr):
                spr.set_position(orig_x, orig_y)
                return
        # barriers
        for color_suffix in ["purple", "green", "orange"]:
            for barrier_spr in self.current_level.get_sprites_by_name(f"barrier-{color_suffix}"):
                if barrier_spr.is_collidable and spr.collides_with(barrier_spr):
                    spr.set_position(orig_x, orig_y)
                    return

    # Sensors and barriers

    def _check_sensors(self) -> None:
        """Remove the barriers whose sensor has an active orb on it and restore the others."""
        # active orbs
        active_positions = []
        for orb_name in [
            "orb-normal-left",
            "orb-normal-right",
            "orb-mirror-left",
            "orb-mirror-right",
        ]:
            if orb_name not in self.matched_orbs:
                orb_list = self.current_level.get_sprites_by_name(orb_name)
                if orb_list:
                    active_positions.append(orb_list[0])

        for color_suffix in ["green", "orange", "purple"]:
            # is an orb on a matching sensor
            sensor_list = self.current_level.get_sprites_by_name(f"sensor-{color_suffix}")
            barrier_list = self.current_level.get_sprites_by_name(f"barrier-{color_suffix}")
            if not sensor_list or not barrier_list:
                continue
            sensor_triggered = False
            for sensor_spr in sensor_list:
                for orb_spr in active_positions:
                    if orb_spr.x == sensor_spr.x and orb_spr.y == sensor_spr.y:
                        sensor_triggered = True
                        break
                if sensor_triggered:
                    break
            for barrier_spr in barrier_list:
                if sensor_triggered:
                    barrier_spr.set_interaction(InteractionMode.REMOVED)
                else:
                    barrier_spr.set_interaction(InteractionMode.TANGIBLE)

    # Log buffer properties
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

    @property
    def action_log(self) -> list[str]:
        """Aggregated log of the action."""
        return self._log_state.get_action_log()
    @action_log.setter
    def action_log(self, value: list[str]) -> None:
        # Assignments (e.g. from super().__init__ or the wrapper) are ignored; the log is
        # built by ActionLogState.
        pass

    # Log helpers (through ActionLogState)
    def _log(self, line: str) -> None:
        """Append one per-frame visual change."""
        self._log_state.log(line)

    def _set_event(self, key: str, value) -> None:
        """Set a semantic event flag, read by _compose_summary (post_process)."""
        self._log_state.set_event(key, value)

    # Interface called by the wrapper
    def reset_logs(self) -> None:
        """Clear all buffers and flags at the start of an action."""
        self._log_state.reset()

    def get_action_log_frame(self) -> list[list[str]]:
        """Per-frame log of the action."""
        return self._log_state.get_frame_logs()

    def get_action_log(self) -> list[str]:
        """Action log: the frames aggregated by the standard aggregator (move and colour
        chains), followed by the summary lines built by _compose_summary from the events."""
        return self._log_state.get_action_log()

    # Summary lines (post_process: events -> end of the action log)
    def _compose_summary(
        self,
        agg: list[str],
        events: dict,
    ) -> list[str]:
        """Post-process of ActionLogState.get_action_log(): add the summary lines of the
        events to the action log.

        The common lines (reset/win/miss/gameover/layout) come from compose_default_summary;
        the flash and overlap lines of this game are added after them."""
        from gamesofts._action_log import compose_default_summary
        agg = compose_default_summary(agg, events)

        flash = events.get("flash")
        if flash:
            # an event without "orbs" holds a single orb (orb_name / orb_pos_grid)
            if "orbs" in flash:
                orbs = flash["orbs"]
            else:
                orbs = [{"name": flash["orb_name"], "pos_grid": flash["orb_pos_grid"]}]
            # One line per orb: the [change] colour lines of the flashing orbs are dropped
            # from the action log and replaced by one [bright] line per orb that names the
            # two colours (yellow <-> light blue). The per-frame log keeps the [change] lines.
            orb_names = {o["name"] for o in orbs}

            def _keep(line: str) -> bool:
                return not (line.startswith("[change]:")
                            and "color(" in line
                            and any(f"sname({n})" in line for n in orb_names))

            agg    = [l for l in agg if _keep(l)]

            _y_en  = COLOR_PALETTE[YELLOW]["label"].lower()        # "yellow"
            _lb_en = COLOR_PALETTE[LIGHT_BLUE]["label"].lower()    # "light blue"
            arc   = min(64 // self.camera.width, 64 // self.camera.height)
            count = len(orbs)
            for orb in orbs:
                gx, gy = orb["pos_grid"]
                name   = orb["name"]
                dx, dy = self._to_display_xy(gx, gy)
                _t, _le = self._display_for(name)
                # one line per orb: count appears only in the params; position is the
                # trap position of that orb
                agg.append(
                    f"[bright]:[orb]:[sname({name});position({dx}_{dy});bbox({arc}_{arc});"
                    f"state(flash);count({count})]:"
                    f"{_le} at ({dx},{dy}) flashes between {_y_en} and {_lb_en}."
                    f"|Object at ({dx},{dy}) flashes between {_y_en} and {_lb_en}."
                )

        # A pair overlap is not in the per-frame log; one [overlap] line per pair is added
        # at the end of the action log (sname: orb a, ssub: orb b). Position and bbox are
        # the _to_display_bbox values stored in the event.
        overlaps = events.get("orb_pair_overlap")
        if overlaps:
            for pair in overlaps:
                a_name = pair["a"]
                b_name = pair["b"]
                dx, dy = pair["dx"], pair["dy"]
                dw, dh = pair["dw"], pair["dh"]
                _at, _ale = self._display_for(a_name)
                _bt, _ble = self._display_for(b_name)
                agg.append(
                    f"[overlap]:[{_at}]:[sname({a_name});ssub({b_name});position({dx}_{dy});bbox({dw}_{dh})]:"
                    f"{_ale} overlaps {_ble[0].lower() + _ble[1:]} at ({dx},{dy})."
                    f"|Object overlaps Object at ({dx},{dy})."
                )
        return agg

    # Coordinate helpers

    def _display_for(self, name: str) -> tuple[str, str]:
        """sprite name -> (target, label).

        Names listed in _DISPLAY_LABELS use that table. Other names are looked up in
        TAG_DISPLAY_NAMES, which also has sprite names as keys (e.g. "token-blue" ->
        "Blue Token"); unknown sprites return their name.

        Tokens are called "The ... small block"; the colour (yellow/blue) stays in the label.
        Orbs are called "The main player" (orb-normal-left, moves as input) or "The sub
        player" (the other orbs, moved with a flip; see the mirror table in step()).
        Targets and snames are cross-game IDs and are not changed.
        """
        explicit = _DISPLAY_LABELS.get(name)
        if explicit is not None:
            return explicit
        label_en = TAG_DISPLAY_NAMES.get(name)
        if label_en is not None:
            # "Blue Token" -> "blue_token"  /  "Orb (Normal Left)" -> "orb_normal_left"
            target = (label_en.lower()
                      .replace(" ", "_")
                      .replace("(", "").replace(")", "")
                      .replace("-", "_"))
            # collapse repeated underscores
            while "__" in target:
                target = target.replace("__", "_")
            return target.strip("_"), label_en
        return (name, name)

    def _to_display_xy(self, x: int, y: int) -> tuple[int, int]:
        """Grid coordinates -> 64x64 display coordinates (same integer formula as the
        arcengine camera).

        All positions in the action log (params and descriptions) use this conversion.
        """
        cam = self.camera
        arc_scale = min(64 // cam.width, 64 // cam.height)
        x_off = (64 - cam.width  * arc_scale) // 2
        y_off = (64 - cam.height * arc_scale) // 2
        return (x - cam.x) * arc_scale + x_off, (y - cam.y) * arc_scale + y_off


    def _token_occluded(self, spr) -> bool:
        """Whether the display rectangle of a token is fully covered by another visible sprite.
        A token inside an orb or a barrier is not drawn, so its recolor lines are not logged.

        The check uses pixels: besides bbox containment, the covering sprite must have only
        opaque pixels (>= 0) over the token rectangle. A sprite such as a maze that spans
        the board but is transparent (-1) at the token cell does not cover it."""
        tx, ty, tw, th = spr.x, spr.y, spr.width, spr.height
        for other in self.current_level.get_sprites():
            if other is spr or not other.is_visible:
                continue
            ox, oy = other.x, other.y
            opix = other.render()          # rendered pixels (rotation / scale / mirror applied)
            oh, ow = opix.shape
            if not (ox <= tx and oy <= ty
                    and tx + tw <= ox + ow and ty + th <= oy + oh):
                continue
            sub = opix[ty - oy: ty - oy + th, tx - ox: tx - ox + tw]
            if sub.size and (sub >= 0).all():
                return True
        return False

    def _to_display_bbox(self, spr) -> tuple[int, int, int, int]:
        """bbox of a sprite in 64x64 display coordinates: (dx, dy, dw, dh).
        Used for the position and bbox params of the action log.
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

    def _visible_inset(self, name: str) -> int:
        """Inset of the visible bbox used for log coordinates (display px).

        BackgroundColorizer draws a 1px black outline over the edge of a token cell, so the
        colour pixels of a token (blue/yellow core) are 1px inside the cell. The outline
        cannot be told from a black background, so the log uses the bbox of the core.
        Other sprites: 0.
        """
        return 1 if name.startswith("token") else 0

    def _to_display_bbox_visible(self, spr) -> tuple[int, int, int, int]:
        """bbox of the visible colour pixels of a sprite in 64x64 display coordinates.

        For tokens this is the core without the 1px black outline; for other sprites it
        equals _to_display_bbox.
        """
        dx, dy, dw, dh = self._to_display_bbox(spr)
        ins = self._visible_inset(spr.name)
        if ins and dw > 2 * ins and dh > 2 * ins:
            return dx + ins, dy + ins, dw - 2 * ins, dh - 2 * ins
        return dx, dy, dw, dh

    def _bar_pixel_len(self, value: int) -> int:
        """Remaining steps -> filled pixels of the step bar (64px wide, same at both ends).

        Same formula as StepProgressBar.render_interface (round + min clamp). Used to skip
        log lines without a visible change.
        """
        max_steps = self.tmbjb.max_steps
        if max_steps == 0:
            return 0
        ratio = value / max_steps
        filled = round(64 * ratio)
        return min(filled, 64)

    # Diff-based logging

    def _log_diffs(self, _before_sprites: dict, _before_action_count: int) -> None:
        """Detect sprite changes between before and after the step and append them to the
        step log.

        _before_sprites is keyed by id(spr) and holds grid coordinates. Positions in the
        params and descriptions are converted to 64x64 display coordinates by
        _to_display_xy().
        """
        after_sprites = {id(spr): spr for spr in self.current_level.get_sprites()}

        # appear (not in before, or hidden -> visible)
        for spr_id, spr in after_sprites.items():
            b = _before_sprites.get(spr_id)
            if b is None or (not b["visible"] and spr.is_visible):
                dx, dy, dw, dh = self._to_display_bbox_visible(spr)
                _t, _le = self._display_for(spr.name)
                self._step_log.append(f"[appear]:[{_t}]:[sname({spr.name});position({dx}_{dy});bbox({dw}_{dh})]:{_le} appears at ({dx},{dy}).|Object appears at ({dx},{dy}).")

        # disappear (not in after, or visible -> hidden)
        # the bbox comes from the snapshot dict (the sprite may already be gone)
        _arc_scale_d = min(64 // self.camera.width, 64 // self.camera.height)
        for spr_id, b in _before_sprites.items():
            spr = after_sprites.get(spr_id)
            gone = spr is None and b["visible"]
            hid  = spr is not None and b["visible"] and not spr.is_visible
            if gone or hid:
                bdx, bdy = self._to_display_xy(b["x"], b["y"])
                bdw = int(b.get("width", 0))  * _arc_scale_d
                bdh = int(b.get("height", 0)) * _arc_scale_d
                _bins = self._visible_inset(b["name"])
                if _bins and bdw > 2 * _bins and bdh > 2 * _bins:
                    bdx += _bins; bdy += _bins
                    bdw -= 2 * _bins; bdh -= 2 * _bins
                _t, _le = self._display_for(b['name'])
                self._step_log.append(f"[disappear]:[{_t}]:[sname({b['name']});position({bdx}_{bdy});bbox({bdw}_{bdh})]:{_le} disappears from ({bdx},{bdy}).|Object disappears from ({bdx},{bdy}).")

        # move and rotation (visible sprites only)
        for spr_id, spr in after_sprites.items():
            if not spr.is_visible:
                continue
            b = _before_sprites.get(spr_id)
            if b is None or not b["visible"]:
                continue
            if (spr.x, spr.y) != (b["x"], b["y"]):
                _mins = self._visible_inset(spr.name)
                bdx, bdy = self._to_display_xy(b["x"], b["y"])
                bdx += _mins; bdy += _mins
                adx, ady, adw, adh = self._to_display_bbox_visible(spr)
                _t, _le = self._display_for(spr.name)
                self._step_log.append(f"[move]:[{_t}]:[sname({spr.name});position({bdx}_{bdy})_({adx}_{ady});bbox({adw}_{adh})]:{_le} moves from ({bdx},{bdy}) to ({adx},{ady}).|Object moves from ({bdx},{bdy}) to ({adx},{ady}).")
            if spr.rotation != b["rotation"]:
                _rdx, _rdy, _rdw, _rdh = self._to_display_bbox_visible(spr)
                _t, _le = self._display_for(spr.name)
                self._step_log.append(f"[rotate]:[{_t}]:[sname({spr.name});position({_rdx}_{_rdy});bbox({_rdw}_{_rdh});angle({b['rotation']})_({spr.rotation})]:{_le} at ({_rdx},{_rdy}) rotates from {b['rotation']}° to {spr.rotation}°.|Object at ({_rdx},{_rdy}) rotates from {b['rotation']}° to {spr.rotation}°.")
            # colour change (centre pixel changed by color_remap or pixel writes); skipped
            # when the step log already has a [change] line for the same sprite and colours
            # (token recolor, flash animation)
            cur_repr = int(spr.pixels[1, 1]) if (spr.pixels.shape[0] > 1 and spr.pixels.shape[1] > 1) else int(spr.pixels.flat[0])
            if cur_repr != b["pixels_repr"] and cur_repr >= 0 and b["pixels_repr"] >= 0:
                before_name    = COLOR_PALETTE.get(b["pixels_repr"], {}).get("label", str(b["pixels_repr"])).lower()
                after_name     = COLOR_PALETTE.get(cur_repr,           {}).get("label", str(cur_repr)).lower()
                cdx, cdy, cdw, cdh = self._to_display_bbox_visible(spr)
                # duplicate guard: look for a [change] line with the same sname and colours in
                # the step log of this frame (the target is a display name, so the sname is
                # used)
                already = any(
                    (f"color({before_name})_({after_name})" in line and f"sname({spr.name})" in line)
                    for line in self._step_log
                )
                if not already:
                    _t, _le = self._display_for(spr.name)
                    self._step_log.append(
                        f"[change]:[{_t}]:[sname({spr.name});color({before_name})_({after_name});position({cdx}_{cdy});bbox({cdw}_{cdh})]:"
                        f"{_le} at ({cdx},{cdy}) changes color from {before_name} to {after_name}."
                        f"|Object at ({cdx},{cdy}) changes color from {before_name} to {after_name}."
                    )
        # remaining steps
        # _action_count is incremented before step() is called, so the change is computed
        # from the action count of the last logged change.
        after_action_count = self._action_count
        before_for_log = self._last_logged_action_count
        if after_action_count != before_for_log:
            before_steps = max(0, 150 - before_for_log)
            after_steps  = max(0, 150 - after_action_count)
            if after_steps != before_steps and self._bar_pixel_len(before_steps) != self._bar_pixel_len(after_steps):
                self._last_logged_action_count = after_action_count
                # The step bar is drawn mirrored on the top and bottom rows (black =
                # remaining, white = used); each bar gets its own line. The budget (150) is
                # larger than the bar (64px), so the description uses the drawn length in
                # px; count(...) keeps the internal values.
                _bpx = self._bar_pixel_len(before_steps)
                _apx = self._bar_pixel_len(after_steps)
                if after_steps < before_steps:
                    # top: black is filled from the left, so the bar shrinks from the right
                    self._step_log.append(f"[change]:[steps]:[sname(step_top);count({before_steps})_({after_steps})]:The black step bar at the top shrinks from the right ({_bpx}→{_apx} px).|The black Object at the top shrinks from the right ({_bpx}→{_apx} px).")
                    # bottom: black is filled from the right, so the bar shrinks from the left
                    self._step_log.append(f"[change]:[steps]:[sname(step_bottom);count({before_steps})_({after_steps})]:The black step bar at the bottom shrinks from the left ({_bpx}→{_apx} px).|The black Object at the bottom shrinks from the left ({_bpx}→{_apx} px).")
                else:
                    self._step_log.append(f"[change]:[steps]:[sname(step_top);count({before_steps})_({after_steps})]:The black step bar at the top extends to the right ({_bpx}→{_apx} px).|The black Object at the top extends to the right ({_bpx}→{_apx} px).")
                    self._step_log.append(f"[change]:[steps]:[sname(step_bottom);count({before_steps})_({after_steps})]:The black step bar at the bottom extends to the left ({_bpx}→{_apx} px).|The black Object at the bottom extends to the left ({_bpx}→{_apx} px).")

    # Per-frame log

    def _append_frame_logs(self) -> None:
        """End of a frame: store the per-frame data. ActionLogState.snapshot_step() moves
        the step log into the frame list."""
        # A token that is fully covered by another sprite (barrier / matched orb) at the
        # end of the step is not visible, so its recolor lines are dropped. The check is
        # done at the end of the step because a barrier can return later in the same action.
        _occ_names = {s.name for s in self.current_level.get_sprites()
                      if s.name in ("token-yellow", "token-blue") and s.is_visible
                      and self._token_occluded(s)}
        if _occ_names:
            _tokens = {"token-yellow": "[change]:[yellow_token]:",
                       "token-blue": "[change]:[blue_token]:"}
            _drop = {_tokens[n] for n in _occ_names if n in _tokens}
            keep = [k for k, l in enumerate(self._step_log)
                    if not any(l.startswith(d) for d in _drop)]
            if len(keep) != len(self._step_log):
                self._step_log[:] = [self._step_log[k] for k in keep]
        if hasattr(self, "_frame_sprite_log"):
            self._frame_sprite_log.append(self.get_sprite_status())
        if hasattr(self, "_frame_nonsprite_log"):
            self._frame_nonsprite_log.append(self.get_nonsprite_status())
        self._log_state.snapshot_step()

    # Status of the session record

    def get_sprite_status(self) -> list[dict]:
        """Status of the visible sprites (sprite_status of the session record).

        Each entry: spr_id, name, label, tags, x, y, width, height, rotation.
        """
        result = []
        for spr in self.current_level.get_sprites():
            if not spr.is_visible:
                continue
            tags = list(spr._tags) if spr._tags else []
            # label from the tags first, then from the sprite name
            label = next(
                (TAG_DISPLAY_NAMES[t] for t in tags if t in TAG_DISPLAY_NAMES),
                TAG_DISPLAY_NAMES.get(spr.name, spr.name),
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
        """Status of the UI elements drawn directly, not as sprites (nonsprite_status of the session record).

        Each entry: { name, label, value, max, x, y, width, height }
        """
        result = []
        # The step bar is drawn mirrored at the top (y=0) and the bottom (y=63); each bar
        # has its own entry and name (step_top / step_bottom).
        result.append({
            "name":     "step_top",
            "label":    "Steps Remaining (Top)",
            "value":    self.tmbjb.current_steps,
            "max":      self.tmbjb.max_steps,
            "x":        0, "y":      0,
            "width":    64, "height": 1,
        })
        result.append({
            "name":     "step_bottom",
            "label":    "Steps Remaining (Bottom)",
            "value":    self.tmbjb.current_steps,
            "max":      self.tmbjb.max_steps,
            "x":        0, "y":      63,
            "width":    64, "height": 1,
        })
        # number of matched orbs
        result.append({
            "name":     "matched_orbs",
            "label":    "Matched Orb Pairs",
            "value":    len(self.matched_orbs),
            "max":      0,
            "x":        0, "y": 0,
            "width":    0, "height": 0,
        })
        return result

    def get_game_knowledge(self) -> dict:
        """Return GAME_KNOWLEDGE (the description of the game; not sent to the agents or the judges)."""
        return GAME_KNOWLEDGE
