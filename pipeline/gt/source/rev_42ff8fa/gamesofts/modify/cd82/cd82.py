"""
cd82.py  --  Crane Dipper 82
=============================
Painting puzzle: a bucket around the canvas is dipped to paint regions of the canvas.

Overview
--------
- A 10x10 canvas is in the middle of the screen.
- The bucket can be at 8 positions around the canvas.
- ACTION1-4 move the bucket to another position.
- ACTION5 dips the bucket and paints a region of the canvas with the selected color.
- ACTION6 clicks a color button (changes the paint color) or the crane arm (starts a
  dip animation).
- Goal: make the canvas match the target pattern in the top-left corner.
- The game is over when the step limit (100) is used up.

Sprites
-------
  target_pattern    : target image of the level (10x10)
  grid_background   : background with grid lines and borders
  bucket_horizontal : straight bucket (top / bottom / left / right positions)
  bucket_diagonal   : diagonal bucket (corner positions)
  crane_arm         : crane arm (dips like the bucket)
  color_button      : color button (click to change the paint color)
  canvas            : 10x10 canvas that is painted
  color_indicator   : bar showing the selected color
"""

from typing import cast

import numpy as np
from arcengine import (
    ActionInput,
    ARCBaseGame,
    Camera,
    GameAction,
    Level,
    RenderableUserDisplay,
    Sprite,
)

from gamesofts._action_log import ActionLogState, default_aggregator, compose_default_summary

# Named constants of the 16 ARC palette colors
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

# Sprite definitions
sprites = {
    # Crane arm: handle that moves during a dip (6w x 5h)
    "crane_arm": Sprite(
        pixels=[
            [LIGHT_GRAY, PURPLE, PURPLE, PURPLE, PURPLE, LIGHT_GRAY],
            [LIGHT_GRAY, PURPLE, PURPLE, PURPLE, PURPLE, LIGHT_GRAY],
            [LIGHT_GRAY, PURPLE, PURPLE, PURPLE, PURPLE, LIGHT_GRAY],
            [LIGHT_GRAY, LIGHT_GRAY, WHITE, WHITE, LIGHT_GRAY, LIGHT_GRAY],
            [TRANSPARENT, LIGHT_GRAY, LIGHT_GRAY, LIGHT_GRAY, LIGHT_GRAY, TRANSPARENT],
        ],
        name="crane_arm",
        visible=True,
        collidable=True,
        layer=2,
    ),
    # Target pattern of level 1 (white top half, purple bottom half)
    "target_pattern_1": Sprite(
        pixels=[
            [WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE],
            [WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE],
            [WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE],
            [WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE],
            [WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE],
            [PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE],
            [PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE],
            [PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE],
            [PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE],
            [PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE],
        ],
        name="target_pattern_1",
        visible=True,
        collidable=True,
    ),
    # Target pattern of level 2 (purple / orange diagonal split)
    "target_pattern_2": Sprite(
        pixels=[
            [PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, ORANGE],
            [PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, ORANGE, ORANGE],
            [PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, ORANGE, ORANGE, ORANGE],
            [PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, ORANGE, ORANGE, ORANGE, ORANGE],
            [PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE],
            [WHITE, WHITE, WHITE, WHITE, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE],
            [WHITE, WHITE, WHITE, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE],
            [WHITE, WHITE, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE],
            [WHITE, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE],
            [ORANGE, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE],
        ],
        name="target_pattern_2",
        visible=True,
        collidable=True,
    ),
    # Target pattern of level 3 (purple, orange, green, red)
    "target_pattern_3": Sprite(
        pixels=[
            [PURPLE, PURPLE, PURPLE, ORANGE, ORANGE, ORANGE, ORANGE, PURPLE, PURPLE, PURPLE],
            [PURPLE, PURPLE, PURPLE, ORANGE, ORANGE, ORANGE, ORANGE, PURPLE, PURPLE, GREEN],
            [PURPLE, PURPLE, PURPLE, ORANGE, ORANGE, ORANGE, ORANGE, PURPLE, GREEN, GREEN],
            [PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, GREEN, GREEN, GREEN],
            [PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, GREEN, GREEN, GREEN, GREEN],
            [PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, GREEN, GREEN, GREEN, GREEN, GREEN],
            [PURPLE, PURPLE, PURPLE, PURPLE, RED, GREEN, GREEN, GREEN, GREEN, GREEN],
            [PURPLE, PURPLE, PURPLE, RED, RED, GREEN, GREEN, GREEN, GREEN, GREEN],
            [PURPLE, PURPLE, RED, RED, RED, GREEN, GREEN, GREEN, GREEN, GREEN],
            [PURPLE, RED, RED, RED, RED, GREEN, GREEN, GREEN, GREEN, GREEN],
        ],
        name="target_pattern_3",
        visible=True,
        collidable=True,
    ),
    # Target pattern of level 4 (blue, orange, yellow, purple)
    "target_pattern_4": Sprite(
        pixels=[
            [BLUE, BLUE, BLUE, BLUE, BLUE, ORANGE, ORANGE, ORANGE, ORANGE, PURPLE],
            [BLUE, BLUE, BLUE, BLUE, BLUE, ORANGE, ORANGE, ORANGE, PURPLE, PURPLE],
            [BLUE, BLUE, BLUE, BLUE, BLUE, ORANGE, ORANGE, PURPLE, PURPLE, PURPLE],
            [YELLOW, YELLOW, YELLOW, BLUE, BLUE, ORANGE, PURPLE, PURPLE, PURPLE, PURPLE],
            [YELLOW, YELLOW, YELLOW, BLUE, BLUE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE],
            [YELLOW, YELLOW, YELLOW, BLUE, BLUE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE],
            [YELLOW, YELLOW, YELLOW, BLUE, BLUE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE],
            [BLUE, BLUE, BLUE, BLUE, BLUE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE],
            [BLUE, BLUE, BLUE, BLUE, BLUE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE],
            [BLUE, BLUE, BLUE, BLUE, BLUE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE],
        ],
        name="target_pattern_4",
        visible=True,
        collidable=True,
    ),
    # Target pattern of level 5 (green, blue, red, orange)
    "target_pattern_5": Sprite(
        pixels=[
            [GREEN, BLUE, BLUE, RED, RED, RED, RED, BLUE, BLUE, ORANGE],
            [GREEN, GREEN, BLUE, RED, RED, RED, RED, BLUE, ORANGE, ORANGE],
            [GREEN, GREEN, GREEN, RED, RED, RED, RED, ORANGE, ORANGE, ORANGE],
            [GREEN, GREEN, GREEN, GREEN, BLUE, BLUE, ORANGE, ORANGE, ORANGE, ORANGE],
            [GREEN, GREEN, GREEN, GREEN, GREEN, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE],
            [GREEN, GREEN, GREEN, GREEN, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE],
            [GREEN, GREEN, GREEN, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE],
            [GREEN, GREEN, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE],
            [GREEN, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE],
            [ORANGE, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE],
        ],
        name="target_pattern_5",
        visible=True,
        collidable=True,
    ),
    # Target pattern of level 6 (red, white, green, yellow)
    "target_pattern_6": Sprite(
        pixels=[
            [RED, RED, RED, PURPLE, PURPLE, PURPLE, PURPLE, RED, RED, RED],
            [RED, RED, RED, PURPLE, PURPLE, PURPLE, PURPLE, RED, RED, GREEN],
            [RED, RED, RED, PURPLE, PURPLE, PURPLE, PURPLE, RED, GREEN, GREEN],
            [YELLOW, YELLOW, YELLOW, RED, RED, RED, RED, GREEN, GREEN, GREEN],
            [YELLOW, YELLOW, YELLOW, RED, RED, RED, GREEN, GREEN, GREEN, GREEN],
            [YELLOW, YELLOW, YELLOW, RED, RED, GREEN, GREEN, GREEN, GREEN, GREEN],
            [YELLOW, YELLOW, YELLOW, RED, WHITE, GREEN, GREEN, GREEN, GREEN, GREEN],
            [RED, RED, RED, WHITE, WHITE, GREEN, GREEN, GREEN, GREEN, GREEN],
            [RED, RED, WHITE, WHITE, WHITE, GREEN, GREEN, GREEN, GREEN, GREEN],
            [RED, WHITE, WHITE, WHITE, WHITE, GREEN, GREEN, GREEN, GREEN, GREEN],
        ],
        name="target_pattern_6",
        visible=True,
        collidable=True,
    ),
    # Grid background: L-shaped grid lines and borders (64w x 18h)
    "grid_background": Sprite(
        pixels=[
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3],
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3],
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3],
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3],
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3],
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3],
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3],
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3],
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3],
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 4, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 4, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 4, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 4, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 4, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 4, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 4, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        ],
        name="grid_background",
        visible=True,
        collidable=True,
        layer=-1,
    ),
    # Diagonal bucket (17w x 17h)
    "bucket_diagonal": Sprite(
        pixels=[
            [-1, -1, -1, -1, -1, -1, LIGHT_GRAY, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [-1, -1, -1, -1, -1, LIGHT_GRAY, LIGHT_GRAY, LIGHT_GRAY, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [-1, -1, -1, -1, LIGHT_GRAY, LIGHT_GRAY, PURPLE, LIGHT_GRAY, LIGHT_GRAY, -1, -1, -1, -1, -1, -1, -1, -1],
            [-1, -1, -1, LIGHT_GRAY, LIGHT_GRAY, PURPLE, PURPLE, PURPLE, LIGHT_GRAY, LIGHT_GRAY, -1, -1, -1, -1, -1, -1, -1],
            [-1, -1, LIGHT_GRAY, LIGHT_GRAY, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, LIGHT_GRAY, LIGHT_GRAY, -1, -1, -1, -1, -1, -1],
            [-1, LIGHT_GRAY, LIGHT_GRAY, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, LIGHT_GRAY, LIGHT_GRAY, -1, -1, -1, -1, -1],
            [LIGHT_GRAY, LIGHT_GRAY, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, LIGHT_GRAY, LIGHT_GRAY, -1, -1, -1, -1],
            [-1, -1, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, LIGHT_GRAY, LIGHT_GRAY, -1, -1, -1],
            [-1, -1, -1, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, LIGHT_GRAY, LIGHT_GRAY, -1, -1],
            [-1, -1, -1, -1, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, LIGHT_GRAY, LIGHT_GRAY, -1],
            [-1, -1, -1, -1, -1, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, LIGHT_GRAY, LIGHT_GRAY],
            [-1, -1, -1, -1, -1, -1, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, LIGHT_GRAY, LIGHT_GRAY, -1],
            [-1, -1, -1, -1, -1, -1, -1, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, LIGHT_GRAY, LIGHT_GRAY, -1, -1],
            [-1, -1, -1, -1, -1, -1, -1, -1, PURPLE, PURPLE, PURPLE, PURPLE, LIGHT_GRAY, LIGHT_GRAY, -1, -1, -1],
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, PURPLE, PURPLE, LIGHT_GRAY, LIGHT_GRAY, -1, -1, -1, -1],
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, LIGHT_GRAY, LIGHT_GRAY, -1, -1, -1, -1, -1],
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, LIGHT_GRAY, -1, -1, -1, -1, -1, -1],
        ],
        name="bucket_diagonal",
        visible=True,
        collidable=True,
        layer=2,
    ),
    # Straight bucket, rotated for the top / bottom / left / right positions (14w x 9h)
    "bucket_horizontal": Sprite(
        pixels=[
            [LIGHT_GRAY, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, LIGHT_GRAY],
            [LIGHT_GRAY, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, LIGHT_GRAY],
            [LIGHT_GRAY, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, LIGHT_GRAY],
            [LIGHT_GRAY, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, LIGHT_GRAY],
            [LIGHT_GRAY, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, LIGHT_GRAY],
            [LIGHT_GRAY, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, LIGHT_GRAY],
            [LIGHT_GRAY, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, LIGHT_GRAY],
            [LIGHT_GRAY, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, PURPLE, LIGHT_GRAY],
            [LIGHT_GRAY, LIGHT_GRAY, LIGHT_GRAY, LIGHT_GRAY, LIGHT_GRAY, LIGHT_GRAY, LIGHT_GRAY, LIGHT_GRAY, LIGHT_GRAY, LIGHT_GRAY, LIGHT_GRAY, LIGHT_GRAY, LIGHT_GRAY, LIGHT_GRAY],
        ],
        name="bucket_horizontal",
        visible=True,
        collidable=True,
    ),
    # Color button (5w x 5h); the center color is the color it selects
    "color_button": Sprite(
        pixels=[
            [DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY],
            [DARK_GRAY, WHITE, WHITE, WHITE, DARK_GRAY],
            [DARK_GRAY, WHITE, WHITE, WHITE, DARK_GRAY],
            [DARK_GRAY, WHITE, WHITE, WHITE, DARK_GRAY],
            [DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY, DARK_GRAY],
        ],
        name="color_button",
        visible=True,
        collidable=True,
    ),
    # Canvas: the 10x10 area that is painted
    "canvas": Sprite(
        pixels=[
            [WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE],
            [WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE],
            [WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE],
            [WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE],
            [WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE],
            [WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE],
            [WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE],
            [WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE],
            [WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE],
            [WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE],
        ],
        name="canvas",
        visible=True,
        collidable=True,
    ),
    # Color indicator: bar under the selected color button (5w x 1h)
    "color_indicator": Sprite(
        pixels=[
            [WHITE, WHITE, WHITE, WHITE, WHITE],
        ],
        name="color_indicator",
        visible=True,
        collidable=True,
    ),
}

# Level definitions
levels = [
    # Level 1: two colors, top and bottom halves (white, purple)
    Level(
        sprites=[
            sprites["target_pattern_1"].clone().set_position(3, 3),
            sprites["grid_background"].clone(),
            sprites["bucket_horizontal"].clone().set_position(25, 24).set_rotation(180),
            sprites["color_button"].clone().set_position(35, 2),
            sprites["color_button"].clone().set_position(41, 2).color_remap(0, 15),
            sprites["canvas"].clone().set_position(27, 34),
            sprites["color_indicator"].clone().set_position(41, 7),
        ],
        grid_size=(64, 64),
    ),
    # Level 2: three colors, diagonal split (purple, orange, white)
    Level(
        sprites=[
            sprites["target_pattern_2"].clone().set_position(3, 3),
            sprites["grid_background"].clone(),
            sprites["bucket_horizontal"].clone().set_position(25, 24).set_rotation(180),
            sprites["color_button"].clone().set_position(32, 2),
            sprites["color_button"].clone().set_position(38, 2).color_remap(0, 15),
            sprites["color_button"].clone().set_position(44, 2).color_remap(0, 12),
            sprites["canvas"].clone().set_position(27, 34),
            sprites["color_indicator"].clone().set_position(38, 7),
        ],
        grid_size=(64, 64),
    ),
    # Level 3: four colors (purple, orange, green, red)
    Level(
        sprites=[
            sprites["crane_arm"].clone().set_position(29, 18).set_rotation(180),
            sprites["target_pattern_3"].clone().set_position(3, 3),
            sprites["grid_background"].clone(),
            sprites["bucket_horizontal"].clone().set_position(25, 24).set_rotation(180),
            sprites["color_button"].clone().set_position(21, 2),
            sprites["color_button"].clone().set_position(27, 2).color_remap(0, 15),
            sprites["color_button"].clone().set_position(33, 2).color_remap(0, 12),
            sprites["color_button"].clone().set_position(39, 2).color_remap(0, 11),
            sprites["color_button"].clone().set_position(45, 2).color_remap(0, 14),
            sprites["color_button"].clone().set_position(51, 2).color_remap(0, 8),
            sprites["color_button"].clone().set_position(57, 2).color_remap(0, 9),
            sprites["canvas"].clone().set_position(27, 34),
            sprites["color_indicator"].clone().set_position(27, 7),
        ],
        grid_size=(64, 64),
    ),
    # Level 4: four colors (blue, orange, yellow, purple)
    Level(
        sprites=[
            sprites["crane_arm"].clone().set_position(29, 18).set_rotation(180),
            sprites["target_pattern_4"].clone().set_position(3, 3),
            sprites["grid_background"].clone(),
            sprites["bucket_horizontal"].clone().set_position(25, 24).set_rotation(180),
            sprites["color_button"].clone().set_position(21, 2),
            sprites["color_button"].clone().set_position(27, 2).color_remap(0, 15),
            sprites["color_button"].clone().set_position(33, 2).color_remap(0, 12),
            sprites["color_button"].clone().set_position(39, 2).color_remap(0, 11),
            sprites["color_button"].clone().set_position(45, 2).color_remap(0, 14),
            sprites["color_button"].clone().set_position(51, 2).color_remap(0, 8),
            sprites["color_button"].clone().set_position(57, 2).color_remap(0, 9),
            sprites["canvas"].clone().set_position(27, 34),
            sprites["color_indicator"].clone().set_position(27, 7),
        ],
        grid_size=(64, 64),
    ),
    # Level 5: four colors (green, blue, red, orange)
    Level(
        sprites=[
            sprites["crane_arm"].clone().set_position(29, 18).set_rotation(180),
            sprites["target_pattern_5"].clone().set_position(3, 3),
            sprites["grid_background"].clone(),
            sprites["bucket_horizontal"].clone().set_position(25, 24).set_rotation(180),
            sprites["color_button"].clone().set_position(21, 2),
            sprites["color_button"].clone().set_position(27, 2).color_remap(0, 15),
            sprites["color_button"].clone().set_position(33, 2).color_remap(0, 12),
            sprites["color_button"].clone().set_position(39, 2).color_remap(0, 11),
            sprites["color_button"].clone().set_position(45, 2).color_remap(0, 14),
            sprites["color_button"].clone().set_position(51, 2).color_remap(0, 8),
            sprites["color_button"].clone().set_position(57, 2).color_remap(0, 9),
            sprites["canvas"].clone().set_position(27, 34),
            sprites["color_indicator"].clone().set_position(27, 7),
        ],
        grid_size=(64, 64),
    ),
    # Level 6: four colors (red, white, green, yellow)
    Level(
        sprites=[
            sprites["crane_arm"].clone().set_position(29, 18).set_rotation(180),
            sprites["target_pattern_6"].clone().set_position(3, 3),
            sprites["grid_background"].clone(),
            sprites["bucket_horizontal"].clone().set_position(25, 24).set_rotation(180),
            sprites["color_button"].clone().set_position(21, 2),
            sprites["color_button"].clone().set_position(27, 2).color_remap(0, 15),
            sprites["color_button"].clone().set_position(33, 2).color_remap(0, 12),
            sprites["color_button"].clone().set_position(39, 2).color_remap(0, 11),
            sprites["color_button"].clone().set_position(45, 2).color_remap(0, 14),
            sprites["color_button"].clone().set_position(51, 2).color_remap(0, 8),
            sprites["color_button"].clone().set_position(57, 2).color_remap(0, 9),
            sprites["canvas"].clone().set_position(27, 34),
            sprites["color_indicator"].clone().set_position(27, 7),
        ],
        grid_size=(64, 64),
    ),
]

BACKGROUND_COLOR = BLACK    # = 5
PADDING_COLOR    = DARK_GRAY  # = 4


# Step progress bar (RenderableUserDisplay)

class StepProgressBar(RenderableUserDisplay):
    """Progress bar of the remaining steps at the bottom of the screen.

    max_steps     : maximum number of steps of a level
    current_steps : remaining steps (game over at 0)
    """

    def __init__(self, max_steps: int):
        self.max_steps = max_steps
        self.current_steps = max_steps

    def set_steps(self, steps: int) -> None:
        """Set the remaining steps, clamped to 0..max_steps."""
        self.current_steps = max(0, min(steps, self.max_steps))

    def render_interface(self, frame: np.ndarray) -> np.ndarray:
        """Draw the bar on the bottom row (y=63) of the frame."""
        if self.max_steps == 0:
            return frame
        width = frame.shape[1]
        # filled width from the ratio of remaining steps
        ratio = self.current_steps / self.max_steps
        filled_width = round(width * ratio)
        filled_width = min(filled_width, width)
        for x in range(width):
            if x < filled_width:
                frame[63, x] = DARK_GRAY   # remaining part: dark gray
            else:
                frame[63, x] = BLACK       # used part: black
        return frame


# Color palette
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

# Tag -> display name
TAG_DISPLAY_NAMES: dict[str, str] = {
    "target":    "Target Pattern",
    "bucket":    "Bucket",
    "crane":     "Crane Arm",
    "button":    "Color Button",
    "canvas":    "Canvas",
    "indicator": "Color Indicator",
    "bg":        "Grid Background",
}

# Sprite name prefix -> display name (the sprites of this game have no tags)
SPRITE_NAME_DISPLAY: list[tuple[str, str]] = [
    # (name_prefix, EN_label)
    ("target_pattern",     "Target Pattern"),
    ("grid_background",    "Grid Background"),
    ("bucket_horizontal",  "Horizontal Bucket"),
    ("bucket_vertical",    "Vertical Bucket"),
    ("bucket_diagonal",    "Diagonal Bucket"),
    ("bucket",             "Bucket"),
    ("ActiveBasket",       "Active Basket"),
    ("ExampleDiagonal",    "Example Diagonal"),
    ("color_button",       "Color Button"),
    ("color_indicator",    "Color Indicator"),
    ("canvas",             "Canvas"),
    ("crane_arm",          "Crane Arm"),
    ("crane",              "Crane"),
]

def _lookup_sprite_label(sprite_name: str) -> str:
    """Display label of a sprite name (first matching prefix)."""
    for prefix, en in SPRITE_NAME_DISPLAY:
        if sprite_name.startswith(prefix):
            return en
    return sprite_name


# GAME_KNOWLEDGE: description of the game kept in the game source; not sent to the agents or the judges.
GAME_KNOWLEDGE: dict = {
    # color index -> {name, hex, label}
    "color_palette": {str(k): v for k, v in COLOR_PALETTE.items()},

    # tag -> display name
    "tag_display_names": TAG_DISPLAY_NAMES,

    # knowledge common to all levels
    "global_knowledge": {
        "game_id":    "cd82",
        "title":      "Crane Dipper 82",
        "description": (
            "A painting puzzle where you rotate a crane to dip a bucket into colors "
            "and paint regions of a canvas to match a target pattern."
        ),
        "default_grid_size": [64, 64],
        "num_levels": len(levels),

        "goal": (
            "Paint the canvas to exactly match the target pattern shown in the "
            "top-left corner, within the step limit."
        ),
        "win_condition":    "Canvas pixel array matches target_pattern pixel array exactly (ignoring diagonal mask).",
        "lose_condition":   "Step counter reaches 0 (no steps remaining).",

        "actions": {
            "ACTION1": {
                "key": "up",
                "effect": "Move the active basket one cell up within the 3x3 perimeter grid (col - 1). The active basket lives on the 8 perimeter cells (center excluded), so each successful move corresponds to a 45° rotation around the canvas; the rotation direction (clockwise vs counter-clockwise) depends on the starting side.",
                "restrictions": "No-op if the move would land on the center cell (1,1) or outside the 3x3 grid.",
                "step_cost": 1,
            },
            "ACTION2": {
                "key": "down",
                "effect": "Move the active basket one cell down within the 3x3 perimeter grid (col + 1). Each successful move is a 45° step around the canvas (direction depends on the starting side).",
                "restrictions": "No-op if the move would land on the center cell (1,1) or outside the 3x3 grid.",
                "step_cost": 1,
            },
            "ACTION3": {
                "key": "left",
                "effect": "Move the active basket one cell left within the 3x3 perimeter grid (row - 1). Each successful move is a 45° step around the canvas (direction depends on the starting side).",
                "restrictions": "No-op if the move would land on the center cell (1,1) or outside the 3x3 grid.",
                "step_cost": 1,
            },
            "ACTION4": {
                "key": "right",
                "effect": "Move the active basket one cell right within the 3x3 perimeter grid (row + 1). Each successful move is a 45° step around the canvas (direction depends on the starting side).",
                "restrictions": "No-op if the move would land on the center cell (1,1) or outside the 3x3 grid.",
                "step_cost": 1,
            },
            "ACTION5": {
                "key": "confirm/dip",
                "effect": "Dip the bucket: animate the active bucket into position and paint a region of the canvas with the selected color.",
                "restrictions": "Triggers an animation sequence; cannot act until animation completes.",
                "step_cost": 1,
            },
            "ACTION6": {
                "key": "click",
                "effect": "Click a color_button to change the active painting color, or click the crane_arm to trigger a dip animation.",
                "restrictions": "Click must land on a valid sprite (color_button or crane_arm).",
                "step_cost": 1,
            },
        },

        "sprite_roles": {
            "target_pattern":    "The goal image shown in the top-left. Canvas must match this exactly to win.",
            "grid_background":   "L-shaped grid overlay indicating the playfield boundaries.",
            "bucket_horizontal": "Straight bucket sprite placed at the active basket position (horizontal/vertical sides).",
            "bucket_diagonal":   "Diagonal bucket sprite placed at corner basket positions.",
            "crane_arm":         "Crane arm handle. Click (ACTION6) or dip (ACTION5) animates it to paint the canvas.",
            "color_button":      "Clickable color picker button. Center pixel color = selectable paint color.",
            "canvas":            "10x10 painting area. Regions are painted by dipping the bucket.",
            "color_indicator":   "1x5 bar showing the currently selected paint color.",
        },

        "mechanics": {
            "basket_positions": (
                "8 positions around a circle: top(180°), top-right(0°/diagonal), "
                "right(270°), bottom-right(90°/diagonal), bottom(0°), "
                "bottom-left(180°/diagonal), left(90°), top-left(270°/diagonal). "
                "Mapped via a 3x3 grid (excluding center)."
            ),
            "dip_animation": (
                "When dipping, the active bucket sprite moves toward the canvas center "
                "and back (7 sub-steps). At the farthest point, the corresponding canvas "
                "region is painted with the selected color."
            ),
            "crane_dip": (
                "When the crane_arm is clicked or activated by ACTION5, it animates "
                "similarly to a bucket dip, painting a cross-shaped region at the canvas center."
            ),
            "win_check": (
                "After each dip animation completes, the canvas pixels are compared to "
                "the target_pattern pixels (ignoring the diagonal mask positions). "
                "A match advances to the next level."
            ),
            "step_limit": "Each level allows 100 steps. Exceeding this causes game over.",
        },
    },

    # per-level knowledge
    "levels": [
        {
            "level_index": 1,
            "grid_size": [64, 64],
            "target_pattern": "target_pattern_1",
            "colors_available": [WHITE, PURPLE],
            "num_color_buttons": 2,
            "has_crane_arm": False,
            "difficulty": "easy",
            "description": "Two-color split (white top / purple bottom). Use top and bottom bucket positions.",
        },
        {
            "level_index": 2,
            "grid_size": [64, 64],
            "target_pattern": "target_pattern_2",
            "colors_available": [WHITE, PURPLE, ORANGE],
            "num_color_buttons": 3,
            "has_crane_arm": False,
            "difficulty": "easy",
            "description": "Three-color diagonal split (purple/orange/white). Use diagonal bucket positions.",
        },
        {
            "level_index": 3,
            "grid_size": [64, 64],
            "target_pattern": "target_pattern_3",
            "colors_available": [WHITE, PURPLE, ORANGE, YELLOW, GREEN, RED, BLUE],
            "num_color_buttons": 7,
            "has_crane_arm": True,
            "difficulty": "medium",
            "description": "Four-color complex pattern (purple/orange/green/red). Crane arm available.",
        },
        {
            "level_index": 4,
            "grid_size": [64, 64],
            "target_pattern": "target_pattern_4",
            "colors_available": [WHITE, PURPLE, ORANGE, YELLOW, GREEN, RED, BLUE],
            "num_color_buttons": 7,
            "has_crane_arm": True,
            "difficulty": "medium",
            "description": "Four-color pattern (blue/orange/yellow/purple). Crane arm available.",
        },
        {
            "level_index": 5,
            "grid_size": [64, 64],
            "target_pattern": "target_pattern_5",
            "colors_available": [WHITE, PURPLE, ORANGE, YELLOW, GREEN, RED, BLUE],
            "num_color_buttons": 7,
            "has_crane_arm": True,
            "difficulty": "hard",
            "description": "Four-color complex pattern (green/blue/red/orange). Crane arm available.",
        },
        {
            "level_index": 6,
            "grid_size": [64, 64],
            "target_pattern": "target_pattern_6",
            "colors_available": [WHITE, PURPLE, ORANGE, YELLOW, GREEN, RED, BLUE],
            "num_color_buttons": 7,
            "has_crane_arm": True,
            "difficulty": "hard",
            "description": "Four-color complex pattern (red/white/green/yellow). Crane arm available.",
        },
    ],
}


# Side of the canvas of each bucket position (active_basket_idx 0-7). Used in the
# descriptions only; the log params use 64x64 display coordinates.
_BASKET_POS_DESC_EN = {
    0: "the top",
    1: "the top-right corner",
    2: "the right",
    3: "the bottom-right corner",
    4: "the bottom",
    5: "the bottom-left corner",
    6: "the left",
    7: "the top-left corner",
}

# Painted canvas region per (basket_idx, is_crane): a bucket dip paints a half or a
# triangle, a crane arm dip paints a small region near the middle of an edge.
_CANVAS_PAINT_REGION_EN = {
    (0, False): "top half",
    (1, False): "top-right triangle",
    (2, False): "right half",
    (3, False): "bottom-right triangle",
    (4, False): "bottom half",
    (5, False): "bottom-left triangle",
    (6, False): "left half",
    (7, False): "top-left triangle",
    (0, True):  "top-center small region",
    (2, True):  "right-center small region",
    (4, True):  "bottom-center small region",
    (6, True):  "left-center small region",
}

# Role words used in the descriptions instead of raw sprite names (ActiveBasket,
# crane_arm, color_indicator, ...). The target in the prefix and the sname param are
# identifiers and stay unchanged.
# - there is only one bucket: "the bucket"
# - crane_arm looks like a small bucket (gray rim, selected color inside):
#   "the small bucket"
# Values are lower case with an article; looked up by name prefix.
_DESC_ROLE_WORDS: list[tuple[str, str]] = [
    # (name_prefix, en_role)
    ("ActiveBasket",      "the bucket"),
    ("bucket_horizontal", "the bucket"),
    ("bucket_diagonal",   "the bucket"),
    ("crane_arm",         "the small bucket"),
    ("color_indicator",   "the color indicator"),
]


def _desc_role_words(name: str) -> str:
    """Sprite name -> role word for the descriptions.

    Names not in the mapping (e.g. canvas, color_button) are returned unchanged.
    Callers capitalize the word at the start of a sentence.
    """
    for pref, en in _DESC_ROLE_WORDS:
        if name.startswith(pref):
            return en
    return name


def _cap(s: str) -> str:
    """Capitalize the first letter ("the bucket" -> "The bucket")."""
    return s[0].upper() + s[1:] if s else s


# Main game class

class Cd82(ARCBaseGame):
    """Crane Dipper 82.

    State
    -----
    basket_positions  : the 8 bucket positions, tuples (type, x, y, rotation, dx, dy)
    grid_pos_to_idx   : position index -> (col, row) on the 3x3 grid
    idx_to_grid_pos   : (col, row) -> position index
    active_basket_idx : current bucket position (0-7)
    selected_color    : current paint color (color index)
    is_dipping        : a dip animation is running
    dip_step          : current sub-step of the dip animation
    dip_direction     : 1 = forward, -1 = back
    dip_painted       : the canvas was painted in this dip
    bucket_start_pos  : position (x, y) of the dipping sprite at the start of the dip
    has_crane_arm     : the level has a crane arm
    max_steps         : maximum number of steps per level
    progress_bar      : step progress bar UI
    step_move_count   : number of navigation moves (ACTION1-4)
    click_used        : ACTION6 was used
    """

    def __init__(self) -> None:
        # Bucket positions: (type, x, y, rotation, dx, dy)
        # type     : "horizontal" (straight bucket) or "diagonal"
        # x, y     : position of the bucket sprite
        # rotation : rotation of the sprite
        # dx, dy   : movement per sub-step of a dip
        self.basket_positions = [
            ("horizontal", 25, 24, 180, 0, 1),    # 0: top
            ("diagonal",   33, 21,   0, -1, 1),   # 1: top-right
            ("horizontal", 38, 32, 270, -1, 0),   # 2: right
            ("diagonal",   33, 40,  90, -1, -1),  # 3: bottom-right
            ("horizontal", 25, 45,   0,  0, -1),  # 4: bottom
            ("diagonal",   14, 40, 180,  1, -1),  # 5: bottom-left
            ("horizontal", 17, 32,  90,  1,  0),  # 6: left
            ("diagonal",   14, 21, 270,  1,  1),  # 7: top-left
        ]
        # Position index -> (col, row) on a 3x3 grid; the center (1,1) is not used
        self.grid_pos_to_idx = {
            0: (0, 1),  # top: col=0, row=1
            1: (0, 2),  # top-right: col=0, row=2
            2: (1, 2),  # right
            3: (2, 2),  # bottom-right
            4: (2, 1),  # bottom
            5: (2, 0),  # bottom-left
            6: (1, 0),  # left
            7: (0, 0),  # top-left
        }
        # reverse mapping
        self.idx_to_grid_pos = {v: k for k, v in self.grid_pos_to_idx.items()}

        # Game state
        self.active_basket_idx: int = 0        # current bucket position (0-7)
        self.selected_color: int = PURPLE      # current paint color
        self.is_dipping: bool = False          # dip animation running
        self.dip_step: int = 0                 # dip sub-step counter
        self.dip_direction: int = 1            # 1 = forward, -1 = back
        self.dip_painted: bool = False         # painted in this dip
        self.bucket_start_pos: tuple = (0, 0)  # sprite position at the start of the dip
        self.has_crane_arm: bool = False        # level has a crane arm
        self.max_steps: int = 100              # maximum number of steps
        self.progress_bar = StepProgressBar(max_steps=self.max_steps)
        self.step_move_count: int = 0          # navigation moves
        self.click_used: bool = False          # ACTION6 used

        # ActionLogState holds the log buffers and the event flags; self.action_log is a
        # property on _log_state._step_log (see below).
        self._log_state = ActionLogState(
            aggregator   = default_aggregator,
            post_process = self._compose_summary,
        )
        self._frame_sprite_log:      list[list[dict]] = []
        self._frame_nonsprite_log:   list[list[dict]] = []

        # Camera
        camera = Camera(
            background=BACKGROUND_COLOR,
            letter_box=PADDING_COLOR,
            interfaces=[self.progress_bar],
        )
        super().__init__(
            game_id="cd82",
            levels=levels,
            camera=camera,
            available_actions=[1, 2, 3, 4, 5, 6],
        )

    def on_set_level(self, level: Level) -> None:
        """Reset the state at the start of a level."""
        self.active_basket_idx = 0
        self.selected_color = PURPLE
        self.is_dipping = False
        self.dip_step = 0
        self.dip_direction = 1
        self.dip_painted = False
        self.bucket_start_pos = (0, 0)
        self.click_used = False
        # whether the level has a crane arm
        self.has_crane_arm = any(s.name == "crane_arm" for s in level.get_sprites())
        self._rebuild_basket_sprites()
        self.step_move_count = 0
        self.click_used = False
        self.progress_bar.set_steps(self.max_steps)

        # [layout] lines (initial placement of the level) for these sprites and HUD only
        # (no background or decoration):
        #   target_pattern_* / color_button / canvas / color_indicator /
        #   ActiveBasket / crane_arm / step_budget (nonsprite)
        # The event is always set; the wrapper removes the lines from the action log
        # unless the layout option is on.
        # role is an identifier; role_en is the role word shown in the description
        # (the only bucket is "Bucket", crane_arm looks like a small bucket).
        _LAYOUT_NAME_RULES: list[tuple[str, str, str]] = [
            # (name_prefix, role, role_en)
            ("target_pattern",  "target",           "Target"),
            ("color_button",    "color_button",     "Color button"),
            ("color_indicator", "color_indicator",  "Color indicator"),
            ("canvas",          "canvas",           "Canvas"),
            ("ActiveBasket",    "selected_bucket",  "Bucket"),
            ("crane_arm",       "crane_arm",        "Small bucket"),
        ]
        _layout_rows: list[dict] = []
        for _spr in self.current_level.get_sprites():
            if not _spr.is_visible:
                continue
            _match = next(
                ((r, re) for pref, r, re in _LAYOUT_NAME_RULES
                 if _spr.name.startswith(pref)),
                None,
            )
            if _match is None:
                continue
            _role, _role_en = _match
            _dx, _dy, _dw, _dh = self._to_display_bbox(_spr)
            _layout_rows.append({
                "role":    _role,
                "role_en": _role_en,
                "sname":   _spr.name,
                "dx":      _dx, "dy": _dy,
                "dw":      _dw, "dh": _dh,
            })

        # step bar (step_budget is a nonsprite)
        try:
            _ns_status = self.get_nonsprite_status() or []
        except Exception:
            _ns_status = []
        for _ns in _ns_status:
            if _ns.get("name") != "step_budget":
                continue
            _layout_rows.append({
                "role":    "steps",
                "sname":   "step_budget",
                "dx":      int(_ns.get("x", 0)),
                "dy":      int(_ns.get("y", 0)),
                "dw":      int(_ns.get("width", 0)),
                "dh":      int(_ns.get("height", 0)),
            })

        if _layout_rows:
            self._set_event("initial_layout", _layout_rows)

    def _rebuild_basket_sprites(self) -> None:
        """Remove all bucket sprites (bucket_horizontal / bucket_diagonal /
        ActiveBasket / ExampleDiagonal) and the crane arm, then place the bucket and the
        crane arm of the current position.

        Otherwise the static bucket_horizontal of the level definition would stay
        visible together with ActiveBasket.
        """
        level = self.current_level
        # remove the existing bucket and crane sprites (static and dynamic)
        stale = [
            s for s in level.get_sprites()
            if s.name.startswith("bucket_")
            or s.name.startswith("ActiveBasket")
            or s.name.startswith("ExampleDiagonal")
            or s.name == "crane_arm"
        ]
        for spr in stale:
            level.remove_sprite(spr)
        self._place_active_bucket()
        self._place_crane_arm()

    def _place_active_bucket(self) -> None:
        """Place the bucket sprite of active_basket_idx."""
        btype, bx, by, brot, _, _ = self.basket_positions[self.active_basket_idx]
        if btype == "horizontal":
            bucket = sprites["bucket_horizontal"].clone()
        else:
            bucket = sprites["bucket_diagonal"].clone()
        bucket.set_position(bx, by).set_rotation(brot)
        bucket.color_remap(PURPLE, self.selected_color)
        bucket.set_name("ActiveBasket")
        bucket.set_layer(2)
        self.current_level.add_sprite(bucket)

    def _refresh_active_bucket(self) -> None:
        """Replace the ActiveBasket sprite (syncs color and position)."""
        existing = self.current_level.get_sprites_by_name("ActiveBasket")
        for spr in existing:
            self.current_level.remove_sprite(spr)
        self._place_active_bucket()
        self._place_crane_arm()

    def _place_crane_arm(self) -> None:
        """On levels with a crane arm, place it when active_basket_idx is a straight
        position (even index 0, 2, 4, 6)."""
        if not self.has_crane_arm:
            return
        # remove the existing crane arm
        existing = self.current_level.get_sprites_by_name("crane_arm")
        for spr in existing:
            self.current_level.remove_sprite(spr)
        # shown at straight positions (even index) only
        if self.active_basket_idx not in [0, 2, 4, 6]:
            return
        # offset and rotation per position
        arm_config: dict[int, dict] = {
            0: {"offset": (4, -6), "rotation": 180},
            2: {"offset": (10, 4), "rotation": 270},
            4: {"offset": (4, 10), "rotation": 0},
            6: {"offset": (-6, 4), "rotation": 90},
        }
        cfg = arm_config[self.active_basket_idx]
        _, bx, by, _, _, _ = self.basket_positions[self.active_basket_idx]
        arm = sprites["crane_arm"].clone()
        rotation = cast(int, cfg["rotation"])
        offset = cast(tuple[int, int], cfg["offset"])
        arm.set_rotation(rotation)
        arm.set_position(bx + offset[0], by + offset[1])
        arm.color_remap(PURPLE, self.selected_color)
        self.current_level.add_sprite(arm)

    def _get_crane_arm_at(self, basket_idx: int) -> Sprite | None:
        """Crane arm sprite of the given position index, or None."""
        rotation_map = {0: 180, 2: 270, 4: 0, 6: 90}
        if basket_idx not in rotation_map:
            return None
        target_rot = rotation_map[basket_idx]
        for spr in self.current_level.get_sprites():
            if spr.name == "crane_arm" and spr.rotation == target_rot:
                return spr
        return None

    def _navigate_basket(self, direction: int) -> None:
        """Move the bucket position for ACTION1-4.

        direction -> grid move:
            1 (ACTION1, key=up)   : col -= 1
            2 (ACTION2, key=down) : col += 1
            3 (ACTION3, key=left) : row -= 1
            4 (ACTION4, key=right): row += 1
            col is the vertical axis (0 = top, 2 = bottom), row the horizontal axis
            (0 = left, 2 = right).

        The 8 positions (the center (1,1) is not used):
            7  0  1     7=top_left    0=top     1=top_right
            6  .  2     6=left        .=center  2=right
            5  4  3     5=bottom_left 4=bottom  3=bottom_right

        A move outside the grid (col/row outside 0..2) or onto the center is a no-op.
        Otherwise active_basket_idx is updated and the bucket (and the crane arm, if
        any) are placed again with _refresh_active_bucket().

        Each move is a 45-degree step around the canvas; its direction depends on the
        start position:
            idx=0 (top)    + ACTION3 (left)  -> idx=7 (top_left)    : counter-clockwise
            idx=4 (bottom) + ACTION3 (left)  -> idx=5 (bottom_left) : clockwise
            idx=2 (right)  + ACTION1 (up)    -> idx=1 (top_right)   : counter-clockwise
            idx=6 (left)   + ACTION1 (up)    -> idx=7 (top_left)    : clockwise
        At most 2 of the 4 directions are valid from each position.
        """
        col, row = self.grid_pos_to_idx[self.active_basket_idx]
        if direction == 1:
            new_col, new_row = (max(0, col - 1), row)
        elif direction == 2:
            new_col, new_row = (min(2, col + 1), row)
        elif direction == 3:
            new_col, new_row = (col, max(0, row - 1))
        elif direction == 4:
            new_col, new_row = (col, min(2, row + 1))
        else:
            return
        # the center (1,1) is not a position
        if (new_col, new_row) == (1, 1):
            return
        new_idx = self.idx_to_grid_pos.get((new_col, new_row))
        if new_idx is not None and new_idx != self.active_basket_idx:
            self.active_basket_idx = new_idx
            self._refresh_active_bucket()

    def _handle_click(self, screen_x: int, screen_y: int) -> None:
        """Click of ACTION6 on a color button or the crane arm."""
        grid_pos = self.camera.display_to_grid(screen_x, screen_y)
        if grid_pos is None:
            return
        gx, gy = grid_pos
        hit = self.current_level.get_sprite_at(gx, gy, ignore_collidable=True)
        if hit is None:
            return
        if hit.name == "crane_arm":
            # crane arm: start a dip
            arm_rotation_to_idx = {180: 0, 270: 2, 0: 4, 90: 6}
            arm_idx = arm_rotation_to_idx.get(hit.rotation)
            if arm_idx is not None:
                self._start_dip(arm_idx)
            return
        if hit.name.startswith("color_button"):
            # color button: change the paint color
            center_color = int(hit.pixels[2, 2])
            self.selected_color = center_color
            # move the color indicator
            indicators = self.current_level.get_sprites_by_name("color_indicator")
            if indicators:
                indicators[0].set_position(hit.x, hit.y + 5)
            self._refresh_active_bucket()

    def _start_dip(self, basket_idx: int) -> None:
        """Start the dip animation of the crane arm."""
        arm = self._get_crane_arm_at(basket_idx)
        if not arm:
            return
        self.is_dipping = True
        self.dip_step = 0
        self.dip_direction = 1
        self.bucket_start_pos = (arm.x, arm.y)
        self.dip_painted = False
        # sprite that moves during the dip
        self.dipping_sprite = arm
        self.dipping_basket_idx = basket_idx

    def _paint_canvas_crane(self, basket_idx: int) -> None:
        """Paint the canvas region of a crane arm dip.

        Depending on basket_idx, a small region in the middle of the top, bottom, left
        or right edge of the canvas is painted.
        """
        canvas_sprites = self.current_level.get_sprites_by_name("canvas")
        if not canvas_sprites:
            return
        canvas = canvas_sprites[0]
        old_pixels = canvas.pixels.copy()
        pixels = canvas.pixels.copy()
        if basket_idx == 0:           # top: middle of the top 3 rows
            pixels[0:3, 3:7] = self.selected_color
        elif basket_idx == 4:         # bottom: middle of the bottom 3 rows
            pixels[7:10, 3:7] = self.selected_color
        elif basket_idx == 6:         # left: middle of the left 3 columns
            pixels[3:7, 0:3] = self.selected_color
        elif basket_idx == 2:         # right: middle of the right 3 columns
            pixels[3:7, 7:10] = self.selected_color
        canvas.pixels = pixels
        # no paint line when the canvas does not change
        if not np.array_equal(old_pixels, pixels):
            self._log_canvas_paint(basket_idx, is_crane=True)

    def _log_canvas_paint(self, basket_idx: int, is_crane: bool) -> None:
        """Append the canvas paint line ([paint]:[canvas]:[...;color(...)]) to the step log."""
        c_label    = COLOR_PALETTE.get(self.selected_color, {}).get("label",    str(self.selected_color)).lower()
        region    = _CANVAS_PAINT_REGION_EN.get((basket_idx, is_crane), "a region")
        # top-left corner of the canvas (display coordinates)
        canvas_sprites = self.current_level.get_sprites_by_name("canvas")
        if canvas_sprites:
            cdx, cdy, cdw, cdh = self._to_display_bbox(canvas_sprites[0])
        else:
            cdx, cdy = 0, 0
        self.action_log.append(
            f"[paint]:[canvas]:[sname(canvas);position({cdx}_{cdy});bbox({cdw}_{cdh});color({c_label})]:"
            f"The {region} of the canvas at ({cdx},{cdy}) is repainted {c_label}."
            f"|The {region} of the Object at ({cdx},{cdy}) is repainted {c_label}."
        )

    def step(self) -> None:
        """Process one frame; called by ARCBaseGame for every frame.

        Flow:
          1. clear the step log
          2. update the step progress bar
          3. step limit check (game over)
          4. during a dip animation: advance one sub-step
          5. navigation (ACTION1-4), dip (ACTION5) or click (ACTION6)
          6. detect the changes and log them
          7. store the per-frame buffers
        """
        # clear the step log
        self.action_log    = []

        # snapshot before the step (for change detection)
        _before_sprites = {
            spr.name: {
                "x": spr.x, "y": spr.y,
                "width": spr.width, "height": spr.height,
                "rotation": spr.rotation,
                "visible": spr.is_visible,
            }
            for spr in self.current_level.get_sprites()
        }
        _before_steps = self.progress_bar.current_steps
        _before_color = self.selected_color
        _before_idx   = self.active_basket_idx

        # game logic

        # update the progress bar
        self.progress_bar.set_steps(self.max_steps - self._action_count)

        # step limit reached: game over
        if self._action_count >= self.max_steps:
            self.lose()
            self.complete_action()
            self._set_event("gameover", {
                "en": "[gameover]:[game]:[]:The step budget is exhausted, game over.|Game over.",
            })
            if hasattr(self, "_frame_sprite_log"):
                self._frame_sprite_log.append(self.get_sprite_status())
            if hasattr(self, "_frame_nonsprite_log"):
                self._frame_nonsprite_log.append(self.get_nonsprite_status())
            self._log_state.snapshot_step()
            return

        # dip animation running
        if self.is_dipping:
            self._tick_dip_animation()
            # change detection
            self._detect_and_log_diffs(_before_sprites, _before_steps, _before_color, _before_idx)
            if hasattr(self, "_frame_sprite_log"):
                self._frame_sprite_log.append(self.get_sprite_status())
            if hasattr(self, "_frame_nonsprite_log"):
                self._frame_nonsprite_log.append(self.get_nonsprite_status())
            self._log_state.snapshot_step()
            return

        # actions
        action = self.action.id
        if action == GameAction.ACTION1:
            self._navigate_basket(1)
            self.step_move_count += 1
            self.complete_action()
        elif action == GameAction.ACTION2:
            self._navigate_basket(2)
            self.step_move_count += 1
            self.complete_action()
        elif action == GameAction.ACTION3:
            self._navigate_basket(3)
            self.step_move_count += 1
            self.complete_action()
        elif action == GameAction.ACTION4:
            self._navigate_basket(4)
            self.step_move_count += 1
            self.complete_action()
        elif action == GameAction.ACTION5:
            # dip the bucket at its current position
            self._start_dip_from_bucket()
            self.step_move_count = 0
            self.click_used = False
        elif action == GameAction.ACTION6:
            data = self.action.data
            if "x" in data and "y" in data:
                self._handle_click(data["x"], data["y"])
                self.click_used = True
            if not self.is_dipping:
                self.complete_action()
        else:
            self.complete_action()

        # change detection and per-frame logs
        self._detect_and_log_diffs(_before_sprites, _before_steps, _before_color, _before_idx)

        if hasattr(self, "_frame_sprite_log"):
            self._frame_sprite_log.append(self.get_sprite_status())
        if hasattr(self, "_frame_nonsprite_log"):
            self._frame_nonsprite_log.append(self.get_nonsprite_status())
        self._log_state.snapshot_step()

    def _start_dip_from_bucket(self) -> None:
        """Start the dip of the bucket at the current position (ACTION5)."""
        btype, bx, by, brot, dx, dy = self.basket_positions[self.active_basket_idx]
        # find the bucket sprite
        bucket_spr = None
        for spr in self.current_level.get_sprites():
            if spr.name == "ActiveBasket":
                bucket_spr = spr
                break
        if not bucket_spr:
            self.complete_action()
            return
        self.is_dipping = True
        self.dip_step = 0
        self.dip_direction = 1
        self.bucket_start_pos = (bucket_spr.x, bucket_spr.y)
        self.dip_painted = False
        self.dipping_sprite = bucket_spr
        self.dipping_basket_idx = self.active_basket_idx
        self._dip_dx = dx
        self._dip_dy = dy

    def _tick_dip_animation(self) -> None:
        """Advance the dip animation (bucket or crane arm) by one sub-step."""
        if not hasattr(self, "dipping_sprite") or self.dipping_sprite is None:
            self.is_dipping = False
            self.complete_action()
            return

        # movement per sub-step
        if hasattr(self, "_dip_dx"):
            dx, dy = self._dip_dx, self._dip_dy
        else:
            arm_dir_map = {0: (0, 2), 2: (-2, 0), 4: (0, -2), 6: (2, 0)}
            dx, dy = arm_dir_map.get(self.dipping_basket_idx, (0, 0))

        if self.dip_direction == 1:
            # forward phase
            self.dipping_sprite.move(dx, dy)
            self.dip_step += 1
            if self.dip_step >= 7:
                if not self.dip_painted:
                    # _dip_dx set: bucket dip (ACTION5), paints a large region;
                    # not set: crane arm dip (ACTION6), paints a small region
                    if hasattr(self, "_dip_dx"):
                        self._paint_canvas(self.dipping_basket_idx)
                    else:
                        self._paint_canvas_crane(self.dipping_basket_idx)
                    self.dip_painted = True
                self.dip_direction = -1
        else:
            # back phase
            self.dipping_sprite.move(-dx, -dy)
            self.dip_step -= 1
            if self.dip_step <= 0:
                self.dipping_sprite.set_position(*self.bucket_start_pos)
                self.dipping_sprite = None
                self.is_dipping = False
                if hasattr(self, "_dip_dx"):
                    del self._dip_dx
                    del self._dip_dy
                self._check_win_condition()
                self.complete_action()

    def _paint_canvas(self, basket_idx: int) -> None:
        """Paint the canvas region of a bucket dip with the selected color.

        A straight position paints a half of the canvas, a diagonal position a
        triangle.
        """
        canvas_sprites = self.current_level.get_sprites_by_name("canvas")
        if not canvas_sprites:
            return
        canvas = canvas_sprites[0]
        old_pixels = canvas.pixels.copy()
        pixels = canvas.pixels.copy()
        btype = self.basket_positions[basket_idx][0]
        _, _, _, rot, _, _ = self.basket_positions[basket_idx]
        if btype == "horizontal":
            if rot == 180:        # top
                pixels[0:5, :] = self.selected_color
            elif rot == 0:        # bottom
                pixels[5:10, :] = self.selected_color
            elif rot == 90:       # left
                pixels[:, 0:5] = self.selected_color
            elif rot == 270:      # right
                pixels[:, 5:10] = self.selected_color
        else:
            # diagonal: triangle
            if rot == 180:        # bottom-left
                for i in range(10):
                    pixels[i, 0 : i + 1] = self.selected_color
            elif rot == 90:       # bottom-right
                for i in range(10):
                    pixels[i, 9 - i : 10] = self.selected_color
            elif rot == 0:        # top-right
                for i in range(10):
                    pixels[i, i:10] = self.selected_color
            elif rot == 270:      # top-left
                for i in range(10):
                    pixels[i, 0 : 10 - i] = self.selected_color
        canvas.pixels = pixels
        # no paint line when the canvas does not change
        if not np.array_equal(old_pixels, pixels):
            self._log_canvas_paint(basket_idx, is_crane=False)

    def _check_win_condition(self) -> None:
        """Compare the canvas with the target pattern; on a match go to the next level."""
        canvas_sprites = self.current_level.get_sprites_by_name("canvas")
        # find the target pattern
        target_sprites = [
            s for s in self.current_level.get_sprites()
            if s.name.startswith("target_pattern_")
        ]
        if not canvas_sprites or not target_sprites:
            return
        canvas_pix = canvas_sprites[0].pixels
        target_pix = target_sprites[0].pixels
        # the two diagonals are excluded from the comparison
        mask = np.ones((10, 10), dtype=bool)
        for i in range(10):
            mask[i, i] = False
            mask[i, 9 - i] = False
        if np.array_equal(canvas_pix[mask], target_pix[mask]):
            self._set_event("win", {
                "en": "[win]:[game]:[]:The canvas matches the target pattern, the level is cleared.|The level is cleared.",
            })
            self.next_level()

    def _to_display_xy(self, x: int, y: int) -> tuple[int, int]:
        """Grid coordinates -> 64x64 display coordinates (same integer formula as the
        arcengine camera).

        All positions in the log params and descriptions use this conversion.
        """
        cam = self.camera
        arc_scale = min(64 // cam.width, 64 // cam.height)
        x_off = (64 - cam.width  * arc_scale) // 2
        y_off = (64 - cam.height * arc_scale) // 2
        return (x - cam.x) * arc_scale + x_off, (y - cam.y) * arc_scale + y_off


    def _to_display_bbox(self, spr) -> tuple[int, int, int, int]:
        """Bounding box of a sprite in 64x64 display coordinates: (dx, dy, dw, dh).
        Used for the position and bbox params of the log.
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

    def _bar_pixel_len(self, value: int) -> int:
        """Remaining steps -> filled pixels of the step bar (64 px wide, bottom row y=63).

        Same formula as StepProgressBar.render_interface (round, clamped to width 64).
        Used to skip log lines without a visible change.
        """
        width = 64
        max_steps = self.progress_bar.max_steps
        if max_steps == 0:
            return 0
        ratio = value / max_steps
        filled = round(width * ratio)
        return min(filled, width)

    def _detect_and_log_diffs(
        self,
        before_sprites: dict,
        before_steps: int,
        before_color: int,
        before_idx: int,
    ) -> None:
        """Detect the changes of the step and append them to the step log.

        Line format: [verb]:[target]:[params]:description
        - params: [name(value)] for a value or [name(from)_(to)] for a change
        - description: a sentence describing the change (the description part of a GT line)
        - positions are 64x64 display coordinates (self._to_display_xy)
        """
        after_sprites = {spr.name: spr for spr in self.current_level.get_sprites()}

        # appear: new sprite, or hidden -> visible
        for name, spr in after_sprites.items():
            b = before_sprites.get(name)
            if b is None or (not b["visible"] and spr.is_visible):
                dx, dy, dw, dh = self._to_display_bbox(spr)
                _role_en = _desc_role_words(name)
                self.action_log.append(
                    f"[appear]:[{name}]:[sname({name});position({dx}_{dy});bbox({dw}_{dh})]:"
                    f"{_cap(_role_en)} appears at ({dx},{dy})."
                    f"|Object appears at ({dx},{dy})."
                )

        # disappear: sprite removed, or visible -> hidden
        # the bbox comes from the snapshot because the sprite may no longer exist
        cam = self.camera
        _arc_scale = min(64 // cam.width, 64 // cam.height)
        for name, b in before_sprites.items():
            spr = after_sprites.get(name)
            gone = spr is None and b["visible"]
            hid  = spr is not None and b["visible"] and not spr.is_visible
            if gone or hid:
                bdx, bdy = self._to_display_xy(b["x"], b["y"])
                bdw = b["width"]  * _arc_scale
                bdh = b["height"] * _arc_scale
                _role_en = _desc_role_words(name)
                self.action_log.append(
                    f"[disappear]:[{name}]:[sname({name});position({bdx}_{bdy});bbox({bdw}_{bdh})]:"
                    f"{_cap(_role_en)} disappears from ({bdx},{bdy})."
                    f"|Object disappears from ({bdx},{bdy})."
                )

        # move / rotate (visible sprites only)
        # On navigation (active_basket_idx changed) ActiveBasket is removed and created
        # again with a new position, rotation and shape, so a diff by name would be
        # wrong (the visible change is a 45-degree step around the canvas, not the
        # internal rotation value). Then the automatic move/rotate lines of ActiveBasket
        # are skipped and only the navigation line below is logged. Real moves without
        # navigation (e.g. during a dip) are detected as usual.
        nav_happened = (before_idx != self.active_basket_idx)
        for name, spr in after_sprites.items():
            if not spr.is_visible:
                continue
            b = before_sprites.get(name)
            if b is None or not b["visible"]:
                continue
            if name == "ActiveBasket" and nav_happened:
                continue
            if (spr.x, spr.y) != (b["x"], b["y"]):
                bdx, bdy = self._to_display_xy(b["x"], b["y"])
                adx, ady, adw, adh = self._to_display_bbox(spr)
                _role_en = _desc_role_words(name)
                self.action_log.append(
                    f"[move]:[{name}]:[sname({name});position({bdx}_{bdy})_({adx}_{ady});bbox({adw}_{adh})]:"
                    f"{_cap(_role_en)} moves from ({bdx},{bdy}) to ({adx},{ady})."
                    f"|Object moves from ({bdx},{bdy}) to ({adx},{ady})."
                )
            if spr.rotation != b["rotation"]:
                _rdx, _rdy, _rdw, _rdh = self._to_display_bbox(spr)
                _role_en = _desc_role_words(name)
                self.action_log.append(
                    f"[rotate]:[{name}]:[sname({name});position({_rdx}_{_rdy});bbox({_rdw}_{_rdh});angle({b['rotation']})_({spr.rotation})]:"
                    f"{_cap(_role_en)} at ({_rdx},{_rdy}) rotates from {b['rotation']}° to {spr.rotation}°."
                    f"|Object at ({_rdx},{_rdy}) rotates from {b['rotation']}° to {spr.rotation}°."
                )

        # non-sprite values
        if self.progress_bar.current_steps != before_steps and self._bar_pixel_len(before_steps) != self._bar_pixel_len(self.progress_bar.current_steps):
            _after_steps = self.progress_bar.current_steps
            # When the budget is larger than the 64 px bar, the counter is not visible on
            # screen: the description gives the drawn length (P->Q px); count keeps the
            # internal value.
            _px_mode = self.progress_bar.max_steps > 64
            if _px_mode:
                _b_disp = f"{self._bar_pixel_len(before_steps)}→{self._bar_pixel_len(_after_steps)} px"
            else:
                _b_disp    = f"{before_steps}→{_after_steps}"
            if _after_steps < before_steps:
                _en_tail = _b_disp if _px_mode else f"{_b_disp} steps remain"
                self.action_log.append(
                    f"[change]:[steps]:[sname(step_budget);count({before_steps})_({_after_steps})]:"
                    f"The dark-gray step bar at the bottom shrinks from the right ({_en_tail})."
                    f"|The dark-gray Object at the bottom shrinks from the right ({_b_disp})."
                )
            else:
                _en_tail = _b_disp if _px_mode else f"{_b_disp} steps"
                self.action_log.append(
                    f"[change]:[steps]:[sname(step_budget);count({before_steps})_({_after_steps})]:"
                    f"The dark-gray step bar at the bottom extends to the right ({_en_tail})."
                    f"|The dark-gray Object at the bottom extends to the right ({_b_disp})."
                )
        if self.selected_color != before_color:
            _b_name    = COLOR_PALETTE.get(before_color,      {}).get("label",    str(before_color)).lower()
            _a_name    = COLOR_PALETTE.get(self.selected_color, {}).get("label",    str(self.selected_color)).lower()
            # ActiveBasket / crane_arm follow selected_color through color_remap; this
            # pixel change is not found by the automatic diff, so it is logged here.
            for _crname in ("ActiveBasket", "crane_arm"):
                for _spr in self.current_level.get_sprites_by_name(_crname):
                    if not _spr.is_visible:
                        continue
                    _sdx, _sdy, _sdw, _sdh = self._to_display_bbox(_spr)
                    _role_en = _desc_role_words(_spr.name)
                    self.action_log.append(
                        f"[change]:[{_spr.name}]:[sname({_spr.name});color({_b_name})_({_a_name});position({_sdx}_{_sdy});bbox({_sdw}_{_sdh})]:"
                        f"{_cap(_role_en)} at ({_sdx},{_sdy}) changes color from {_b_name} to {_a_name}."
                        f"|Object at ({_sdx},{_sdy}) changes color from {_b_name} to {_a_name}."
                    )
        if self.active_basket_idx != before_idx:
            # 8 positions x 45 degrees = one turn. A move to a neighbor is clockwise (+1)
            # or counter-clockwise (-1 = +7 mod 8); other jumps use a fallback sentence.
            # params use 64x64 display coordinates (so that a viewer can draw an arrow);
            # the description uses the side names.
            _delta = (self.active_basket_idx - before_idx) % 8
            _b_gx, _b_gy = self.basket_positions[before_idx][1],          self.basket_positions[before_idx][2]
            _a_gx, _a_gy = self.basket_positions[self.active_basket_idx][1], self.basket_positions[self.active_basket_idx][2]
            _b_dx, _b_dy = self._to_display_xy(_b_gx, _b_gy)
            _a_dx, _a_dy = self._to_display_xy(_a_gx, _a_gy)
            # bbox of the bucket sprite (named "ActiveBasket")
            _bsprs = self.current_level.get_sprites_by_name("ActiveBasket")
            _ab_dw, _ab_dh = (0, 0)
            if _bsprs:
                _, _, _ab_dw, _ab_dh = self._to_display_bbox(_bsprs[0])
            # The bucket shape depends on the position (corner 17x17, side 14x9 / 9x14).
            # The area of the old shape also changes, so the bbox is the element-wise max
            # of the sizes before and after the move.
            _b_snap = before_sprites.get("ActiveBasket")
            if _b_snap is not None:
                _arc_b = min(64 // self.camera.width, 64 // self.camera.height)
                _ab_dw = max(_ab_dw, int(_b_snap["width"])  * _arc_b)
                _ab_dh = max(_ab_dh, int(_b_snap["height"]) * _arc_b)
            _b_desc    = _BASKET_POS_DESC_EN[before_idx]
            _a_desc    = _BASKET_POS_DESC_EN[self.active_basket_idx]
            if _delta == 1:
                _en_dir = "clockwise"
            elif _delta == 7:
                _en_dir = "counter-clockwise"
            else:
                _en_dir = None
            if _en_dir is not None:
                self.action_log.append(
                    f"[move]:[active_basket]:[sname(ActiveBasket);position({_b_dx}_{_b_dy})_({_a_dx}_{_a_dy});bbox({_ab_dw}_{_ab_dh})]:"
                    f"The bucket position rotates 45° {_en_dir} around the canvas from {_b_desc} to {_a_desc}."
                    f"|Object rotates 45° {_en_dir} around the Object from {_b_desc} to {_a_desc}."
                )
            else:
                self.action_log.append(
                    f"[move]:[active_basket]:[sname(ActiveBasket);position({_b_dx}_{_b_dy})_({_a_dx}_{_a_dy});bbox({_ab_dw}_{_ab_dh})]:"
                    f"The bucket position moves from {_b_desc} to {_a_desc} around the canvas."
                    f"|Object moves from {_b_desc} to {_a_desc} around the Object."
                )

    def _get_valid_actions(self) -> list[ActionInput]:
        """Currently valid actions (for arcengine)."""
        actions: list[ActionInput] = []

        # after a click only ACTION5 is allowed
        if self.click_used:
            actions.append(ActionInput(id=GameAction.ACTION5))
            return actions

        # 6 or more navigation moves: color button clicks only
        if self.step_move_count >= 6:
            actions.extend(self._get_clickable_actions())
            return actions

        # 3-5 moves: navigation, color button clicks and crane arm click
        if self.step_move_count >= 3:
            for action_id in [1, 2, 3, 4]:
                actions.append(ActionInput(id=GameAction.from_id(action_id)))
            actions.extend(self._get_clickable_actions())
            actions.extend(self._get_crane_click_actions())
            return actions

        # otherwise: navigation and crane arm click
        for action_id in [1, 2, 3, 4]:
            actions.append(ActionInput(id=GameAction.from_id(action_id)))
        actions.extend(self._get_crane_click_actions())
        return actions

    def _get_clickable_actions(self) -> list[ActionInput]:
        """Click actions on the color buttons."""
        result: list[ActionInput] = []
        scale, offset_x, offset_y = self.camera._calculate_scale_and_offset()
        for spr in self.current_level.get_sprites():
            if spr.name.startswith("color_button"):
                dx = (spr.x + 2) * scale + offset_x
                dy = (spr.y + 2) * scale + offset_y
                result.append(ActionInput(id=GameAction.ACTION6, data={"x": dx, "y": dy}))
        return result

    def _get_crane_click_actions(self) -> list[ActionInput]:
        """Click action on the crane arm (straight positions only)."""
        result: list[ActionInput] = []
        if self.active_basket_idx not in [0, 2, 4, 6]:
            return result
        arm = self._get_crane_arm_at(self.active_basket_idx)
        if arm:
            scale, offset_x, offset_y = self.camera._calculate_scale_and_offset()
            cx = (arm.x + arm.width // 2) * scale + offset_x
            cy = (arm.y + arm.height // 2) * scale + offset_y
            result.append(ActionInput(id=GameAction.ACTION6, data={"x": cx, "y": cy}))
        return result

    def _get_hidden_state(self) -> np.ndarray:
        """Hidden state vector (for arcengine)."""
        state = np.zeros((4, 4), dtype=np.int16)
        state[0, 0] = self.progress_bar.current_steps
        return state

    def _set_event(self, key: str, value) -> None:
        """Set a semantic event flag (read by post_process in get_action_log(); not
        part of the per-frame log)."""
        self._log_state.set_event(key, value)

    # self.action_log and self._frame_action_logs are properties on the ActionLogState
    # buffers.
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

    # Log interface called by the wrapper
    def reset_logs(self) -> None:
        self._log_state.reset()

    def get_action_log_frame(self) -> list[list[str]]:
        return self._log_state.get_frame_logs()

    def get_action_log(self) -> list[str]:
        return self._log_state.get_action_log()

    def _compose_summary(
        self,
        agg: list[str],
        events: dict,
    ) -> list[str]:
        """Post-process of the action log: adds the [reset]/[win]/[miss]/[gameover]/[layout]
        lines with compose_default_summary.
        """
        out = list(agg)
        return compose_default_summary(out, events)

    def get_sprite_status(self) -> list[dict]:
        """State of the visible sprites (sprite_status of the session record).
        Each item: { spr_id, name, label, tags, x, y, width, height, rotation }

        spr_id: Python id(spr), stable during a session even when the sprite moves.
        """
        result = []
        for spr in self.current_level.get_sprites():
            if not spr.is_visible:
                continue
            tags = list(spr._tags) if spr._tags else []
            # Most sprites have no tags: the label then comes from the sprite name prefix.
            label = next(
                (TAG_DISPLAY_NAMES[t] for t in tags if t in TAG_DISPLAY_NAMES),
                None,
            )
            if label is None:
                label = _lookup_sprite_label(spr.name)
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
        """State of the UI elements drawn directly, not as sprites (nonsprite_status of the session record).
        Each item: { name, label, value, max, x, y, width, height }
        """
        result = []
        # step progress bar: bottom row (y=63, 64 px wide)
        result.append({
            "name":     "step_budget",
            "label":    "Steps Remaining",
            "value":    self.progress_bar.current_steps,
            "max":      self.progress_bar.max_steps,
            "x":        0, "y":      63,
            "width":    64, "height": 1,
        })
        # current paint color
        result.append({
            "name":     "selected_color",
            "label":    "Selected Color",
            "value":    self.selected_color,
            "max":      15,
            "x":        0, "y":      0,
            "width":    1, "height": 1,
        })
        # current bucket position
        result.append({
            "name":     "active_basket_idx",
            "label":    "Active Basket Position",
            "value":    self.active_basket_idx,
            "max":      7,
            "x":        0, "y":      0,
            "width":    1, "height": 1,
        })
        return result

    def get_game_knowledge(self) -> dict:
        """Return GAME_KNOWLEDGE (the description of the game; not sent to the agents or the judges)."""
        return GAME_KNOWLEDGE
