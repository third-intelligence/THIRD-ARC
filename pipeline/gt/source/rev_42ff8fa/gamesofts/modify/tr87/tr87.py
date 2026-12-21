"""
tr87.py  --  Translation Rewrite 87
=====================================
A puzzle game in which symbol sequences are rewritten according to rewriting rules.

Overview
--------
- The screen holds two symbol sequences: an upper (input) row and a lower (output) row.
- Rewriting rule panels show the left-hand side (lhs) and right-hand side (rhs) of
  each rule. A rewrite holds when a part of the input matches an lhs and the
  corresponding part of the output matches its rhs.
- The selector (arrows above and below) marks the selected output symbol.
- ACTION1/ACTION2 cycle the selected symbol to the previous/next variant,
  ACTION3/ACTION4 move the selector left/right.
- The level is won when the input and output rows match all rules.
- The game is over when the moves budget reaches 0.

Sprites
-------
  rule_panel_blue    : background panel of a rule lhs (blue, 7x7)
  rule_panel_pink    : background panel of a rule rhs (pink, 7x7)
  rule_panel_yellow  : background panel of a rule rhs (yellow, 7x7)
  rule_divider       : divider across a rule panel (gray bar, width 11)
  symbol_setA[1-7]   : variants 1-7 of symbol set A (black 5x5 pattern)
  symbol_setB[1-7]   : variants 1-7 of symbol set B (black 5x5 pattern)
  symbol_setC[1-7]   : variants 1-7 of symbol set C (black 5x5 pattern)
  rule_highlight_bg  : highlight background of the win animation (white 9x9 panel)
  selector_top       : upper selector arrow
  selector_bot       : lower selector arrow (also used rotated by 180 degrees)
  selector_wide      : wide selector (for multi-symbol output units)

Actions
-------
  ACTION1: cycle the selected symbol to the previous variant
  ACTION2: cycle the selected symbol to the next variant
  ACTION3: move the selector left (decrease the selected index)
  ACTION4: move the selector right (increase the selected index)
"""

import math
import random
import re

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

# Sprite definitions
sprites = {
    # Background: gray 2x1 tile (repeated horizontally)
    "background": Sprite(
        pixels=[
            [GRAY, GRAY],
        ],
        name="background",
        visible=True,
        collidable=True,
        layer=-2,
    ),
    # Vertical background strip: gray 1x2 tile (repeated vertically)
    "background_strip": Sprite(
        pixels=[
            [GRAY],
            [GRAY],
        ],
        name="background_strip",
        visible=True,
        collidable=True,
        layer=-2,
    ),
    # Rule lhs panel: blue 7x7
    "rule_panel_blueA": Sprite(
        pixels=[
            [LIGHT_BLUE, LIGHT_BLUE, LIGHT_BLUE, LIGHT_BLUE, LIGHT_BLUE, LIGHT_BLUE, LIGHT_BLUE],
            [LIGHT_BLUE, LIGHT_BLUE, LIGHT_BLUE, LIGHT_BLUE, LIGHT_BLUE, LIGHT_BLUE, LIGHT_BLUE],
            [LIGHT_BLUE, LIGHT_BLUE, LIGHT_BLUE, LIGHT_BLUE, LIGHT_BLUE, LIGHT_BLUE, LIGHT_BLUE],
            [LIGHT_BLUE, LIGHT_BLUE, LIGHT_BLUE, LIGHT_BLUE, LIGHT_BLUE, LIGHT_BLUE, LIGHT_BLUE],
            [LIGHT_BLUE, LIGHT_BLUE, LIGHT_BLUE, LIGHT_BLUE, LIGHT_BLUE, LIGHT_BLUE, LIGHT_BLUE],
            [LIGHT_BLUE, LIGHT_BLUE, LIGHT_BLUE, LIGHT_BLUE, LIGHT_BLUE, LIGHT_BLUE, LIGHT_BLUE],
            [LIGHT_BLUE, LIGHT_BLUE, LIGHT_BLUE, LIGHT_BLUE, LIGHT_BLUE, LIGHT_BLUE, LIGHT_BLUE],
        ],
        name="rule_panel_blueA",
        visible=True,
        collidable=True,
        tags=["rule_panel"],
        layer=-1,
    ),
    # Rule rhs panel (pink): 7x7
    "rule_panel_pinkB": Sprite(
        pixels=[
            [PINK, PINK, PINK, PINK, PINK, PINK, PINK],
            [PINK, PINK, PINK, PINK, PINK, PINK, PINK],
            [PINK, PINK, PINK, PINK, PINK, PINK, PINK],
            [PINK, PINK, PINK, PINK, PINK, PINK, PINK],
            [PINK, PINK, PINK, PINK, PINK, PINK, PINK],
            [PINK, PINK, PINK, PINK, PINK, PINK, PINK],
            [PINK, PINK, PINK, PINK, PINK, PINK, PINK],
        ],
        name="rule_panel_pinkB",
        visible=True,
        collidable=True,
        tags=["rule_panel"],
        layer=-1,
    ),
    # Rule rhs panel (yellow): 7x7
    "rule_panel_yellowC": Sprite(
        pixels=[
            [YELLOW, YELLOW, YELLOW, YELLOW, YELLOW, YELLOW, YELLOW],
            [YELLOW, YELLOW, YELLOW, YELLOW, YELLOW, YELLOW, YELLOW],
            [YELLOW, YELLOW, YELLOW, YELLOW, YELLOW, YELLOW, YELLOW],
            [YELLOW, YELLOW, YELLOW, YELLOW, YELLOW, YELLOW, YELLOW],
            [YELLOW, YELLOW, YELLOW, YELLOW, YELLOW, YELLOW, YELLOW],
            [YELLOW, YELLOW, YELLOW, YELLOW, YELLOW, YELLOW, YELLOW],
            [YELLOW, YELLOW, YELLOW, YELLOW, YELLOW, YELLOW, YELLOW],
        ],
        name="rule_panel_yellowC",
        visible=True,
        collidable=True,
        tags=["rule_panel"],
        layer=-1,
    ),
    # Rule divider: gray 1x11 bar
    "rule_divider": Sprite(
        pixels=[
            [GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY, GRAY],
        ],
        name="rule_divider",
        visible=True,
        collidable=True,
        layer=-2,
    ),
    # Symbol set A, variants 1-7 (black 5x5 patterns)
    "symbol_setA1": Sprite(
        pixels=[
            [TRANSPARENT, TRANSPARENT, BLACK, TRANSPARENT, TRANSPARENT],
            [TRANSPARENT, TRANSPARENT, BLACK, TRANSPARENT, TRANSPARENT],
            [TRANSPARENT, BLACK, BLACK, BLACK, TRANSPARENT],
            [TRANSPARENT, TRANSPARENT, BLACK, TRANSPARENT, TRANSPARENT],
            [BLACK, BLACK, BLACK, BLACK, BLACK],
        ],
        name="symbol_setA1",
        visible=True,
        collidable=True,
        tags=["symbol"],
    ),
    "symbol_setA2": Sprite(
        pixels=[
            [TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, BLACK],
            [TRANSPARENT, TRANSPARENT, BLACK, TRANSPARENT, BLACK],
            [BLACK, BLACK, BLACK, BLACK, BLACK],
            [BLACK, TRANSPARENT, BLACK, TRANSPARENT, TRANSPARENT],
            [BLACK, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT],
        ],
        name="symbol_setA2",
        visible=True,
        collidable=True,
        tags=["symbol"],
    ),
    "symbol_setA3": Sprite(
        pixels=[
            [BLACK, BLACK, BLACK, BLACK, BLACK],
            [BLACK, TRANSPARENT, BLACK, TRANSPARENT, TRANSPARENT],
            [BLACK, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT],
            [BLACK, TRANSPARENT, BLACK, TRANSPARENT, TRANSPARENT],
            [BLACK, BLACK, BLACK, BLACK, BLACK],
        ],
        name="symbol_setA3",
        visible=True,
        collidable=True,
        tags=["symbol"],
    ),
    "symbol_setA4": Sprite(
        pixels=[
            [TRANSPARENT, TRANSPARENT, BLACK, TRANSPARENT, TRANSPARENT],
            [BLACK, BLACK, BLACK, BLACK, BLACK],
            [BLACK, TRANSPARENT, BLACK, TRANSPARENT, BLACK],
            [BLACK, TRANSPARENT, BLACK, TRANSPARENT, BLACK],
            [TRANSPARENT, TRANSPARENT, BLACK, TRANSPARENT, TRANSPARENT],
        ],
        name="symbol_setA4",
        visible=True,
        collidable=True,
        tags=["symbol"],
    ),
    "symbol_setA5": Sprite(
        pixels=[
            [BLACK, TRANSPARENT, TRANSPARENT, TRANSPARENT, BLACK],
            [BLACK, BLACK, BLACK, BLACK, BLACK],
            [TRANSPARENT, TRANSPARENT, BLACK, TRANSPARENT, TRANSPARENT],
            [BLACK, BLACK, BLACK, BLACK, BLACK],
            [BLACK, TRANSPARENT, TRANSPARENT, TRANSPARENT, BLACK],
        ],
        name="symbol_setA5",
        visible=True,
        collidable=True,
        tags=["symbol"],
    ),
    "symbol_setA6": Sprite(
        pixels=[
            [BLACK, BLACK, BLACK, BLACK, BLACK],
            [TRANSPARENT, TRANSPARENT, BLACK, TRANSPARENT, TRANSPARENT],
            [BLACK, BLACK, BLACK, TRANSPARENT, TRANSPARENT],
            [BLACK, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT],
            [BLACK, BLACK, BLACK, BLACK, BLACK],
        ],
        name="symbol_setA6",
        visible=True,
        collidable=True,
        tags=["symbol"],
    ),
    "symbol_setA7": Sprite(
        pixels=[
            [BLACK, TRANSPARENT, TRANSPARENT, TRANSPARENT, BLACK],
            [BLACK, BLACK, BLACK, BLACK, BLACK],
            [BLACK, TRANSPARENT, TRANSPARENT, TRANSPARENT, BLACK],
            [BLACK, TRANSPARENT, TRANSPARENT, TRANSPARENT, BLACK],
            [BLACK, BLACK, TRANSPARENT, BLACK, BLACK],
        ],
        name="symbol_setA7",
        visible=True,
        collidable=True,
        tags=["symbol"],
    ),
    # Symbol set B, variants 1-7 (black 5x5 patterns)
    "symbol_setB1": Sprite(
        pixels=[
            [BLACK, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT],
            [BLACK, BLACK, BLACK, BLACK, TRANSPARENT],
            [BLACK, TRANSPARENT, TRANSPARENT, BLACK, TRANSPARENT],
            [BLACK, TRANSPARENT, TRANSPARENT, BLACK, TRANSPARENT],
            [BLACK, BLACK, BLACK, BLACK, BLACK],
        ],
        name="symbol_setB1",
        visible=True,
        collidable=True,
        tags=["symbol"],
    ),
    "symbol_setB2": Sprite(
        pixels=[
            [BLACK, BLACK, BLACK, BLACK, BLACK],
            [BLACK, TRANSPARENT, TRANSPARENT, TRANSPARENT, BLACK],
            [BLACK, BLACK, BLACK, TRANSPARENT, BLACK],
            [BLACK, TRANSPARENT, BLACK, TRANSPARENT, BLACK],
            [BLACK, BLACK, BLACK, BLACK, BLACK],
        ],
        name="symbol_setB2",
        visible=True,
        collidable=True,
        tags=["symbol"],
    ),
    "symbol_setB3": Sprite(
        pixels=[
            [TRANSPARENT, TRANSPARENT, BLACK, BLACK, BLACK],
            [TRANSPARENT, TRANSPARENT, BLACK, TRANSPARENT, BLACK],
            [BLACK, BLACK, BLACK, BLACK, BLACK],
            [BLACK, TRANSPARENT, BLACK, TRANSPARENT, TRANSPARENT],
            [BLACK, BLACK, BLACK, TRANSPARENT, TRANSPARENT],
        ],
        name="symbol_setB3",
        visible=True,
        collidable=True,
        tags=["symbol"],
    ),
    "symbol_setB4": Sprite(
        pixels=[
            [TRANSPARENT, BLACK, BLACK, BLACK, TRANSPARENT],
            [TRANSPARENT, BLACK, TRANSPARENT, BLACK, TRANSPARENT],
            [BLACK, BLACK, BLACK, BLACK, BLACK],
            [BLACK, TRANSPARENT, TRANSPARENT, TRANSPARENT, BLACK],
            [BLACK, BLACK, BLACK, BLACK, BLACK],
        ],
        name="symbol_setB4",
        visible=True,
        collidable=True,
        tags=["symbol"],
    ),
    "symbol_setB5": Sprite(
        pixels=[
            [BLACK, BLACK, BLACK, BLACK, BLACK],
            [BLACK, TRANSPARENT, TRANSPARENT, TRANSPARENT, BLACK],
            [BLACK, TRANSPARENT, TRANSPARENT, TRANSPARENT, BLACK],
            [BLACK, BLACK, BLACK, BLACK, BLACK],
            [TRANSPARENT, TRANSPARENT, BLACK, TRANSPARENT, TRANSPARENT],
        ],
        name="symbol_setB5",
        visible=True,
        collidable=True,
        tags=["symbol"],
    ),
    "symbol_setB6": Sprite(
        pixels=[
            [BLACK, BLACK, BLACK, BLACK, TRANSPARENT],
            [BLACK, TRANSPARENT, TRANSPARENT, BLACK, BLACK],
            [BLACK, TRANSPARENT, TRANSPARENT, TRANSPARENT, BLACK],
            [BLACK, BLACK, TRANSPARENT, TRANSPARENT, BLACK],
            [TRANSPARENT, BLACK, BLACK, BLACK, BLACK],
        ],
        name="symbol_setB6",
        visible=True,
        collidable=True,
        tags=["symbol"],
    ),
    "symbol_setB7": Sprite(
        pixels=[
            [TRANSPARENT, TRANSPARENT, BLACK, TRANSPARENT, TRANSPARENT],
            [BLACK, BLACK, BLACK, BLACK, BLACK],
            [BLACK, TRANSPARENT, BLACK, TRANSPARENT, BLACK],
            [BLACK, BLACK, BLACK, BLACK, BLACK],
            [TRANSPARENT, TRANSPARENT, BLACK, TRANSPARENT, TRANSPARENT],
        ],
        name="symbol_setB7",
        visible=True,
        collidable=True,
        tags=["symbol"],
    ),
    # Symbol set C, variants 1-7 (black 5x5 patterns)
    "symbol_setC1": Sprite(
        pixels=[
            [BLACK, TRANSPARENT, BLACK, TRANSPARENT, BLACK],
            [BLACK, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT],
            [BLACK, TRANSPARENT, BLACK, TRANSPARENT, BLACK],
            [BLACK, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT],
            [BLACK, BLACK, BLACK, BLACK, BLACK],
        ],
        name="symbol_setC1",
        visible=True,
        collidable=True,
        tags=["symbol"],
    ),
    "symbol_setC2": Sprite(
        pixels=[
            [BLACK, BLACK, BLACK, TRANSPARENT, BLACK],
            [BLACK, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT],
            [TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT],
            [TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, BLACK],
            [BLACK, TRANSPARENT, BLACK, BLACK, BLACK],
        ],
        name="symbol_setC2",
        visible=True,
        collidable=True,
        tags=["symbol"],
    ),
    "symbol_setC3": Sprite(
        pixels=[
            [BLACK, TRANSPARENT, BLACK, BLACK, BLACK],
            [TRANSPARENT, TRANSPARENT, BLACK, TRANSPARENT, TRANSPARENT],
            [TRANSPARENT, TRANSPARENT, BLACK, TRANSPARENT, TRANSPARENT],
            [TRANSPARENT, TRANSPARENT, BLACK, TRANSPARENT, TRANSPARENT],
            [BLACK, BLACK, BLACK, TRANSPARENT, BLACK],
        ],
        name="symbol_setC3",
        visible=True,
        collidable=True,
        tags=["symbol"],
    ),
    "symbol_setC4": Sprite(
        pixels=[
            [TRANSPARENT, TRANSPARENT, BLACK, TRANSPARENT, TRANSPARENT],
            [BLACK, TRANSPARENT, BLACK, TRANSPARENT, BLACK],
            [TRANSPARENT, TRANSPARENT, BLACK, TRANSPARENT, TRANSPARENT],
            [BLACK, TRANSPARENT, BLACK, TRANSPARENT, BLACK],
            [TRANSPARENT, TRANSPARENT, BLACK, TRANSPARENT, TRANSPARENT],
        ],
        name="symbol_setC4",
        visible=True,
        collidable=True,
        tags=["symbol"],
    ),
    "symbol_setC5": Sprite(
        pixels=[
            [BLACK, BLACK, TRANSPARENT, BLACK, BLACK],
            [BLACK, TRANSPARENT, TRANSPARENT, TRANSPARENT, BLACK],
            [BLACK, TRANSPARENT, BLACK, TRANSPARENT, BLACK],
            [BLACK, TRANSPARENT, TRANSPARENT, TRANSPARENT, BLACK],
            [BLACK, BLACK, TRANSPARENT, BLACK, BLACK],
        ],
        name="symbol_setC5",
        visible=True,
        collidable=True,
        tags=["symbol"],
    ),
    "symbol_setC6": Sprite(
        pixels=[
            [BLACK, TRANSPARENT, BLACK, BLACK, BLACK],
            [BLACK, TRANSPARENT, BLACK, TRANSPARENT, BLACK],
            [BLACK, BLACK, BLACK, TRANSPARENT, BLACK],
            [TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT],
            [BLACK, TRANSPARENT, BLACK, TRANSPARENT, BLACK],
        ],
        name="symbol_setC6",
        visible=True,
        collidable=True,
        tags=["symbol"],
    ),
    "symbol_setC7": Sprite(
        pixels=[
            [BLACK, TRANSPARENT, TRANSPARENT, TRANSPARENT, BLACK],
            [TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT],
            [BLACK, TRANSPARENT, TRANSPARENT, TRANSPARENT, BLACK],
            [BLACK, BLACK, TRANSPARENT, BLACK, BLACK],
            [TRANSPARENT, BLACK, TRANSPARENT, BLACK, TRANSPARENT],
        ],
        name="symbol_setC7",
        visible=True,
        collidable=True,
        tags=["symbol"],
    ),
    # Highlight background of the win animation: white 9x9 panel
    "rule_highlight_bg": Sprite(
        pixels=[
            [WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE],
            [WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE],
            [WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE],
            [WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE],
            [WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE],
            [WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE],
            [WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE],
            [WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE],
            [WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE],
        ],
        name="rule_highlight_bg",
        visible=True,
        collidable=True,
        layer=-2,
    ),
    # Selector (arrow marking the selected symbol): width 5
    "selector_top1": Sprite(
        pixels=[
            [WHITE, WHITE, WHITE, WHITE, WHITE],
            [WHITE, TRANSPARENT, TRANSPARENT, TRANSPARENT, WHITE],
        ],
        name="selector_top1",
        visible=True,
        collidable=True,
    ),
    # Selector of width 12 (for a selected unit of two symbols)
    "selector_top2": Sprite(
        pixels=[
            [WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE],
            [WHITE, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, WHITE],
        ],
        name="selector_top2",
        visible=True,
        collidable=True,
    ),
    # Selector of width 19 (for a selected unit of three symbols)
    "selector_top3": Sprite(
        pixels=[
            [WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE, WHITE],
            [WHITE, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, TRANSPARENT, WHITE],
        ],
        name="selector_top3",
        visible=True,
        collidable=True,
    ),
}

# Level definitions
levels = [
    # Level 1
    Level(
        sprites=[
            sprites["background"].clone().set_position(0, 34).set_scale(32),
            sprites["rule_panel_blueA"].clone().set_position(12, 4),
            sprites["rule_panel_blueA"].clone().set_position(12, 13),
            sprites["rule_panel_blueA"].clone().set_position(12, 22),
            sprites["rule_panel_blueA"].clone().set_position(35, 13),
            sprites["rule_panel_blueA"].clone().set_position(35, 4),
            sprites["rule_panel_blueA"].clone().set_position(35, 22),
            sprites["rule_panel_blueA"].clone().set_position(14, 40),
            sprites["rule_panel_blueA"].clone().set_position(21, 40),
            sprites["rule_panel_blueA"].clone().set_position(35, 40),
            sprites["rule_panel_blueA"].clone().set_position(28, 40),
            sprites["rule_panel_blueA"].clone().set_position(42, 40),
            sprites["rule_panel_pinkB"].clone().set_position(22, 4),
            sprites["rule_panel_pinkB"].clone().set_position(22, 13),
            sprites["rule_panel_pinkB"].clone().set_position(22, 22),
            sprites["rule_panel_pinkB"].clone().set_position(45, 13),
            sprites["rule_panel_pinkB"].clone().set_position(45, 22),
            sprites["rule_panel_pinkB"].clone().set_position(45, 4),
            sprites["rule_panel_pinkB"].clone().set_position(14, 51),
            sprites["rule_panel_pinkB"].clone().set_position(21, 51),
            sprites["rule_panel_pinkB"].clone().set_position(28, 51),
            sprites["rule_panel_pinkB"].clone().set_position(35, 51),
            sprites["rule_panel_pinkB"].clone().set_position(42, 51),
            sprites["rule_divider"].clone().set_position(15, 7),
            sprites["rule_divider"].clone().set_position(15, 16),
            sprites["rule_divider"].clone().set_position(15, 25),
            sprites["rule_divider"].clone().set_position(38, 16),
            sprites["rule_divider"].clone().set_position(38, 7),
            sprites["rule_divider"].clone().set_position(38, 25),
            sprites["symbol_setA1"].clone().set_position(13, 14),
            sprites["symbol_setA1"].clone().set_position(43, 41),
            sprites["symbol_setA2"].clone().set_position(13, 23),
            sprites["symbol_setA2"].clone().set_position(22, 41),
            sprites["symbol_setA3"].clone().set_position(13, 5),
            sprites["symbol_setA3"].clone().set_position(29, 41),
            sprites["symbol_setA4"].clone().set_position(36, 14),
            sprites["symbol_setA4"].clone().set_position(15, 41),
            sprites["symbol_setA5"].clone().set_position(36, 5),
            sprites["symbol_setA5"].clone().set_position(36, 41),
            sprites["symbol_setA7"].clone().set_position(36, 23),
            sprites["symbol_setB1"].clone().set_position(23, 14),
            sprites["symbol_setB2"].clone().set_position(23, 23),
            sprites["symbol_setB3"].clone().set_position(46, 14),
            sprites["symbol_setB5"].clone().set_position(46, 5),
            sprites["symbol_setB6"].clone().set_position(23, 5),
            sprites["symbol_setB6"].clone().set_position(15, 52),
            sprites["symbol_setB6"].clone().set_position(22, 52),
            sprites["symbol_setB6"].clone().set_position(29, 52),
            sprites["symbol_setB6"].clone().set_position(36, 52),
            sprites["symbol_setB6"].clone().set_position(43, 52),
            sprites["symbol_setB7"].clone().set_position(46, 23),
        ],
        grid_size=(64, 64),
    ),
    # Level 2
    Level(
        sprites=[
            sprites["background"].clone().set_position(0, 34).set_scale(32),
            sprites["rule_panel_pinkB"].clone().set_position(5, 13),
            sprites["rule_panel_pinkB"].clone().set_position(5, 4),
            sprites["rule_panel_pinkB"].clone().set_position(5, 22),
            sprites["rule_panel_pinkB"].clone().set_position(42, 22),
            sprites["rule_panel_pinkB"].clone().set_position(28, 4),
            sprites["rule_panel_pinkB"].clone().set_position(35, 13),
            sprites["rule_panel_pinkB"].clone().set_position(18, 40),
            sprites["rule_panel_pinkB"].clone().set_position(25, 40),
            sprites["rule_panel_pinkB"].clone().set_position(32, 40),
            sprites["rule_panel_pinkB"].clone().set_position(39, 40),
            sprites["rule_panel_yellowC"].clone().set_position(15, 13),
            sprites["rule_panel_yellowC"].clone().set_position(22, 13),
            sprites["rule_panel_yellowC"].clone().set_position(15, 4),
            sprites["rule_panel_yellowC"].clone().set_position(15, 22),
            sprites["rule_panel_yellowC"].clone().set_position(22, 22),
            sprites["rule_panel_yellowC"].clone().set_position(29, 22),
            sprites["rule_panel_yellowC"].clone().set_position(7, 51),
            sprites["rule_panel_yellowC"].clone().set_position(52, 22),
            sprites["rule_panel_yellowC"].clone().set_position(38, 4),
            sprites["rule_panel_yellowC"].clone().set_position(45, 4),
            sprites["rule_panel_yellowC"].clone().set_position(52, 4),
            sprites["rule_panel_yellowC"].clone().set_position(45, 13),
            sprites["rule_panel_yellowC"].clone().set_position(52, 13),
            sprites["rule_panel_yellowC"].clone().set_position(14, 51),
            sprites["rule_panel_yellowC"].clone().set_position(28, 51),
            sprites["rule_panel_yellowC"].clone().set_position(21, 51),
            sprites["rule_panel_yellowC"].clone().set_position(49, 51),
            sprites["rule_panel_yellowC"].clone().set_position(42, 51),
            sprites["rule_panel_yellowC"].clone().set_position(35, 51),
            sprites["rule_divider"].clone().set_position(8, 16),
            sprites["rule_divider"].clone().set_position(8, 7),
            sprites["rule_divider"].clone().set_position(8, 25),
            sprites["rule_divider"].clone().set_position(38, 16),
            sprites["rule_divider"].clone().set_position(31, 7),
            sprites["rule_divider"].clone().set_position(45, 25),
            sprites["symbol_setB1"].clone().set_position(6, 5),
            sprites["symbol_setB1"].clone().set_position(19, 41),
            sprites["symbol_setB3"].clone().set_position(6, 23),
            sprites["symbol_setB3"].clone().set_position(26, 41),
            sprites["symbol_setB4"].clone().set_position(29, 5),
            sprites["symbol_setB5"].clone().set_position(36, 14),
            sprites["symbol_setB5"].clone().set_position(33, 41),
            sprites["symbol_setB6"].clone().set_position(6, 14),
            sprites["symbol_setB7"].clone().set_position(43, 23),
            sprites["symbol_setB7"].clone().set_position(40, 41),
            sprites["symbol_setC1"].clone().set_position(16, 23),
            sprites["symbol_setC1"].clone().set_position(30, 23),
            sprites["symbol_setC2"].clone().set_position(23, 14),
            sprites["symbol_setC2"].clone().set_position(46, 14),
            sprites["symbol_setC2"].clone().set_position(53, 14),
            sprites["symbol_setC3"].clone().set_position(16, 5),
            sprites["symbol_setC3"].clone().set_position(46, 5),
            sprites["symbol_setC4"].clone().set_position(16, 14),
            sprites["symbol_setC4"].clone().set_position(39, 5),
            sprites["symbol_setC5"].clone().set_position(23, 23),
            sprites["symbol_setC5"].clone().set_position(8, 52),
            sprites["symbol_setC5"].clone().set_position(15, 52),
            sprites["symbol_setC5"].clone().set_position(29, 52),
            sprites["symbol_setC5"].clone().set_position(22, 52),
            sprites["symbol_setC5"].clone().set_position(50, 52),
            sprites["symbol_setC5"].clone().set_position(43, 52),
            sprites["symbol_setC5"].clone().set_position(36, 52),
            sprites["symbol_setC6"].clone().set_position(53, 5),
            sprites["symbol_setC7"].clone().set_position(53, 23),
        ],
        grid_size=(64, 64),
    ),
    # Level 3
    Level(
        sprites=[
            sprites["background"].clone().set_position(0, 34).set_scale(32),
            sprites["rule_panel_blueA"].clone().set_position(7, 51),
            sprites["rule_panel_blueA"].clone().set_position(14, 51),
            sprites["rule_panel_blueA"].clone().set_position(28, 51),
            sprites["rule_panel_blueA"].clone().set_position(21, 51),
            sprites["rule_panel_blueA"].clone().set_position(42, 51),
            sprites["rule_panel_blueA"].clone().set_position(35, 51),
            sprites["rule_panel_blueA"].clone().set_position(29, 22),
            sprites["rule_panel_blueA"].clone().set_position(52, 13),
            sprites["rule_panel_blueA"].clone().set_position(45, 4),
            sprites["rule_panel_blueA"].clone().set_position(15, 4),
            sprites["rule_panel_blueA"].clone().set_position(52, 4),
            sprites["rule_panel_blueA"].clone().set_position(52, 22),
            sprites["rule_panel_blueA"].clone().set_position(22, 13),
            sprites["rule_panel_blueA"].clone().set_position(15, 13),
            sprites["rule_panel_blueA"].clone().set_position(49, 51),
            sprites["rule_panel_yellowC"].clone().set_position(5, 13),
            sprites["rule_panel_yellowC"].clone().set_position(5, 4),
            sprites["rule_panel_yellowC"].clone().set_position(5, 22),
            sprites["rule_panel_yellowC"].clone().set_position(12, 22),
            sprites["rule_panel_yellowC"].clone().set_position(19, 22),
            sprites["rule_panel_yellowC"].clone().set_position(4, 40),
            sprites["rule_panel_yellowC"].clone().set_position(42, 22),
            sprites["rule_panel_yellowC"].clone().set_position(28, 4),
            sprites["rule_panel_yellowC"].clone().set_position(35, 4),
            sprites["rule_panel_yellowC"].clone().set_position(35, 13),
            sprites["rule_panel_yellowC"].clone().set_position(42, 13),
            sprites["rule_panel_yellowC"].clone().set_position(11, 40),
            sprites["rule_panel_yellowC"].clone().set_position(25, 40),
            sprites["rule_panel_yellowC"].clone().set_position(18, 40),
            sprites["rule_panel_yellowC"].clone().set_position(53, 40),
            sprites["rule_panel_yellowC"].clone().set_position(46, 40),
            sprites["rule_panel_yellowC"].clone().set_position(39, 40),
            sprites["rule_panel_yellowC"].clone().set_position(32, 40),
            sprites["rule_divider"].clone().set_position(8, 16),
            sprites["rule_divider"].clone().set_position(8, 7),
            sprites["rule_divider"].clone().set_position(22, 25),
            sprites["rule_divider"].clone().set_position(45, 16),
            sprites["rule_divider"].clone().set_position(38, 7),
            sprites["rule_divider"].clone().set_position(45, 25),
            sprites["symbol_setA1"].clone().set_position(53, 5),
            sprites["symbol_setA3"].clone().set_position(22, 52),
            sprites["symbol_setA3"].clone().set_position(8, 52),
            sprites["symbol_setA3"].clone().set_position(15, 52),
            sprites["symbol_setA3"].clone().set_position(29, 52),
            sprites["symbol_setA3"].clone().set_position(43, 52),
            sprites["symbol_setA3"].clone().set_position(36, 52),
            sprites["symbol_setA3"].clone().set_position(53, 14),
            sprites["symbol_setA3"].clone().set_position(50, 52),
            sprites["symbol_setA4"].clone().set_position(16, 5),
            sprites["symbol_setA5"].clone().set_position(53, 23),
            sprites["symbol_setA6"].clone().set_position(30, 23),
            sprites["symbol_setA6"].clone().set_position(46, 5),
            sprites["symbol_setA7"].clone().set_position(23, 14),
            sprites["symbol_setA7"].clone().set_position(16, 14),
            sprites["symbol_setC1"].clone().set_position(6, 23),
            sprites["symbol_setC1"].clone().set_position(20, 23),
            sprites["symbol_setC1"].clone().set_position(12, 41),
            sprites["symbol_setC1"].clone().set_position(26, 41),
            sprites["symbol_setC2"].clone().set_position(43, 23),
            sprites["symbol_setC2"].clone().set_position(40, 41),
            sprites["symbol_setC3"].clone().set_position(36, 5),
            sprites["symbol_setC3"].clone().set_position(29, 5),
            sprites["symbol_setC3"].clone().set_position(47, 41),
            sprites["symbol_setC3"].clone().set_position(54, 41),
            sprites["symbol_setC4"].clone().set_position(6, 14),
            sprites["symbol_setC4"].clone().set_position(33, 41),
            sprites["symbol_setC5"].clone().set_position(13, 23),
            sprites["symbol_setC5"].clone().set_position(19, 41),
            sprites["symbol_setC6"].clone().set_position(6, 5),
            sprites["symbol_setC6"].clone().set_position(5, 41),
            sprites["symbol_setC7"].clone().set_position(36, 14),
            sprites["symbol_setC7"].clone().set_position(43, 14),
        ],
        grid_size=(64, 64),
    ),
    # Level 4 - double_translation: rule applications chain in two stages
    Level(
        sprites=[
            sprites["background"].clone().set_position(0, 37).set_scale(32),
            sprites["rule_panel_blueA"].clone().set_position(12, 11),
            sprites["rule_panel_blueA"].clone().set_position(12, 27),
            sprites["rule_panel_blueA"].clone().set_position(35, 3),
            sprites["rule_panel_blueA"].clone().set_position(35, 19),
            sprites["rule_panel_blueA"].clone().set_position(7, 40),
            sprites["rule_panel_blueA"].clone().set_position(14, 40),
            sprites["rule_panel_blueA"].clone().set_position(28, 40),
            sprites["rule_panel_blueA"].clone().set_position(21, 40),
            sprites["rule_panel_blueA"].clone().set_position(42, 40),
            sprites["rule_panel_blueA"].clone().set_position(35, 40),
            sprites["rule_panel_blueA"].clone().set_position(49, 40),
            sprites["rule_panel_pinkB"].clone().set_position(22, 11),
            sprites["rule_panel_pinkB"].clone().set_position(22, 27),
            sprites["rule_panel_pinkB"].clone().set_position(45, 19),
            sprites["rule_panel_pinkB"].clone().set_position(45, 3),
            sprites["rule_panel_pinkB"].clone().set_position(12, 19),
            sprites["rule_panel_pinkB"].clone().set_position(12, 3),
            sprites["rule_panel_pinkB"].clone().set_position(35, 11),
            sprites["rule_panel_pinkB"].clone().set_position(35, 27),
            sprites["rule_panel_yellowC"].clone().set_position(7, 51),
            sprites["rule_panel_yellowC"].clone().set_position(14, 51),
            sprites["rule_panel_yellowC"].clone().set_position(28, 51),
            sprites["rule_panel_yellowC"].clone().set_position(21, 51),
            sprites["rule_panel_yellowC"].clone().set_position(42, 51),
            sprites["rule_panel_yellowC"].clone().set_position(35, 51),
            sprites["rule_panel_yellowC"].clone().set_position(45, 27),
            sprites["rule_panel_yellowC"].clone().set_position(45, 11),
            sprites["rule_panel_yellowC"].clone().set_position(22, 3),
            sprites["rule_panel_yellowC"].clone().set_position(22, 19),
            sprites["rule_panel_yellowC"].clone().set_position(49, 51),
            sprites["rule_divider"].clone().set_position(15, 6),
            sprites["rule_divider"].clone().set_position(15, 14),
            sprites["rule_divider"].clone().set_position(15, 22),
            sprites["rule_divider"].clone().set_position(15, 30),
            sprites["rule_divider"].clone().set_position(38, 6),
            sprites["rule_divider"].clone().set_position(38, 14),
            sprites["rule_divider"].clone().set_position(38, 22),
            sprites["rule_divider"].clone().set_position(38, 30),
            sprites["symbol_setA1"].clone().set_position(13, 12),
            sprites["symbol_setA1"].clone().set_position(15, 41),
            sprites["symbol_setA1"].clone().set_position(36, 41),
            sprites["symbol_setA4"].clone().set_position(13, 28),
            sprites["symbol_setA4"].clone().set_position(50, 41),
            sprites["symbol_setA4"].clone().set_position(22, 41),
            sprites["symbol_setA6"].clone().set_position(36, 4),
            sprites["symbol_setA6"].clone().set_position(8, 41),
            sprites["symbol_setA6"].clone().set_position(43, 41),
            sprites["symbol_setA7"].clone().set_position(36, 20),
            sprites["symbol_setA7"].clone().set_position(29, 41),
            sprites["symbol_setB1"].clone().set_position(46, 4),
            sprites["symbol_setB1"].clone().set_position(13, 20),
            sprites["symbol_setB3"].clone().set_position(23, 12),
            sprites["symbol_setB3"].clone().set_position(36, 28),
            sprites["symbol_setB6"].clone().set_position(46, 20),
            sprites["symbol_setB6"].clone().set_position(36, 12),
            sprites["symbol_setB7"].clone().set_position(23, 28),
            sprites["symbol_setB7"].clone().set_position(13, 4),
            sprites["symbol_setC1"].clone().set_position(46, 12),
            sprites["symbol_setC2"].clone().set_position(46, 28),
            sprites["symbol_setC3"].clone().set_position(23, 20),
            sprites["symbol_setC5"].clone().set_position(8, 52),
            sprites["symbol_setC5"].clone().set_position(15, 52),
            sprites["symbol_setC5"].clone().set_position(22, 52),
            sprites["symbol_setC5"].clone().set_position(29, 52),
            sprites["symbol_setC5"].clone().set_position(36, 52),
            sprites["symbol_setC5"].clone().set_position(43, 52),
            sprites["symbol_setC5"].clone().set_position(50, 52),
            sprites["symbol_setC7"].clone().set_position(23, 4),
        ],
        grid_size=(64, 64),
        data={
            "double_translation": True,
        },
    ),
    # Level 5 - alter_rules: both lhs and rhs of the rules can be changed
    Level(
        sprites=[
            sprites["background"].clone().set_position(0, 38).set_scale(32),
            sprites["rule_panel_blueA"].clone().set_position(8, 10),
            sprites["rule_panel_blueA"].clone().set_position(15, 22),
            sprites["rule_panel_blueA"].clone().set_position(31, 10),
            sprites["rule_panel_blueA"].clone().set_position(38, 22),
            sprites["rule_panel_blueA"].clone().set_position(14, 43),
            sprites["rule_panel_blueA"].clone().set_position(21, 43),
            sprites["rule_panel_blueA"].clone().set_position(35, 43),
            sprites["rule_panel_blueA"].clone().set_position(28, 43),
            sprites["rule_panel_blueA"].clone().set_position(42, 43),
            sprites["rule_panel_blueA"].clone().set_position(8, 22),
            sprites["rule_panel_pinkB"].clone().set_position(18, 10),
            sprites["rule_panel_pinkB"].clone().set_position(25, 22),
            sprites["rule_panel_pinkB"].clone().set_position(48, 22),
            sprites["rule_panel_pinkB"].clone().set_position(41, 10),
            sprites["rule_panel_pinkB"].clone().set_position(14, 52),
            sprites["rule_panel_pinkB"].clone().set_position(21, 52),
            sprites["rule_panel_pinkB"].clone().set_position(28, 52),
            sprites["rule_panel_pinkB"].clone().set_position(35, 52),
            sprites["rule_panel_pinkB"].clone().set_position(42, 52),
            sprites["rule_panel_pinkB"].clone().set_position(48, 10),
            sprites["rule_divider"].clone().set_position(11, 13),
            sprites["rule_divider"].clone().set_position(18, 25),
            sprites["rule_divider"].clone().set_position(34, 13),
            sprites["rule_divider"].clone().set_position(40, 25),
            sprites["symbol_setA1"].clone().set_position(22, 44),
            sprites["symbol_setA2"].clone().set_position(43, 44),
            sprites["symbol_setA3"].clone().set_position(9, 11),
            sprites["symbol_setA3"].clone().set_position(16, 23),
            sprites["symbol_setA3"].clone().set_position(39, 23),
            sprites["symbol_setA3"].clone().set_position(32, 11),
            sprites["symbol_setA3"].clone().set_position(9, 23),
            sprites["symbol_setA4"].clone().set_position(36, 44),
            sprites["symbol_setA4"].clone().set_position(29, 44),
            sprites["symbol_setA5"].clone().set_position(15, 44),
            sprites["symbol_setB1"].clone().set_position(36, 53),
            sprites["symbol_setB2"].clone().set_position(43, 53),
            sprites["symbol_setB3"].clone().set_position(15, 53),
            sprites["symbol_setB5"].clone().set_position(22, 53),
            sprites["symbol_setB5"].clone().set_position(29, 53),
            sprites["symbol_setB6"].clone().set_position(19, 11),
            sprites["symbol_setB6"].clone().set_position(26, 23),
            sprites["symbol_setB6"].clone().set_position(49, 23),
            sprites["symbol_setB6"].clone().set_position(42, 11),
            sprites["symbol_setB6"].clone().set_position(49, 11),
        ],
        grid_size=(64, 64),
        data={
            "alter_rules": True,
        },
    ),
    # Level 6 - double_translation + alter_rules + tree_translation
    Level(
        sprites=[
            sprites["background"].clone().set_position(0, 41).set_scale(32),
            sprites["rule_panel_blueA"].clone().set_position(21, 44),
            sprites["rule_panel_blueA"].clone().set_position(35, 44),
            sprites["rule_panel_blueA"].clone().set_position(28, 44),
            sprites["rule_panel_blueA"].clone().set_position(9, 5),
            sprites["rule_panel_blueA"].clone().set_position(9, 17),
            sprites["rule_panel_blueA"].clone().set_position(9, 29),
            sprites["rule_panel_pinkB"].clone().set_position(19, 5),
            sprites["rule_panel_pinkB"].clone().set_position(38, 5),
            sprites["rule_panel_pinkB"].clone().set_position(26, 5),
            sprites["rule_panel_pinkB"].clone().set_position(38, 29),
            sprites["rule_panel_pinkB"].clone().set_position(19, 17),
            sprites["rule_panel_pinkB"].clone().set_position(38, 17),
            sprites["rule_panel_pinkB"].clone().set_position(26, 17),
            sprites["rule_panel_pinkB"].clone().set_position(19, 29),
            sprites["rule_panel_pinkB"].clone().set_position(26, 29),
            sprites["rule_panel_yellowC"].clone().set_position(11, 53),
            sprites["rule_panel_yellowC"].clone().set_position(25, 53),
            sprites["rule_panel_yellowC"].clone().set_position(18, 53),
            sprites["rule_panel_yellowC"].clone().set_position(32, 53),
            sprites["rule_panel_yellowC"].clone().set_position(48, 5),
            sprites["rule_panel_yellowC"].clone().set_position(48, 29),
            sprites["rule_panel_yellowC"].clone().set_position(48, 17),
            sprites["rule_panel_yellowC"].clone().set_position(39, 53),
            sprites["rule_panel_yellowC"].clone().set_position(46, 53),
            sprites["rule_divider"].clone().set_position(12, 8),
            sprites["rule_divider"].clone().set_position(41, 8),
            sprites["rule_divider"].clone().set_position(41, 32),
            sprites["rule_divider"].clone().set_position(12, 20),
            sprites["rule_divider"].clone().set_position(41, 20),
            sprites["rule_divider"].clone().set_position(12, 32),
            sprites["symbol_setA1"].clone().set_position(36, 45),
            sprites["symbol_setA1"].clone().set_position(10, 18),
            sprites["symbol_setA6"].clone().set_position(29, 45),
            sprites["symbol_setA6"].clone().set_position(10, 30),
            sprites["symbol_setA7"].clone().set_position(22, 45),
            sprites["symbol_setA7"].clone().set_position(10, 6),
            sprites["symbol_setB2"].clone().set_position(27, 6),
            sprites["symbol_setB2"].clone().set_position(20, 18),
            sprites["symbol_setB2"].clone().set_position(39, 18),
            sprites["symbol_setB6"].clone().set_position(39, 30),
            sprites["symbol_setB6"].clone().set_position(20, 30),
            sprites["symbol_setB6"].clone().set_position(27, 30),
            sprites["symbol_setB7"].clone().set_position(27, 18),
            sprites["symbol_setB7"].clone().set_position(20, 6),
            sprites["symbol_setB7"].clone().set_position(39, 6),
            sprites["symbol_setC1"].clone().set_position(40, 54),
            sprites["symbol_setC1"].clone().set_position(49, 18),
            sprites["symbol_setC1"].clone().set_position(19, 54),
            sprites["symbol_setC3"].clone().set_position(12, 54),
            sprites["symbol_setC3"].clone().set_position(49, 6),
            sprites["symbol_setC3"].clone().set_position(47, 54),
            sprites["symbol_setC5"].clone().set_position(33, 54),
            sprites["symbol_setC5"].clone().set_position(49, 30),
            sprites["symbol_setC5"].clone().set_position(26, 54),
        ],
        grid_size=(64, 64),
        data={
            "double_translation": True,
            "alter_rules": True,
            "tree_translation": True,
        },
    ),
]

# Constants
BACKGROUND_COLOR = LIGHT_GRAY    # camera background colour (index 2)
PADDING_COLOR    = GRAY          # letterbox colour (index 3)
SYMBOL_STEP      = 7             # width of one rule panel in pixels
NUM_VARIANTS     = 7             # number of variants per symbol set
MOVES_PER_LEVEL  = 1             # cost of one action (always 1)
# Win animation: colour sequence the matched symbols pass through
VICTORY_COLOR_SEQUENCE = [BLACK, RED, GREEN, PURPLE, MAGENTA, BLUE, ORANGE, WHITE]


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

# Sprite tag -> display label (sprite status). The labels use the same names as the
# log descriptions ("Cursor", "Reference").
TAG_DISPLAY_NAMES: dict[str, str] = {
    "rule_panel": "Reference Panel",
    "symbol":     "Symbol",
    "selector":   "Cursor",
    "highlight":  "Highlight",
}


# Subject name used in descriptions: selector sprites are called "The cursor"; the two
# parts are told apart by their coordinates. The target and sname keep the sprite name.
def _desc_name(name: str) -> str:
    """Subject of a description: "The cursor" for selector sprites, else the sprite name."""
    if name.startswith("selector"):
        return "The cursor"
    return name


# Game knowledge helpers (module internal)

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

    # Per-level difficulty and features
    _analyses = [
        {
            "gimmicks":     ["Basic rewriting rules with single-symbol patterns"],
            "subgoals":     ["Move the selector to the output symbol and cycle variants to match the rule's right-hand side"],
            "goal_flow":    "Identify which input symbols match a rule's LHS, then adjust output symbols to match the RHS.",
            "difficulty":   "easy",
        },
        {
            "gimmicks":     ["Multiple rules with multi-symbol patterns"],
            "subgoals":     ["Match all rules simultaneously by cycling output symbols carefully"],
            "goal_flow":    "Apply multiple rewriting rules to transform the output sequence to match all rule RHS patterns.",
            "difficulty":   "easy",
        },
        {
            "gimmicks":     ["Larger symbol sets with 3 symbol types"],
            "subgoals":     ["Navigate selector across long output sequences and match all patterns"],
            "goal_flow":    "Use the selector to cycle each output symbol to match its corresponding rule RHS.",
            "difficulty":   "medium",
        },
        {
            "gimmicks":     ["Double translation: rules can chain"],
            "subgoals":     ["Find chained rule applications that transform the input sequence to the output"],
            "goal_flow":    "Apply rules in sequence, using the output of one rule as input to another, to reach the target output.",
            "difficulty":   "medium",
        },
        {
            "gimmicks":     ["Alter rules: both LHS and RHS of rules are modifiable"],
            "subgoals":     ["Modify both the rule patterns and the output symbols to achieve a match"],
            "goal_flow":    "Cycle symbols in both rule sets and output sequences to satisfy all rewriting constraints.",
            "difficulty":   "hard",
        },
        {
            "gimmicks":     ["Double translation + alter rules + tree translation combined"],
            "subgoals":     ["Apply tree-structured rule applications with chaining and modifiable rules"],
            "goal_flow":    "Solve the complex combination of tree-structured, chained, and modifiable rewriting rules.",
            "difficulty":   "very_hard",
        },
    ]

    analysis = _analyses[level_index] if level_index < len(_analyses) else {}

    return {
        "level_index": level_index + 1,
        "grid_size":   list(grid),
        "sprites":     level_sprites_info,
        "level_data":  {
            "double_translation": bool(getattr(level, "_data", {}) and level._data.get("double_translation", False)),
            "alter_rules":        bool(getattr(level, "_data", {}) and level._data.get("alter_rules", False)),
            "tree_translation":   bool(getattr(level, "_data", {}) and level._data.get("tree_translation", False)),
        },
        **analysis,
    }


# GAME_KNOWLEDGE: description of the game kept in the game source; not sent to the agents or the judges.
GAME_KNOWLEDGE: dict = {

    # Colour index -> {name, hex, label}
    "color_palette": {str(k): v for k, v in COLOR_PALETTE.items()},

    # Tag -> display label
    "tag_display_names": TAG_DISPLAY_NAMES,

    # Sprite definitions
    "sprites": {
        name: _build_sprite_knowledge(spr)
        for name, spr in sprites.items()
    },

    # Game-wide knowledge
    "global_knowledge": {
        "game_id":          "tr87",
        "title":            "Translation Rewrite 87",
        "description":      "A symbol rewriting puzzle game where you match input symbol sequences to rewriting rule left-hand sides, then adjust output symbols to match rule right-hand sides.",
        "default_grid_size": [64, 64],
        "num_levels":        len(levels),

        "goal":             "Adjust output symbols so that the input→output sequence matches all rewriting rules before running out of moves.",
        "win_condition":    "check_win() returns True when the input sequence matches a rule LHS and the output sequence matches the corresponding rule RHS for every rule pair.",
        "lose_condition":   "Moves budget reaches 0 (no moves remaining).",

        "actions": {
            "ACTION1": {
                "key":             "←",
                "effect":          "Cycle the currently selected symbol to the previous variant (decrements variant index mod NUM_VARIANTS).",
                "restrictions":    "Costs 1 move from budget.",
                "step_cost":       1,
            },
            "ACTION2": {
                "key":             "→",
                "effect":          "Cycle the currently selected symbol to the next variant (increments variant index mod NUM_VARIANTS).",
                "restrictions":    "Costs 1 move from budget.",
                "step_cost":       1,
            },
            "ACTION3": {
                "key":             "↑",
                "effect":          "Move the selector left (decrease selected output symbol index).",
                "restrictions":    "Costs 1 move from budget.",
                "step_cost":       1,
            },
            "ACTION4": {
                "key":             "↓",
                "effect":          "Move the selector right (increase selected output symbol index).",
                "restrictions":    "Costs 1 move from budget.",
                "step_cost":       1,
            },
        },

        "sprite_roles": {
            "rule_panel":     "Colored background panel indicating whether a symbol is on the rule LHS (blue) or RHS (pink/yellow).",
            "symbol":         "A 5×5 pixel pattern representing one symbol in the rewriting alphabet. Multiple variants exist for each set (A/B/C).",
            "selector":       "Arrow indicators above and below the currently selected output symbol (target of ACTION1/ACTION2).",
            "highlight":      "White highlight background shown during win animation over matched rule panels.",
        },

        "mechanics": {
            "symbol_variants":        "Each symbol position holds one of 7 variants (numbered 1-7). Cycling forward/backward wraps around.",
            "rule_matching":          "A rule matches when the input sequence at the current position has the same symbol names as the rule LHS sprites.",
            "output_matching":        "Win requires the output sequence to match the rule RHS for every matched input position.",
            "selector_navigation":    "The selector highlights the active output symbol slot. ACTION3/ACTION4 move it left/right.",
            "moves_budget":           "Each level has a limited number of moves. Every action costs 1 move. Running out causes game over.",
            "victory_animation":      "When all rules match, a color cycling animation plays over the matched sprites, then the next level loads.",
            "alter_rules_mode":       "In alter_rules levels, both LHS and RHS symbol sets can be modified by the player.",
            "double_translation_mode":"In double_translation levels, rule applications can chain (output of one becomes input of next).",
            "tree_translation_mode":  "In tree_translation levels, rule applications form a tree structure where each RHS symbol may itself be a LHS.",
        },
    },

    # Per-level knowledge
    "levels": [
        _build_level_knowledge(i, lv)
        for i, lv in enumerate(levels)
    ],
}


# Progress bar of the remaining moves

class MovesProgressBar(RenderableUserDisplay):
    """UI element that draws the remaining-moves bar on the bottom row of the screen.

    Parameters
    ----------
    game : Tr87
        Parent game; reads upmkivwyrxz (remaining moves) and vfpimnmtnta (maximum moves).
    """

    def __init__(self, game: "Tr87") -> None:
        self.game = game

    def render_interface(self, canvas: np.ndarray) -> np.ndarray:
        """Draw the remaining-moves bar on the bottom row of the canvas.

        Bar length: ceil(canvas_height * remaining / max). Fill colour OFF_WHITE (1),
        background DARK_GRAY (4).
        """
        canvas_height = canvas.shape[0]
        ratio = self.game.upmkivwyrxz / self.game.vfpimnmtnta
        fill_width = math.ceil(canvas_height * ratio)
        # Fill the bottom row with DARK_GRAY, then the first fill_width pixels with OFF_WHITE
        canvas[canvas.shape[0] - 1, :] = DARK_GRAY
        canvas[canvas.shape[0] - 1, 0:fill_width] = OFF_WHITE
        return canvas


# Main game class

class Tr87(ARCBaseGame):
    """Translation Rewrite 87 game.

    State
    -----
    all_symbols         : all symbol sprites (tag "symbol") of the level, sorted by position.
    output_symbols      : symbols of the first row below the background (matched against rule lhs).
    input_symbols_lower : symbols of the rows below it (matched against rule rhs).
    rule_pairs          : list of rule pairs (lhs_sprites, rhs_sprites).
    selector_index      : index of the selected symbol or rule side.
    selector_parts      : the two selector sprites (above and below).
    victory_step        : win animation counter (-1 = no animation).
    matched_lhs_rhs     : rule pairs matched by the win check (animated).
    highlight_sprites   : sprites to highlight for each matched rule.
    vfpimnmtnta         : maximum moves (128 or 256 per level).
    upmkivwyrxz         : remaining moves.
    """

    def __init__(self) -> None:
        """Set up the camera, the action log state and the per-frame buffers."""
        camera = Camera(
            background=BACKGROUND_COLOR,
            letter_box=PADDING_COLOR,
            interfaces=[MovesProgressBar(self)],
        )
        # Action log. The aggregator _aggregate_logs is default_aggregator plus the
        # reconstruction of the win animation colour sequence. The post_process
        # _compose_summary:
        #   1) removes the per-frame [bright]:[rule_highlight]:[state(on/off)] lines from
        #      the action log (they stay in the per-frame log)
        #   2) adds one [bright]:[rule_highlight]:[state(flash)] line per highlight of
        #      each matched rule (rule_matches event)
        #   3) adds the [win]/[miss]/[gameover]/[layout] lines with compose_default_summary
        self._log_state = ActionLogState(aggregator=type(self)._aggregate_logs,
                                         post_process=self._compose_summary)

        # Per-frame buffers collected by the wrapper
        self._frame_sprite_log:      list[list[dict]] = []
        self._frame_nonsprite_log:   list[list[dict]] = []

        super().__init__(game_id="tr87", levels=levels, camera=camera, available_actions=[1, 2, 3, 4])

    def on_set_level(self, level: Level) -> None:
        """Level setup: build the symbol rows, the rule pairs and the selector.

        Steps
        -----
        1. Reset the level to a clean copy.
        2. Seed the random generator and give every symbol a random rotation (0/90/180/270).
        3. Split the symbols below the background into the two rows.
        4. Build the rule pairs (lhs, rhs) from the rule dividers.
        5. alter_rules mode: cycle the rule symbols to random variants.
        6. Normal mode: cycle only the symbols of input_symbols_lower to random variants.
        7. Create the selector sprites and add them to the level.
        8. Initialize the moves budget.
        """
        # Reset the level to a clean state
        self._levels[self._current_level_index] = self._clean_levels[self._current_level_index].clone()

        # Fixed per-level random seeds
        init_seeds = [4, 2, 1, 2, 12, 20]
        rng = random.Random(init_seeds[self._current_level_index])

        # y of the background sprite (boundary between the upper and lower part)
        background_y = self.current_level.get_sprites_by_name("background")[0].y

        # All symbol sprites sorted by (y, x)
        self.all_symbols = self.current_level.get_sprites_by_tag("symbol")
        self.all_symbols.sort(key=lambda s: (s.y, s.x))

        # BOUNDING_BOX blocking and a random rotation for every symbol
        for sym in self.all_symbols:
            sym.set_blocking(BlockingMode.BOUNDING_BOX)
            sym.set_rotation(rng.choice([0, 90, 180, 270]))

        # Symbols with y > background_y
        output_candidates = [s for s in self.all_symbols if s.y > background_y]
        self.output_symbols: list[Sprite] = []
        self.input_symbols_lower: list[Sprite] = []  # rows after the first one
        min_output_y = min(output_candidates, key=lambda s: s.y).y
        for sym in output_candidates:
            (self.output_symbols if sym.y == min_output_y else self.input_symbols_lower).append(sym)

        # Rule pairs (lhs, rhs) from the rule dividers
        self.rule_pairs: list[tuple[list[Sprite], list[Sprite]]] = []
        for divider in sorted(
            self.current_level.get_sprites_by_name("rule_divider"),
            key=lambda s: (s.y, s.x),
        ):
            # Symbols at the left and right ends of the divider start lhs and rhs
            lhs_head = self.current_level.get_sprite_at(divider.x, divider.y, "symbol")
            assert lhs_head
            lhs = [lhs_head]
            # Extend lhs with the adjacent symbols to the left
            while prev := self._get_adjacent_symbol(lhs[0], -1):
                lhs.insert(0, prev)
            rhs_head = self.current_level.get_sprite_at(divider.x + divider.width, divider.y, "symbol")
            assert rhs_head
            rhs = [rhs_head]
            # Extend rhs with the adjacent symbols to the right
            while nxt := self._get_adjacent_symbol(rhs[-1], 1):
                rhs.append(nxt)
            self.rule_pairs.append((lhs, rhs))

        # Seeds of the variant changes
        variant_seeds = [7, 7, 32, 18, 23, 11]
        rng.seed(variant_seeds[self._current_level_index])

        if self.current_level.get_data("alter_rules"):
            # alter_rules mode: change the symbols of both lhs and rhs
            for lhs, rhs in self.rule_pairs:
                for symbol_list in (lhs, rhs):
                    steps = rng.randint(0, 6)
                    for i, sym in enumerate(symbol_list):
                        for _ in range(steps):
                            sym = self._cycle_symbol_variant(sym, 1)
                        symbol_list[i] = sym
        else:
            # Normal mode: change only the symbols of input_symbols_lower
            for i, rhs_sym in enumerate(self.input_symbols_lower):
                for _ in range(rng.randint(0, 6)):
                    rhs_sym = self._cycle_symbol_variant(rhs_sym, 1)
                self.input_symbols_lower[i] = rhs_sym

        # Hide the marker sprites
        for marker in self.current_level.get_sprites_by_tag("marker"):
            marker.set_visible(False)

        # Create and add the selector sprites
        self.selector_index = 0
        self.selector_parts = [
            sprites["selector_top1"].clone(),
            sprites["selector_top1"].clone().set_rotation(180),
        ]
        for part in self.selector_parts:
            self.current_level.add_sprite(part)
        self._update_selector_position()

        # Moves budget (levels 1-5: 128, level 6: 256)
        self.vfpimnmtnta = 128 if self._current_level_index <= 4 else 256
        self.upmkivwyrxz = self.vfpimnmtnta

        # Reset the win animation state
        self.victory_step = -1
        self.matched_lhs_rhs: list[tuple[list[Sprite], list[Sprite]]] = []
        self.highlight_sprites: list[list[Sprite]] = []
        self.pending_highlights: list[Sprite] = []

        self._emit_initial_layout()

    # [layout] lines of the initial placement
    def _emit_initial_layout(self) -> None:
        """Store the placement of the main sprites at level start as [layout] lines.

        Always called at the end of on_set_level; the wrapper removes the lines from the
        action log unless the layout option is on.

        Rows:
          symbol         : symbols of the rows (the sname gives set and variant)
          rule_panel     : background panels of the rules (blue = lhs, pink/yellow = rhs)
          rule_divider   : gray divider between the lhs and rhs of a rule
          selector       : selector arrows of the selected symbol
          remaining_step : remaining-moves bar (nonsprite)
        The background, the win highlight (rule_highlight_bg) and the hidden markers
        are skipped.
        """
        _layout_rows: list[dict] = []

        for _spr in self.current_level.get_sprites():
            if not _spr.is_visible:
                continue
            _tags = list(_spr.tags) if _spr.tags else []
            # role is the machine identifier; role_en is the name used in the description
            # ("Reference" for rule sprites, "Cursor" for the selector).
            if "symbol" in _tags:
                _role, _role_en = "symbol", "Symbol"
            elif _spr.name.startswith("rule_panel"):
                _role, _role_en = "rule_panel", "Reference panel"
            elif _spr.name == "rule_divider":
                _role, _role_en = "rule_divider", "Reference divider"
            elif _spr.name.startswith("selector"):
                _role, _role_en = "selector", "Cursor"
            else:
                continue
            _dx, _dy, _dw, _dh = self._to_display_bbox(_spr)
            _layout_rows.append({
                "role":    _role,
                "role_en": _role_en,
                "sname":   _spr.name,
                "dx":      _dx, "dy": _dy,
                "dw":      _dw, "dh": _dh,
            })

        # Remaining-moves bar (nonsprite; x/y/width/height are already 64x64 display coordinates)
        try:
            _ns_status = self.get_nonsprite_status() or []
        except Exception:
            _ns_status = []
        for _ns in _ns_status:
            if _ns.get("name") != "moves_budget":
                continue
            _layout_rows.append({
                "role":    "remaining_step",
                "sname":   "moves_budget",
                "dx":      int(_ns.get("x", 0)),
                "dy":      int(_ns.get("y", 0)),
                "dw":      int(_ns.get("width", 0)),
                "dh":      int(_ns.get("height", 0)),
            })

        if _layout_rows:
            self._set_event("initial_layout", _layout_rows)

    def _to_display_xy(self, x: int, y: int) -> tuple[int, int]:
        """Grid coordinates -> 64x64 display coordinates (same integer formula as the camera).

        All positions in the action log parameters and descriptions use these coordinates.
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

    def _bar_pixel_len(self, remaining: int) -> int:
        """Filled width of the remaining-moves bar (same formula as render_interface):
        `fill_width = ceil(64 * remaining / max)`. A change of the moves that keeps the
        same fill_width is not logged.
        """
        total = self.vfpimnmtnta
        if total == 0:
            return 0
        r = remaining
        if r < 0:
            r = 0
        if r > total:
            r = total
        # canvas_height is 64 (the size of the rendered canvas)
        return math.ceil(64 * r / total)

    def step(self) -> None:
        """Game logic of one frame.

        Steps
        -----
        1. Clear the step log.
        2. Take a snapshot of the sprites (before state).
        3. During the win animation: animate and return.
        4. ACTION3/ACTION4: move the selector.
        5. ACTION1/ACTION2: change the symbol variant.
        6. Spend a move, check the win (start of the animation) or the game over.
        7. Log the differences between the before and after states (_post_step).
        """
        # 1. Clear the step log
        self.action_log    = []

        # 2. Before snapshot (keyed by id(spr), so clones with the same name are tracked separately)
        _before_sprites = {
            id(spr): {
                "name":     spr.name,
                "x":        spr.x,
                "y":        spr.y,
                "width":    spr.width,
                "height":   spr.height,
                "rotation": spr.rotation,
                "visible":  spr.is_visible,
            }
            for spr in self.current_level.get_sprites()
        }
        _before_moves = self.upmkivwyrxz

        # 3. Win animation
        if self.victory_step >= 0:
            # Current step in the colour sequence
            color_step_size = len(VICTORY_COLOR_SEQUENCE) - 1
            rule_index = self.victory_step // color_step_size
            lhs_sprites, rhs_sprites = self.matched_lhs_rhs[rule_index]
            color_from = VICTORY_COLOR_SEQUENCE[self.victory_step % color_step_size]
            color_to   = VICTORY_COLOR_SEQUENCE[self.victory_step % color_step_size + 1]
            # Lowercase colour names. color_remap() changes the pixels in place, which the
            # sprite diff does not see, so the change is logged here.
            _from_lbl    = COLOR_PALETTE.get(int(color_from), {}).get("label",    str(color_from)).lower()
            _to_lbl      = COLOR_PALETTE.get(int(color_to),   {}).get("label",    str(color_to)).lower()
            # Recolour all sprites of the matched rule from color_from to color_to and log
            # [change]:[*]:[color(...)_(...)] for the sprites whose pixels changed.
            for sym in lhs_sprites + rhs_sprites:
                _before_px = sym.pixels.tobytes()
                sym.color_remap(color_from, color_to)
                if not sym.is_visible:
                    continue
                if sym.pixels.tobytes() == _before_px:
                    continue
                _sdx, _sdy, _sdw, _sdh = self._to_display_bbox(sym)
                # Per frame this is one instant step (e.g. black to red); no colours are
                # interpolated. In the action log, _aggregate_logs merges the 7 steps into
                # one line that lists all colours passed through.
                self.action_log.append(
                    f"[change]:[{sym.name}]:[sname({sym.name});color({_from_lbl})_({_to_lbl});position({_sdx}_{_sdy});bbox({_sdw}_{_sdh})]:The symbol at ({_sdx},{_sdy}) changes color from {_from_lbl} to {_to_lbl}.|The Object at ({_sdx},{_sdy}) changes color from {_from_lbl} to {_to_lbl}."
                )
            # First frame of a rule's animation: place the highlight backgrounds
            if self.victory_step % color_step_size == 1:
                # Log [bright]:[*]:[state(off)] before the previous rule's highlights are
                # removed. pending_highlights still holds the highlights of rule N-1, so
                # the index is (rule_index - 1).
                if self.pending_highlights:
                    _prev_idx = rule_index - 1
                    for _hl in self.pending_highlights:
                        _hdx, _hdy, _hdw, _hdh = self._to_display_bbox(_hl)
                        # Per frame: a highlight goes off. In the action log,
                        # _compose_summary replaces these lines by state(flash) lines.
                        self.action_log.append(
                            f"[bright]:[rule_highlight]:[state(off);index({_prev_idx});sname({_hl.name});position({_hdx}_{_hdy});bbox({_hdw}_{_hdh})]:The reference at ({_hdx},{_hdy}) is no longer highlighted in white.|The Object at ({_hdx},{_hdy}) is no longer highlighted in white."
                        )
                for hlsp in self.pending_highlights:
                    self.current_level.remove_sprite(hlsp)
                self.pending_highlights = []
                for sym in self.highlight_sprites[rule_index]:
                    hl = sprites["rule_highlight_bg"].clone().set_position(sym.x - 2, sym.y - 2)
                    self.current_level.add_sprite(hl)
                    self.pending_highlights.append(hl)
                # The highlight backgrounds are logged as [bright] instead of
                # appear/disappear (_post_step skips them through _BRIGHT_SUPPRESS).
                # Per frame: one line per highlight that goes on. In the action log,
                # _compose_summary replaces these lines by state(flash) lines.
                _rule_hl_info = []
                for _hl in self.pending_highlights:
                    _hdx, _hdy, _hdw, _hdh = self._to_display_bbox(_hl)
                    self.action_log.append(
                        f"[bright]:[rule_highlight]:[state(on);index({rule_index});sname({_hl.name});position({_hdx}_{_hdy});bbox({_hdw}_{_hdh})]:The reference at ({_hdx},{_hdy}) is highlighted in white.|The Object at ({_hdx},{_hdy}) is highlighted in white."
                    )
                    _rule_hl_info.append({
                        "name": _hl.name, "dx": _hdx, "dy": _hdy, "dw": _hdw, "dh": _hdh,
                    })
                # Event read by _compose_summary to add the state(flash) lines.
                _matches = self._log_state.get_event("rule_matches", []) or []
                _matches.append({"index": rule_index, "highlights": _rule_hl_info})
                self._set_event("rule_matches", _matches)
            self.victory_step += 1
            # Animation of all rules done: go to the next level
            if self.victory_step == len(self.matched_lhs_rhs) * color_step_size:
                # next_level() discards the highlights of the last rule; log
                # [bright]:[*]:[state(off)] for each of them first.
                if self.pending_highlights:
                    for _hl in self.pending_highlights:
                        _hdx, _hdy, _hdw, _hdh = self._to_display_bbox(_hl)
                        self.action_log.append(
                            f"[bright]:[rule_highlight]:[state(off);index({rule_index});sname({_hl.name});position({_hdx}_{_hdy});bbox({_hdw}_{_hdh})]:The reference at ({_hdx},{_hdy}) is no longer highlighted in white.|The Object at ({_hdx},{_hdy}) is no longer highlighted in white."
                        )
                self.next_level()
                self._post_step(_before_sprites, _before_moves)
                self.complete_action()
                return
            self._post_step(_before_sprites, _before_moves)
            return

        # 4. ACTION3/ACTION4: move the selector
        elif self.action.id in [GameAction.ACTION3, GameAction.ACTION4]:
            direction = -1 if self.action.id == GameAction.ACTION3 else 1
            if self.current_level.get_data("alter_rules"):
                # alter_rules: move over the flat list of rule sides (num_rules * 2 units,
                # each a list of 1-3 symbols), cyclically
                rule_sides = [sym_list for rule in self.rule_pairs for sym_list in rule]
                self.selector_index = (self.selector_index + direction) % len(rule_sides)
            else:
                # Normal: move within input_symbols_lower
                self.selector_index = (self.selector_index + direction) % len(self.input_symbols_lower)
            self.upmkivwyrxz -= 1
            self._update_selector_position()

        # 5. ACTION1/ACTION2: change the symbol variant
        elif self.action.id in [GameAction.ACTION1, GameAction.ACTION2]:
            direction = -1 if self.action.id == GameAction.ACTION1 else 1
            if self.current_level.get_data("alter_rules"):
                # alter_rules: change all symbols of the selected rule side (lhs or rhs)
                rule_sides = [sym_list for rule in self.rule_pairs for sym_list in rule]
                target_side = rule_sides[self.selector_index]
                for i in range(len(target_side)):
                    target_side[i] = self._cycle_symbol_variant(target_side[i], direction)
            else:
                # Normal: change the selected symbol
                target = self.input_symbols_lower[self.selector_index]
                self.input_symbols_lower[self.selector_index] = self._cycle_symbol_variant(target, direction)
            self.upmkivwyrxz -= 1
            # Win check
            if self._check_win():
                # next_level() sets GameState.WIN only on the last level, so [win] is
                # recorded here on the action that clears any level.
                self._set_event("win", {
                    "en": "[win]:[game]:[]:The level is cleared.|The level is cleared.",
                })
                # Hide the selector and start the animation
                for part in self.selector_parts:
                    part.set_visible(False)
                self.victory_step = 0
                self._post_step(_before_sprites, _before_moves)
                return

        # 6. Out of moves
        if self.upmkivwyrxz == 0:
            self.lose()
        self.complete_action()

        # 7. Log the before/after differences
        self._post_step(_before_sprites, _before_moves)

    # Sprites logged as [bright] instead of appear/disappear (win animation highlights)
    _BRIGHT_SUPPRESS: frozenset = frozenset({"rule_highlight_bg"})

    def _post_step(self, before_sprites: dict, before_moves: int) -> None:
        """Log the differences of the step and append the frame to the frame buffers.

        Line format: [verb]:[target]:[params]:description
        Coordinates are 64x64 display coordinates (_to_display_xy()).
        """
        after_sprites = {
            id(spr): spr for spr in self.current_level.get_sprites()
        }

        # Symbol variant changes become one [change]:[*]:[shape(A3)_(A4);...] line.
        # _cycle_symbol_variant() removes the old sprite (e.g. `symbol_setA3`) and adds a
        # new one (e.g. `symbol_setA4`) at the same place; on screen the pattern changes
        # in place. The shape value is the name without the `symbol_set` prefix
        # (set letter + variant number, e.g. `A3`, `B5`).
        _SHAPE_PREFIX = "symbol_set"
        # Symbols are matched by position, not by id(spr): symbol slots are fixed, and
        # an id can be reused by a new sprite in another slot after remove/clone.
        _shape_change_old_ids: set[int] = set()   # ids skipped by the generic sections
        _shape_change_new_ids: set[int] = set()
        _sym_before: dict[tuple[int, int], tuple[int, dict, str]] = {}
        for spr_id, b in before_sprites.items():
            if b["name"].startswith(_SHAPE_PREFIX) and b["visible"]:
                _sym_before[(b["x"], b["y"])] = (spr_id, b, b["name"][len(_SHAPE_PREFIX):])
        _sym_after: dict[tuple[int, int], tuple[int, "Sprite", str]] = {}
        for spr_id, spr in after_sprites.items():
            if spr.name.startswith(_SHAPE_PREFIX) and spr.is_visible:
                _sym_after[(spr.x, spr.y)] = (spr_id, spr, spr.name[len(_SHAPE_PREFIX):])
        for pos in sorted(set(_sym_before) | set(_sym_after)):
            bent = _sym_before.get(pos)
            aent = _sym_after.get(pos)
            if bent and aent:
                g_id, g_b, g_suffix = bent
                a_id, a_spr, a_suffix = aent
                _shape_change_old_ids.add(g_id)
                _shape_change_new_ids.add(a_id)
                if g_suffix == a_suffix:
                    continue  # same variant: no change
                adx, ady, adw, adh = self._to_display_bbox(a_spr)
                g_variant = f"set {g_suffix[0]}, variant {g_suffix[1:]}"
                a_variant = f"set {a_suffix[0]}, variant {a_suffix[1:]}"
                self.action_log.append(
                    f"[change]:[{a_spr.name}]:[sname({a_spr.name});shape({g_suffix})_({a_suffix});position({adx}_{ady});bbox({adw}_{adh})]:The symbol at ({adx},{ady}) changes to a different shape.|The Object at ({adx},{ady}) changes to a different shape."
                )
            elif aent and not bent:
                a_id, a_spr, _sfx = aent
                _shape_change_new_ids.add(a_id)
                dx, dy, dw, dh = self._to_display_bbox(a_spr)
                self.action_log.append(
                    f"[appear]:[{a_spr.name}]:[sname({a_spr.name});position({dx}_{dy});bbox({dw}_{dh})]:{a_spr.name} appears at ({dx},{dy}).|Object appears at ({dx},{dy})."
                )
            elif bent and not aent:
                g_id, g_b, _sfx = bent
                _shape_change_old_ids.add(g_id)
                _arc_sc = min(64 // self.camera.width, 64 // self.camera.height)
                bdx, bdy = self._to_display_xy(g_b["x"], g_b["y"])
                bdw = int(g_b.get("width", 0)) * _arc_sc
                bdh = int(g_b.get("height", 0)) * _arc_sc
                self.action_log.append(
                    f"[disappear]:[{g_b['name']}]:[sname({g_b['name']});position({bdx}_{bdy});bbox({bdw}_{bdh})]:{g_b['name']} disappears from ({bdx},{bdy}).|Object disappears from ({bdx},{bdy})."
                )

        # Appear (not in before, or hidden -> visible). Symbols are handled by the
        # position-based block above.
        for spr_id, spr in after_sprites.items():
            if spr.name in self._BRIGHT_SUPPRESS:
                continue
            if spr.name.startswith(_SHAPE_PREFIX):
                continue
            if spr_id in _shape_change_new_ids:
                continue
            b = before_sprites.get(spr_id)
            if b is None or (not b["visible"] and spr.is_visible):
                if not spr.is_visible:
                    continue
                dx, dy, dw, dh = self._to_display_bbox(spr)
                _sub_en = _desc_name(spr.name)
                self.action_log.append(
                    f"[appear]:[{spr.name}]:[sname({spr.name});position({dx}_{dy});bbox({dw}_{dh})]:{_sub_en} appears at ({dx},{dy}).|Object appears at ({dx},{dy})."
                )

        # Disappear (not in after, or visible -> hidden). The bbox comes from the snapshot
        # dict because the sprite may be gone.
        _arc_scale_d = min(64 // self.camera.width, 64 // self.camera.height)
        for spr_id, b in before_sprites.items():
            if b["name"] in self._BRIGHT_SUPPRESS:
                continue
            if b["name"].startswith(_SHAPE_PREFIX):
                continue
            if spr_id in _shape_change_old_ids:
                continue
            spr = after_sprites.get(spr_id)
            gone = spr is None and b["visible"]
            hid  = spr is not None and b["visible"] and not spr.is_visible
            if gone or hid:
                bdx, bdy = self._to_display_xy(b["x"], b["y"])
                bdw = int(b.get("width", 0))  * _arc_scale_d
                bdh = int(b.get("height", 0)) * _arc_scale_d
                _sub_en = _desc_name(b["name"])
                self.action_log.append(
                    f"[disappear]:[{b['name']}]:[sname({b['name']});position({bdx}_{bdy});bbox({bdw}_{bdh})]:{_sub_en} disappears from ({bdx},{bdy}).|Object disappears from ({bdx},{bdy})."
                )

        # Move and rotate (visible sprites only). _BRIGHT_SUPPRESS sprites are logged as
        # [bright] and get no [move]/[rotate] line; a reused id(spr) of a new highlight
        # would otherwise look like a move.
        _selector_part_ids = {id(part) for part in self.selector_parts}
        for spr_id, spr in after_sprites.items():
            if not spr.is_visible:
                continue
            if spr.name in self._BRIGHT_SUPPRESS:
                continue
            if spr.name.startswith(_SHAPE_PREFIX):
                continue  # symbol slots are fixed; symbols never move
            b = before_sprites.get(spr_id)
            if b is None or not b["visible"]:
                continue
            if (spr.x, spr.y) != (b["x"], b["y"]):
                bdx, bdy = self._to_display_xy(b["x"], b["y"])
                adx, ady, adw, adh = self._to_display_bbox(spr)
                _sub_en = _desc_name(spr.name)
                self.action_log.append(
                    f"[move]:[{spr.name}]:[sname({spr.name});position({bdx}_{bdy})_({adx}_{ady});bbox({adw}_{adh})]:{_sub_en} moves from ({bdx},{bdy}) to ({adx},{ady}).|Object moves from ({bdx},{bdy}) to ({adx},{ady})."
                )
            if spr.rotation != b["rotation"]:
                _rdx, _rdy, _rdw, _rdh = self._to_display_bbox(spr)
                _sub_en = _desc_name(spr.name)
                self.action_log.append(
                    f"[rotate]:[{spr.name}]:[sname({spr.name});position({_rdx}_{_rdy});bbox({_rdw}_{_rdh});angle({b['rotation']})_({spr.rotation})]:{_sub_en} at ({_rdx},{_rdy}) rotates from {b['rotation']}° to {spr.rotation}°.|Object at ({_rdx},{_rdy}) rotates from {b['rotation']}° to {spr.rotation}°."
                )
            if spr_id in _selector_part_ids and (spr.width, spr.height) != (b["width"], b["height"]):
                sdx, sdy, sdw, sdh = self._to_display_bbox(spr)
                bdw = int(b["width"]) * _arc_scale_d
                bdh = int(b["height"]) * _arc_scale_d
                self.action_log.append(
                    f"[change]:[selector]:[sname({spr.name});size({bdw}_{bdh})_({sdw}_{sdh});position({sdx}_{sdy});bbox({sdw}_{sdh})]:The cursor at ({sdx},{sdy}) changes size from ({bdw},{bdh}) to ({sdw},{sdh}).|The Object at ({sdx},{sdy}) changes size from ({bdw},{bdh}) to ({sdw},{sdh})."
                )

        # Change of the remaining moves (the OFF_WHITE bar at the bottom)
        after_moves = self.upmkivwyrxz
        if after_moves != before_moves and self._bar_pixel_len(before_moves) != self._bar_pixel_len(after_moves):
            # The description gives the drawn length in pixels (P->Q px); count(...) keeps
            # the internal move counts.
            _rng = f"{self._bar_pixel_len(before_moves)}→{self._bar_pixel_len(after_moves)} px"
            if after_moves < before_moves:
                self.action_log.append(
                    f"[change]:[moves]:[sname(moves_budget);count({before_moves})_({after_moves})]:The off-white step bar at the bottom shrinks from the right ({_rng}).|The off-white Object at the bottom shrinks from the right ({_rng})."
                )
            else:
                self.action_log.append(
                    f"[change]:[moves]:[sname(moves_budget);count({before_moves})_({after_moves})]:The off-white step bar at the bottom extends to the right ({_rng}).|The off-white Object at the bottom extends to the right ({_rng})."
                )

        # Game state (win / game over); ARCBaseGame._state is GameState.WIN / GAME_OVER
        state = getattr(self, "_state", None)
        state_name = getattr(state, "name", None) or str(state) if state is not None else ""
        if state_name == "WIN" or state_name.endswith(".WIN"):
            self._set_event("win", {
                "en": "[win]:[game]:[]:The level is cleared.|The level is cleared.",
            })
        elif state_name == "GAME_OVER" or state_name.endswith(".GAME_OVER"):
            self._set_event("gameover", {
                "en": "[gameover]:[game]:[]:No moves remaining, game over.|The Object is exhausted, game over.",
            })

        # Per-frame data
        if hasattr(self, "_frame_sprite_log"):
            self._frame_sprite_log.append(self.get_sprite_status())
        if hasattr(self, "_frame_nonsprite_log"):
            self._frame_nonsprite_log.append(self.get_nonsprite_status())
        self._log_state.snapshot_step()

    def _cycle_symbol_variant(self, sym: Sprite, direction: int) -> Sprite:
        """Replace a symbol by its previous/next variant and return the new sprite.

        The last digit of the name (1-7) is changed by direction, cyclically modulo
        NUM_VARIANTS. The old sprite is removed and the new one added.

        Parameters
        ----------
        sym       : sprite to change.
        direction : +1 = next variant, -1 = previous variant.

        Returns
        -------
        Sprite
            The new sprite.
        """
        # New variant number from the last digit
        new_variant_name = sym.name[:-1] + str(
            (int(sym.name[-1]) + direction - 1) % NUM_VARIANTS + 1
        )
        # Clone the new variant at the same position and rotation
        new_sym = (
            sprites[new_variant_name]
            .clone()
            .set_position(sym.x, sym.y)
            .set_rotation(sym.rotation)
        )
        self.current_level.remove_sprite(sym)
        self.current_level.add_sprite(new_sym.set_blocking(BlockingMode.BOUNDING_BOX))
        return new_sym

    def _update_selector_position(self) -> None:
        """Move the selector arrows to the current selector_index.

        alter_rules mode selects a rule side and sets the selector width to its length;
        normal mode selects a symbol of input_symbols_lower.
        """
        target_sym: Sprite = Sprite([[]])
        if self.current_level.get_data("alter_rules"):
            # alter_rules: a rule side (lhs or rhs) is selected; the selector is placed at its
            # first symbol and uses selector_top{N} for a side of N symbols (1-3).
            rule_sides = [sym_list for rule in self.rule_pairs for sym_list in rule]
            target_side = rule_sides[self.selector_index]
            target_sym = target_side[0]
            for part in self.selector_parts:
                part.pixels = sprites[f"selector_top{len(target_side)}"].pixels
        else:
            target_sym = self.input_symbols_lower[self.selector_index]
        y_offset = 4
        self.selector_parts[0].set_position(target_sym.x, target_sym.y - y_offset)
        self.selector_parts[1].set_position(
            target_sym.x, target_sym.y + target_sym.height - 2 + y_offset
        )

    def _check_win(self) -> bool:
        """Win check.

        True when output_symbols is covered by rule lhs patterns and the corresponding
        positions of input_symbols_lower match the rule rhs patterns.

        Returns
        -------
        bool
            True when all rule pairs match.
        """
        def _try_double_translation(
            lhs: list[Sprite], rhs: list[Sprite]
        ) -> tuple[list[Sprite], list[Sprite], bool]:
            """Rule chaining of double_translation mode.

            If a marker sprite (tag "marker") at the first lhs symbol has a name ending
            in "2", the rule is skipped. If it ends in "1", the rule that starts at the
            symbol under the matching "2" marker is appended to lhs and rhs.
            """
            marker = self.current_level.get_sprite_at(lhs[0].x, lhs[0].y, "marker")
            if not marker:
                return (lhs, rhs, False)
            if marker.name.endswith("2"):
                return ([], [], True)
            # Symbol under the matching "2" marker
            marker2_name = marker.name.replace("1", "2")
            marker2 = self.current_level.get_sprites_by_name(marker2_name)[0]
            sym_at_marker2 = self.current_level.get_sprite_at(marker2.x, marker2.y, "symbol")
            # Rule pair that starts with that symbol
            matching_rule = next(
                (rule for rule in self.rule_pairs if sym_at_marker2 == rule[0][0]), None
            )
            if not matching_rule:
                return (lhs, rhs, False)
            return (lhs + matching_rule[0], rhs + matching_rule[1], False)

        input_pos = 0    # current position in output_symbols
        output_pos = 0   # current position in input_symbols_lower
        self.matched_lhs_rhs = []
        self.highlight_sprites = []

        while input_pos < len(self.output_symbols):
            for lhs, rhs in self.rule_pairs:
                if not self._sequence_matches(self.output_symbols, input_pos, lhs):
                    continue
                # rhs to match (tree_translation / double_translation)
                extra_highlights: list[Sprite] = []
                if self.current_level.get_data("tree_translation"):
                    # tree_translation: every rhs symbol must start the lhs of another rule
                    resolved_rhs: list[Sprite] = []
                    failed = False
                    for rhs_sym in rhs:
                        for sub_lhs, sub_rhs in self.rule_pairs:
                            if sub_lhs[0].name == rhs_sym.name:
                                resolved_rhs += sub_rhs
                                extra_highlights += [rhs_sym] + sub_lhs
                                break
                        else:
                            failed = True
                            break
                    if failed:
                        continue
                    rhs = resolved_rhs
                elif self.current_level.get_data("double_translation"):
                    lhs, rhs, skip = _try_double_translation(lhs, rhs)
                    if skip:
                        continue
                    # Translate rhs once more with another rule
                    for sub_lhs, sub_rhs in self.rule_pairs:
                        sub_lhs, sub_rhs, skip = _try_double_translation(sub_lhs, sub_rhs)
                        if skip:
                            continue
                        if all(a.name == b.name for a, b in zip(rhs, sub_lhs)):
                            extra_highlights = list(rhs) + list(sub_lhs)
                            rhs = sub_rhs
                            break
                    else:
                        continue

                # Check the rhs part of input_symbols_lower
                if not self._sequence_matches(self.input_symbols_lower, output_pos, rhs):
                    return False

                # Match: record it and go to the next position
                matched_l = self.output_symbols[input_pos: input_pos + len(lhs)]
                matched_r = self.input_symbols_lower[output_pos: output_pos + len(rhs)]
                self.matched_lhs_rhs.append((matched_l, matched_r))
                self.highlight_sprites.append(lhs + rhs + extra_highlights)
                input_pos  += len(lhs)
                output_pos += len(rhs)
                break
            else:
                return False

        return True

    def _sequence_matches(
        self, symbol_list: list[Sprite], start: int, pattern: list[Sprite]
    ) -> bool:
        """True when symbol_list[start:] starts with the names of pattern.

        Parameters
        ----------
        symbol_list : symbols to search.
        start       : start index.
        pattern     : pattern to match.

        Returns
        -------
        bool
        """
        if start + len(pattern) > len(symbol_list):
            return False
        return all(
            symbol_list[start + i].name == pattern[i].name
            for i in range(len(pattern))
        )

    def _get_adjacent_symbol(self, sym: Sprite, direction: int) -> Sprite | None:
        """Symbol next to sym (direction * SYMBOL_STEP away on the same row).

        Parameters
        ----------
        sym       : reference sprite.
        direction : +1 = right neighbour, -1 = left neighbour.

        Returns
        -------
        Sprite | None
            The neighbour, or None.
        """
        neighbor = None
        for s in self.all_symbols:
            if s.x == sym.x + direction * SYMBOL_STEP and s.y == sym.y:
                neighbor = s
                break
        return neighbor

    def _get_hidden_state(self) -> np.ndarray:
        """Hidden state for the engine: the remaining moves."""
        return np.array([self.upmkivwyrxz])

    def _set_event(self, key: str, value) -> None:
        """Set a semantic event (not in the per-frame log; read by the post_process of
        get_action_log())."""
        self._log_state.set_event(key, value)

    # Game-specific aggregation (colour sequence of the win animation).
    # The win animation steps through VICTORY_COLOR_SEQUENCE within one action
    # (black, red, green, purple, magenta, blue, orange, white: 7 steps).
    # default_aggregator merges a colour chain of one (target, position) into a single
    # color(first)_(last) line; _aggregate_logs runs default_aggregator and then
    # rewrites the description of such lines to list all colours passed through.
    _RE_AGG_COLOR = re.compile(
        r'^\[change\]:\[(?P<target>.+?)\]:\[(?P<params>[^\]]*)\]:(?P<desc>.*)$'
    )
    _RE_COLOR_PARAM = re.compile(r'color\((\w+)\)_\((\w+)\)')
    _RE_POS_PARAM   = re.compile(r'position\(([^)]+)\)')

    @staticmethod
    def _collect_color_chains(frame_logs: list[list[str]]) -> dict[tuple[str, str], list[str]]:
        """Colour sequence per (target, position) from the per-frame logs.

        Uses the same key (target, position string) and the same link condition
        (previous to == current from) as the colour chain merge of default_aggregator,
        so each sequence belongs to one merged line. A key whose lines do not form a
        single chain is dropped.
        """
        chains: dict[tuple[str, str], list[str]] = {}
        broken: set[tuple[str, str]] = set()
        for frame in frame_logs:
            for line in frame:
                m = Tr87._RE_AGG_COLOR.match(line)
                if not m:
                    continue
                mc = Tr87._RE_COLOR_PARAM.search(m.group("params"))
                if not mc:
                    continue
                mp = Tr87._RE_POS_PARAM.search(m.group("params"))
                key = (m.group("target"), mp.group(1) if mp else "")
                if key in broken:
                    continue
                c_from, c_to = mc.group(1), mc.group(2)
                seq = chains.get(key)
                if seq is None:
                    chains[key] = [c_from, c_to]
                elif seq[-1] == c_from:
                    seq.append(c_to)
                else:
                    # Not a single chain: this key is not rewritten.
                    broken.add(key)
                    chains.pop(key, None)
        return chains

    @staticmethod
    def _victory_color_desc(dx: str, dy: str, chain: list[str]) -> tuple[str, str]:
        """Description listing all colours passed through: (normal, anonymized).

        chain = [black, red, green, purple, magenta, blue, orange, white]: the first
        entry is the start colour, the last one the final colour, the others are passed
        through. Form: `changes color from A through B, C ... and Y to Z`.
        """
        start, end, mid = chain[0], chain[-1], chain[1:-1]
        if len(mid) == 1:
            mid_en = mid[0]
        else:
            mid_en = ", ".join(mid[:-1]) + " and " + mid[-1]
        body = f" at ({dx},{dy}) changes color from {start} through {mid_en} to {end}."
        return (f"The symbol{body}", f"The Object{body}")

    @staticmethod
    def _aggregate_logs(frame_logs: list[list[str]]) -> list[str]:
        """Aggregator of tr87: default_aggregator plus the win animation colour sequences."""
        agg = list(default_aggregator(frame_logs))
        chains = Tr87._collect_color_chains(frame_logs)
        if not chains:
            return agg
        for i, line in enumerate(agg):
            m = Tr87._RE_AGG_COLOR.match(line)
            if not m:
                continue
            params = m.group("params")
            mc = Tr87._RE_COLOR_PARAM.search(params)
            mp = Tr87._RE_POS_PARAM.search(params)
            if not mc or not mp:
                continue
            chain = chains.get((m.group("target"), mp.group(1)))
            # Only merged lines (at least one colour passed through) are rewritten; a
            # single step (chain of length 2) keeps the per-frame sentence.
            if not chain or len(chain) < 3:
                continue
            # The ends of the sequence must equal color(FROM)_(TO) of the line; the
            # params are kept unchanged.
            if chain[0] != mc.group(1) or chain[-1] != mc.group(2):
                continue
            pos = mp.group(1)
            if "_" not in pos:
                continue
            dx, dy = pos.split("_", 1)
            desc, secret = Tr87._victory_color_desc(dx, dy, chain)
            agg[i] = f"[change]:[{m.group('target')}]:[{params}]:{desc}|{secret}"
        return agg

    def _compose_summary(
        self,
        agg: list[str],
        events: dict,
    ) -> list[str]:
        """post_process of the action log.

        1. Remove the per-frame [bright]:[rule_highlight]:[state(on/off)] lines (they
           stay in the per-frame log).
        2. Append [bright]:[rule_highlight]:[state(flash)] lines for the highlights of
           each matched rule (rule_matches event).
        3. Append the [win]/[miss]/[gameover]/[layout] lines with compose_default_summary.
        """
        # 1. Remove the per-frame rule_highlight on/off lines
        kept: list[str] = []
        for line in agg:
            if line.startswith("[bright]:[rule_highlight]:"):
                continue
            kept.append(line)

        # 2. state(flash) lines from the rule_matches event
        rule_matches = events.get("rule_matches") or []
        _hl_seen: set = set()   # each (index, sname, position, bbox) only once
        for entry in rule_matches:
            idx = entry["index"]
            for h in entry.get("highlights", []):
                _hl_key = (idx, h["name"], h["dx"], h["dy"], h["dw"], h["dh"])
                if _hl_key in _hl_seen:
                    continue
                _hl_seen.add(_hl_key)
                kept.append(
                    f"[bright]:[rule_highlight]:[state(flash);index({idx});sname({h['name']});"
                    f"position({h['dx']}_{h['dy']});bbox({h['dw']}_{h['dh']})]:"
                    f"The reference at ({h['dx']},{h['dy']}) is highlighted in white.|The Object at ({h['dx']},{h['dy']}) is highlighted in white."
                )

        # 3. Standard summary lines
        return compose_default_summary(kept, events)

    # Accessors of the action log state used by the wrapper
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

    def reset_logs(self) -> None:
        self._log_state.reset()

    def get_action_log_frame(self) -> list[list[str]]:
        return self._log_state.get_frame_logs()

    def get_action_log(self) -> list[str]:
        return self._log_state.get_action_log()

    def get_sprite_status(self) -> list[dict]:
        """Status of the visible sprites (sprite_status of the session record).

        Each entry: { spr_id, name, label, tags, x, y, width, height, rotation }

        spr_id: Python id(spr), stable for the session; used as a key by the front end.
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

    def get_nonsprite_status(self) -> list[dict]:
        """Status of the non-sprite UI elements (nonsprite_status of the session record).

        Each entry: { name, label, value, max, x, y, width, height }

        One entry: the remaining-moves bar.
        """
        result = []
        # MovesProgressBar.render_interface draws the bar on the bottom row (y=63); the
        # same coordinates are returned here (also used for sname=moves_budget).
        result.append({
            "name":     "moves_budget",
            "label":    "Moves Remaining",
            "value":    self.upmkivwyrxz,
            "max":      self.vfpimnmtnta,
            "x":        0, "y":      63,
            "width":    64, "height": 1,
        })
        return result

    def get_game_knowledge(self) -> dict:
        """Return GAME_KNOWLEDGE (the description of the game; not sent to the agents or the judges)."""
        return GAME_KNOWLEDGE
