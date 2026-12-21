"""Constants shared by the game server modules."""

# side of the PNG and MP4 frames in pixels (64x64 grid scaled by 8)
CANVAS_SIZE: int = 512

# frame rate used when a game has no default_fps
DEFAULT_FPS: int = 10

# value of the "action" field of a frame recorded after the first frame of an action
# (0 = RESET or initial frame, 1 to 7 = ACTION1 to ACTION7)
ACTION_ANIMATION: int = -1
