"""Bridge between server.py and the game engine (arcengine).

- reads the game list (games.json) and loads the game files (gamesofts/modify/<game>/<game>.py)
- sends actions to the game (perform_action) and returns the resulting FrameDataRaw
- collects, for every frame of an action, the sprite and non-sprite status, the per-frame event lines, the level index
  and the label masks, and builds the event log of the action
- records the session with SessionRecorder (session.json)
"""

from __future__ import annotations

import importlib.util
import re
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
from arcengine import ActionInput, GameAction

from gamesofts.config import DEFAULT_FPS
from gamesofts.recorder import SessionRecorder

# Options of the event log (all off by default; the experiments used the defaults):
# - _DEBUG_SNAME: keep the sname(...) parameter (internal sprite name) in the event lines; by default it is removed.
# - _EMIT_LAYOUT: keep the [layout] lines (initial placement of a level) and use the anonymized description
#   (the part after "|") instead of the description.
_DEBUG_SNAME: bool = False
_EMIT_LAYOUT: bool = False


def set_debug_sname(enabled: bool) -> None:
    global _DEBUG_SNAME
    _DEBUG_SNAME = bool(enabled)


def set_emit_layout(enabled: bool) -> None:
    global _EMIT_LAYOUT
    _EMIT_LAYOUT = bool(enabled)


# gamesofts/
GAMES_DIR = Path(__file__).parent

# instrumented games: gamesofts/modify/<game>/<game>.py
MODIFY_DIR = GAMES_DIR / "modify"

# session records
RECORDINGS_DIR = GAMES_DIR.parent / "recordings"

# game list
GAMES_JSON = GAMES_DIR / "games.json"


def load_games_config() -> list[dict]:
    """All entries of games.json."""
    with open(GAMES_JSON, encoding="utf-8") as f:
        return json.load(f)


class GameWrapper:
    """One loaded game, its recording and the per-action logs.

        wrapper = GameWrapper()
        wrapper.set_agent_run_dir(Path("recordings/agent/example"))
        wrapper.load_game("+ls20")
        frame = wrapper.send_action(4)        # ACTION4
        path  = wrapper.save_recording()
        wrapper.unload_game()
    """

    def __init__(self) -> None:
        self.game_id:      str | None = None
        self.game                     = None   # game instance (ARCBaseGame)
        self.latest_frame             = None   # latest FrameDataRaw

        # game list (reloaded when games.json changes)
        self._games_config: list[dict] = []
        self._games_map: dict[str, dict] = {}
        self._games_json_mtime: float = 0.0
        self._refresh_games_config()

        self._recorder: Optional[SessionRecorder] = None

        # folder of the recordings of the card (<run_dir>/<game_id>/<session_id>/); set with set_agent_run_dir()
        self.agent_run_dir: Path | None = None

        # module cache: game_id -> (mtime, module); a game module is executed again only when its file changes
        self._module_cache: dict[str, tuple[float, object]] = {}

        # state after the last action
        self._last_action_log:       list[str]  = []
        self._last_sprite_status:    list[dict] = []
        self._last_nonsprite_status: list[dict] = []

        # per-frame history of the last action (one entry per visual frame)
        self._last_frame_sprite_history:    list[list[dict]] = []
        self._last_frame_nonsprite_history: list[list[dict]] = []
        self._last_frame_log_history:       list[list[str]]  = []
        self._last_frame_mask_history:      list[dict]       = []  # label -> binary mask
        self._last_frame_level_history:     list[int]        = []

    # ------------------------------------------------------------------
    # sprite ids
    # ------------------------------------------------------------------

    @staticmethod
    def _inject_spr_ids(snapshot: list[dict], game) -> None:
        """Add spr_id (the Python object id of the sprite) to every entry of a sprite snapshot.

        get_sprite_status() lists the visible sprites of current_level.get_sprites() in the same order, so the
        entries are paired with the sprites in order; clones with the same label get distinct ids.
        """
        if not snapshot or "spr_id" in snapshot[0]:
            return
        level = getattr(game, "current_level", None)
        if level is None:
            return
        try:
            visible = [spr for spr in level.get_sprites() if spr.is_visible]
            for entry, spr in zip(snapshot, visible):
                entry["spr_id"] = id(spr)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # label masks
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_label_masks_for_game(game) -> dict[str, np.ndarray]:
        """64x64 binary mask per label for the current frame.

        Each visible sprite is rendered (rotation applied) and stamped at its display position (camera transform
        applied, scaled), so that the masks match the 64x64 frame.

        Returns:
            {label: np.ndarray(64, 64, uint8)}; label is the display name of the sprite's tag or spr.name
        """
        masks: dict[str, np.ndarray] = {}
        level = getattr(game, "current_level", None)
        if level is None:
            return masks

        # camera transform (scale, x_off, y_off, cam_x, cam_y); identity without a camera
        cam = getattr(game, "camera", None)
        cam_x = cam_y = 0
        scale = 1
        x_off = y_off = 0
        if cam is not None:
            try:
                scale, x_off, y_off = cam._calculate_scale_and_offset()
                cam_x, cam_y = cam.x, cam.y
            except Exception:
                scale = 1
                x_off = y_off = 0

        tag_names: dict[str, str] = getattr(game, "_tag_display_names", {})

        for spr in level.get_sprites():
            if not spr.is_visible:
                continue
            tags  = list(spr._tags) if spr._tags else []
            label = next((tag_names[t] for t in tags if t in tag_names), spr.name)

            if label not in masks:
                masks[label] = np.zeros((64, 64), dtype=np.uint8)

            rendered = spr.render()   # rotation applied, world size (sh, sw)
            sh, sw   = rendered.shape

            # display position
            dx = (int(spr.x) - cam_x) * scale + x_off
            dy = (int(spr.y) - cam_y) * scale + y_off

            bin_mask = (rendered != -1).astype(np.uint8)
            if scale > 1:
                bin_mask = np.repeat(np.repeat(bin_mask, scale, axis=0), scale, axis=1)

            H, W = bin_mask.shape
            # clip to the 64x64 grid
            r0 = max(0, -dy);  r1 = min(H, 64 - dy)
            c0 = max(0, -dx);  c1 = min(W, 64 - dx)
            if r1 <= r0 or c1 <= c0:
                continue

            masks[label][dy + r0:dy + r1, dx + c0:dx + c1] |= bin_mask[r0:r1, c0:c1]

        return masks

    # ------------------------------------------------------------------
    # camera transform (world -> 64x64 display)
    # ------------------------------------------------------------------
    # arcengine's camera maps world to display coordinates as
    #   display_x = (world_x - cam.x) * scale + x_offset   (Camera._calculate_scale_and_offset())
    # Sprite positions are recorded in display coordinates. For the frames of one action, the camera state at the
    # end of the action is used. The games write their event lines in display coordinates already.

    @staticmethod
    def _camera_transform(game) -> tuple[int, int, int, int, int] | None:
        """(cam_x, cam_y, scale, x_off, y_off) of the game's camera, or None."""
        cam = getattr(game, "camera", None)
        if cam is None:
            return None
        try:
            scale, x_off, y_off = cam._calculate_scale_and_offset()
        except Exception:
            return None
        return cam.x, cam.y, scale, x_off, y_off

    @staticmethod
    def _apply_camera_transform_sprites(
        sprite_status: list[dict],
        cam_t: tuple[int, int, int, int, int] | None,
    ) -> list[dict]:
        """x/y/width/height of the sprite status in display coordinates."""
        if not sprite_status or cam_t is None:
            return sprite_status
        cam_x, cam_y, scale, x_off, y_off = cam_t
        out = []
        for s in sprite_status:
            ns = dict(s)
            ns["x"]      = (s["x"] - cam_x) * scale + x_off
            ns["y"]      = (s["y"] - cam_y) * scale + y_off
            ns["width"]  = s["width"]  * scale
            ns["height"] = s["height"] * scale
            out.append(ns)
        return out

    # ------------------------------------------------------------------
    # game list
    # ------------------------------------------------------------------

    def _refresh_games_config(self) -> bool:
        """Reload games.json when its mtime changed; True if reloaded."""
        try:
            current_mtime = GAMES_JSON.stat().st_mtime
        except OSError:
            return False
        if current_mtime == self._games_json_mtime:
            return False
        self._games_config = load_games_config()
        self._games_map    = {g["game_id"]: g for g in self._games_config}
        self._games_json_mtime = current_mtime
        return True

    def list_games(self) -> list[dict]:
        """All games: {game_id, title, tags, default_fps}."""
        self._refresh_games_config()
        return [
            {
                "game_id":     g["game_id"],
                "title":       g["title"],
                "tags":        g["tags"],
                "default_fps": g["default_fps"],
            }
            for g in self._games_config
        ]

    # ------------------------------------------------------------------
    # load / unload
    # ------------------------------------------------------------------

    def load_game(self, game_id: str) -> None:
        """Load a game, take its initial frame and start a new recording session.

        Raises:
            ValueError: game_id is not in games.json
            RuntimeError: no recording folder was set (set_agent_run_dir)
        """
        self._refresh_games_config()
        if game_id not in self._games_map:
            raise ValueError(f"Unknown game_id: {game_id!r}")
        if self.agent_run_dir is None:
            raise RuntimeError("no recording folder: call set_agent_run_dir() before load_game()")

        # the previous game is dropped (its recording is saved or deleted by the caller)
        self._unload_without_recording()

        self.game_id      = game_id
        self.game         = self._import_game(game_id)
        self._install_step_hook()
        self.latest_frame = self.render_current()

        # Event log of the initial frame: the summary lines that the game set while loading the first level
        # ([layout] lines, removed below unless the layout option is on).
        _initial_en: list[str] = []
        if hasattr(self.game, "get_action_log") and callable(self.game.get_action_log):
            try:
                _initial_en = list(self.game.get_action_log())
            except Exception:
                pass
        _block_filter = GameWrapper._strip_to_secret if _EMIT_LAYOUT else GameWrapper._strip_to_normal
        _initial_en = [_block_filter(e) for e in _initial_en]
        if not _EMIT_LAYOUT:
            _initial_en = [e for e in _initial_en if not e.startswith("[layout]:")]
        if not _DEBUG_SNAME:
            _initial_en = [GameWrapper._strip_sname(e) for e in _initial_en]
        self._last_action_log       = _initial_en
        self._last_sprite_status    = self._get_initial_sprite_status()
        self._last_nonsprite_status = (
            self.game.get_nonsprite_status()
            if hasattr(self.game, "get_nonsprite_status") else []
        )
        self._last_frame_sprite_history    = [self._last_sprite_status]
        self._last_frame_nonsprite_history = [self._last_nonsprite_status]
        self._last_frame_log_history       = [[]]
        self._last_frame_level_history     = [int(getattr(self.game, "_current_level_index", 0))]
        self._last_frame_mask_history      = [
            GameWrapper._compute_label_masks_for_game(self.game)
        ]

        # new recording session in the folder of the card; the initial frame is recorded as action 0 (RESET)
        self._recorder = SessionRecorder(self.agent_run_dir, game_id)
        # GAME_KNOWLEDGE of the game file is stored in the session header
        if hasattr(self.game, "get_game_knowledge"):
            try:
                self._recorder.set_game_knowledge(self.game.get_game_knowledge())
            except Exception:
                pass
        self._recorder.push(
            self.latest_frame,
            action_id=0,
            per_frame_sprite    = self._last_frame_sprite_history,
            per_frame_nonsprite = self._last_frame_nonsprite_history,
            per_frame_logs      = self._last_frame_log_history,
            per_frame_levels    = self._last_frame_level_history,
            per_frame_masks     = self._last_frame_mask_history,
            action_log          = self._last_action_log,
        )

    def unload_game(self) -> None:
        """Drop the loaded game and its recording session (nothing is written)."""
        self._unload_without_recording()

    def set_agent_run_dir(self, run_dir: Path | None) -> None:
        """Folder of the recordings of a card; load_game() then records under <run_dir>/<game_id>/<session_id>/."""
        self.agent_run_dir = run_dir

    def _unload_without_recording(self) -> None:
        self.game_id                       = None
        self.game                          = None
        self.latest_frame                  = None
        self._recorder                     = None
        self._last_action_log              = []
        self._last_sprite_status           = []
        self._last_nonsprite_status        = []
        self._last_frame_sprite_history    = []
        self._last_frame_nonsprite_history = []
        self._last_frame_log_history       = []
        self._last_frame_level_history     = []
        self._last_frame_mask_history      = []

    def _import_game(self, game_id: str):
        """Import the game file (gamesofts/modify/<folder>/<file>.py) and return an instance of its game class."""
        cfg = self._games_map[game_id]

        # folder and file default to the game id without its prefix
        base_id   = game_id.lstrip("+*@")
        folder    = cfg.get("folder", base_id)
        file_stem = cfg.get("file",   folder)

        game_dir  = MODIFY_DIR / folder
        game_file = game_dir / f"{file_stem}.py"

        # the folder of the game file is on sys.path for imports inside the game file
        if str(game_dir) not in sys.path:
            sys.path.insert(0, str(game_dir))

        file_mtime = game_file.stat().st_mtime
        cached = self._module_cache.get(game_id)
        if cached and cached[0] == file_mtime:
            module = cached[1]
        else:
            spec   = importlib.util.spec_from_file_location(game_id, game_file)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self._module_cache[game_id] = (file_mtime, module)

        return getattr(module, cfg["class_name"])()

    # ------------------------------------------------------------------
    # actions
    # ------------------------------------------------------------------

    def send_action(
        self,
        action_id: int,
        x: int | None = None,
        y: int | None = None,
        reasoning: object | None = None,
    ):
        """Perform one action (0 = RESET, 1 to 7 = ACTION1 to ACTION7) and record it.

        ACTION6 takes the 64x64 grid coordinates x and y (0 to 63). `reasoning`, if the client sends it, is stored
        with the first frame of the action in the session record.
        """
        self._require_game()
        if action_id == GameAction.ACTION6.value:
            data = {"x": int(x or 0), "y": int(y or 0)}
            action_input = ActionInput(id=action_id, data=data)
        else:
            action_input = ActionInput(id=action_id)

        self._reset_frame_logs()
        self.latest_frame = self.game.perform_action(action_input, raw=True)
        self._maybe_inject_reset_log(action_id)
        self._collect_frame_logs()

        if self._recorder:
            kwargs = dict(
                action_id           = action_id,
                per_frame_sprite    = self._last_frame_sprite_history,
                per_frame_nonsprite = self._last_frame_nonsprite_history,
                per_frame_logs      = self._last_frame_log_history,
                per_frame_levels    = self._last_frame_level_history,
                per_frame_masks     = self._last_frame_mask_history,
                action_log          = self._last_action_log,
                reasoning           = reasoning,
            )
            if action_id == GameAction.ACTION6.value:
                kwargs["click_x"] = data["x"]
                kwargs["click_y"] = data["y"]
            self._recorder.push(self.latest_frame, **kwargs)
        return self.latest_frame

    # ------------------------------------------------------------------
    # per-action logs
    # ------------------------------------------------------------------

    def _reset_frame_logs(self) -> None:
        """Clear the per-frame buffers of the game before perform_action()."""
        # the game's reset_logs() clears its own buffers (event log state and others)
        if hasattr(self.game, "reset_logs") and callable(self.game.reset_logs):
            self.game.reset_logs()

        if hasattr(self.game, "_frame_sprite_log"):
            self.game._frame_sprite_log = []
        if hasattr(self.game, "_frame_nonsprite_log"):
            self.game._frame_nonsprite_log = []
        if hasattr(self.game, "_frame_action_logs"):
            self.game._frame_action_logs = []
        # games with _GAME_MANAGED_AGG keep their own action_log per action
        if getattr(self.game, "_GAME_MANAGED_AGG", False):
            self.game.action_log = []
        if hasattr(self.game, "_aggregate_extras"):
            self.game._aggregate_extras = []
        # buffers filled by the step hook
        self.game._frame_sprite_snapshots = []
        self.game._frame_mask_snapshots   = []
        self.game._frame_level_index_history = []

    def _maybe_inject_reset_log(self, action_id: int) -> None:
        """For RESET, add the [reset] line to the event log of the action.

        The reset of the game engine runs without the game's change detection, so the [reset] event is set here
        for every game (`_log_state.set_event("reset", ...)`); compose_default_summary puts it first in the action
        log. It is not part of the per-frame log.
        """
        if action_id != GameAction.RESET.value:
            return
        en_msg = "[reset]:[game]:[]:The game state is reset.|The game state is reset."
        log_state = getattr(self.game, "_log_state", None)
        if log_state is not None and hasattr(log_state, "set_event"):
            log_state.set_event("reset", {"en": en_msg})

    # parameter names that are ordered after the main parameters
    _PARAM_POS_NAMES   = frozenset({"position"})
    _PARAM_SNAME_NAMES = frozenset({"sname"})
    _PARAM_BBOX_NAMES  = frozenset({"bbox"})

    # `[verb]:[name]:[p1;p2;...]:desc`; desc may be `desc|anonymized desc`
    _LOG_STRUCT_RE = re.compile(r'^(\[[^\]]+\]):(\[[^\]]+\]):\[([^\]]*)\]:(.*)$')

    # one sname(...) parameter
    _SNAME_PARAM_RE = re.compile(r'sname\([^)]*\)')

    @staticmethod
    def _strip_sname(line: str) -> str:
        """Remove the sname(...) parameter and the separator left by it."""
        s = GameWrapper._SNAME_PARAM_RE.sub('', line)
        s = re.sub(r';;+', ';', s)
        s = s.replace('[;', '[').replace(';]', ']')
        return s

    @staticmethod
    def _strip_to_normal(line: str) -> str:
        """`[verb]:[t]:[p]:desc|anonymized desc` -> `[verb]:[t]:[p]:desc` (lines without "|" unchanged)."""
        m = GameWrapper._LOG_STRUCT_RE.match(line)
        if not m:
            return line
        verb, target, params, desc = m.group(1), m.group(2), m.group(3), m.group(4)
        normal, sep, _secret = desc.partition('|')
        if not sep:
            return line
        return f"{verb}:{target}:[{params}]:{normal}"

    @staticmethod
    def _strip_to_secret(line: str) -> str:
        """`[verb]:[t]:[p]:desc|anonymized desc` -> `[verb]:[t]:[p]:anonymized desc` (lines without "|" unchanged)."""
        m = GameWrapper._LOG_STRUCT_RE.match(line)
        if not m:
            return line
        verb, target, params, desc = m.group(1), m.group(2), m.group(3), m.group(4)
        _normal, sep, secret = desc.partition('|')
        if not sep:
            return line
        return f"{verb}:{target}:[{params}]:{secret}"

    @staticmethod
    def _reorder_log_params(line: str) -> str:
        """Order the parameters of an event line: main parameters, then position, sname and bbox."""
        m = GameWrapper._LOG_STRUCT_RE.match(line)
        if not m:
            return line
        verb, target, params, desc = m.group(1), m.group(2), m.group(3), m.group(4)
        if not params:
            return line

        parts = params.split(';')
        main_parts:  list[str] = []
        pos_parts:   list[str] = []
        sname_parts: list[str] = []
        bbox_parts:  list[str] = []
        for p in parts:
            # the name of a parameter is the text before its first "("
            paren_idx = p.find('(')
            name = p[:paren_idx].strip() if paren_idx >= 0 else p.strip()
            if name in GameWrapper._PARAM_POS_NAMES:
                pos_parts.append(p)
            elif name in GameWrapper._PARAM_SNAME_NAMES:
                sname_parts.append(p)
            elif name in GameWrapper._PARAM_BBOX_NAMES:
                bbox_parts.append(p)
            else:
                main_parts.append(p)

        new_parts = main_parts + pos_parts + sname_parts + bbox_parts
        new_params = ';'.join(new_parts)
        return f'{verb}:{target}:[{new_params}]:{desc}'

    def _install_step_hook(self) -> None:
        """Wrap the game's step() so that every visual frame of perform_action() records the sprite status and the
        level index.

        Sprite status per frame: the game's own _frame_sprite_log if it fills it (spr_id is added here), else
        get_sprite_status(), else the visible sprites of the level.
        """
        game = self.game
        if getattr(game, "_step_hook_installed", False):
            return

        original_step = game.step

        # TAG_DISPLAY_NAMES of the game module, used for the mask labels
        try:
            fn_globals = getattr(original_step, "__globals__",
                                 getattr(getattr(original_step, "__func__", None), "__globals__", {}))
            game._tag_display_names = fn_globals.get("TAG_DISPLAY_NAMES", {})
        except Exception:
            game._tag_display_names = {}

        def _capture_level_index() -> None:
            # The engine increases the score when a level is won but changes _current_level_index only in
            # _really_set_next_level(); recording it per frame gives the level shown in each frame.
            try:
                game._frame_level_index_history.append(int(game._current_level_index))
            except Exception:
                pass

        def _hooked_step() -> None:
            original_step()
            _capture_level_index()

            frame_log = getattr(game, "_frame_sprite_log", None)
            if frame_log:
                try:
                    GameWrapper._inject_spr_ids(frame_log[-1], game)
                except Exception:
                    pass
            else:
                try:
                    if hasattr(game, "get_sprite_status"):
                        snapshot = game.get_sprite_status()
                        GameWrapper._inject_spr_ids(snapshot, game)
                    else:
                        level = getattr(game, "current_level", None)
                        if level is None:
                            return
                        snapshot = [
                            {
                                "spr_id":   id(spr),
                                "name":     spr.name,
                                "label":    spr.name,
                                "tags":     list(spr._tags) if spr._tags else [],
                                "x":        spr.x,
                                "y":        spr.y,
                                "width":    spr.width,
                                "height":   spr.height,
                                "rotation": spr.rotation,
                            }
                            for spr in level.get_sprites()
                            if spr.is_visible
                        ]
                    game._frame_sprite_snapshots.append(snapshot)
                except Exception:
                    pass

        # the level change runs _really_set_next_level() without step(); it is hooked as well
        original_set_next = game._really_set_next_level

        def _hooked_set_next() -> None:
            original_set_next()
            _capture_level_index()

        game.step                    = _hooked_step
        game._really_set_next_level  = _hooked_set_next
        game._step_hook_installed    = True
        game._frame_sprite_snapshots = []
        game._frame_mask_snapshots   = []
        game._frame_level_index_history: list[int] = []

    def _get_initial_sprite_status(self) -> list[dict]:
        """Sprite status after loading (display coordinates, with spr_id)."""
        if hasattr(self.game, "get_sprite_status"):
            status = self.game.get_sprite_status()
            GameWrapper._inject_spr_ids(status, self.game)
            return GameWrapper._apply_camera_transform_sprites(
                status, GameWrapper._camera_transform(self.game))
        return self._fallback_sprite_status()

    def _fallback_sprite_status(self) -> list[dict]:
        """Sprite status from current_level.get_sprites() for a game without get_sprite_status()."""
        try:
            level = getattr(self.game, "current_level", None)
            if level is None:
                return []
            result = []
            for spr in level.get_sprites():
                if not getattr(spr, "is_visible", True):
                    continue
                result.append({
                    "spr_id":   id(spr),
                    "name":     getattr(spr, "name", ""),
                    "label":    getattr(spr, "name", ""),
                    "tags":     list(spr._tags) if getattr(spr, "_tags", None) else [],
                    "x":        getattr(spr, "x", 0),
                    "y":        getattr(spr, "y", 0),
                    "width":    getattr(spr, "width", 1),
                    "height":   getattr(spr, "height", 1),
                    "rotation": getattr(spr, "rotation", 0),
                })
            return GameWrapper._apply_camera_transform_sprites(
                result, GameWrapper._camera_transform(self.game))
        except Exception:
            return []

    def _collect_frame_logs(self) -> None:
        """Collect the per-frame data and the event log of the action after perform_action().

        Every per-frame list gets one entry per visual frame. When a level is won, the engine runs one more
        iteration (_really_set_next_level) without step(), so the hook has one entry less than the frames; the
        missing entries are filled with the state after the action.
        """
        n_frames = len(self.latest_frame.frame) if self.latest_frame and self.latest_frame.frame else 1

        def _current_sprite_snap() -> list[dict]:
            """Sprite status after perform_action() (after a level change: the new level)."""
            if hasattr(self.game, "get_sprite_status"):
                return self.game.get_sprite_status()
            return self._fallback_sprite_status()

        def _fill_gap(data: list, filler_fn) -> list:
            """data padded with filler_fn() (or cut) to n_frames entries."""
            if len(data) >= n_frames:
                return data[:n_frames]
            filler = filler_fn()
            return data + [filler] * (n_frames - len(data))

        # level index of each frame (padded with the current index)
        _lvl_history = list(getattr(self.game, "_frame_level_index_history", []))
        _cur_lvl     = int(getattr(self.game, "_current_level_index", 0))
        if len(_lvl_history) < n_frames:
            _lvl_history += [_cur_lvl] * (n_frames - len(_lvl_history))
        self._last_frame_level_history: list[int] = _lvl_history[:n_frames]

        # sprites: the game's _frame_sprite_log, else the snapshots of the step hook, else one snapshot
        raw_sprite = list(getattr(self.game, "_frame_sprite_log", []))
        if raw_sprite:
            self._last_frame_sprite_history = _fill_gap(raw_sprite, _current_sprite_snap)
        else:
            snapshots = list(getattr(self.game, "_frame_sprite_snapshots", []))
            if snapshots:
                self._last_frame_sprite_history = _fill_gap(snapshots, _current_sprite_snap)
            else:
                self._last_frame_sprite_history = [_current_sprite_snap()] * n_frames
        self._last_sprite_status = (
            self._last_frame_sprite_history[-1] if self._last_frame_sprite_history else []
        )

        # non-sprite status
        raw_nonsprite = list(getattr(self.game, "_frame_nonsprite_log", []))
        if raw_nonsprite:
            ns_filler = lambda: (self.game.get_nonsprite_status()
                                 if hasattr(self.game, "get_nonsprite_status") else [])
            self._last_frame_nonsprite_history = _fill_gap(raw_nonsprite, ns_filler)
        else:
            ns_snap = self.game.get_nonsprite_status() if hasattr(self.game, "get_nonsprite_status") else []
            self._last_frame_nonsprite_history = [ns_snap] * n_frames
        self._last_nonsprite_status = (
            self._last_frame_nonsprite_history[-1] if self._last_frame_nonsprite_history else []
        )

        # per-frame event lines and the aggregated event log of the action, from the game
        fl = self.game.get_action_log_frame()
        self._last_frame_log_history = _fill_gap(list(fl), list) if fl else [[] for _ in range(n_frames)]
        if hasattr(self.game, "get_action_log") and callable(self.game.get_action_log):
            al = self.game.get_action_log()
            self._last_action_log = list(al) if al else []
        else:
            self._last_action_log = []

        # parameter order: main parameters, position, sname, bbox
        self._last_action_log    = [GameWrapper._reorder_log_params(e) for e in self._last_action_log]
        self._last_frame_log_history    = [
            [GameWrapper._reorder_log_params(e) for e in fr] for fr in self._last_frame_log_history
        ]

        # description or anonymized description (layout option)
        _block_filter = GameWrapper._strip_to_secret if _EMIT_LAYOUT else GameWrapper._strip_to_normal
        self._last_action_log    = [_block_filter(e) for e in self._last_action_log]
        self._last_frame_log_history    = [
            [_block_filter(e) for e in fr] for fr in self._last_frame_log_history
        ]

        # sname(...) is removed unless the sname option is on
        if not _DEBUG_SNAME:
            self._last_action_log    = [GameWrapper._strip_sname(e) for e in self._last_action_log]
            self._last_frame_log_history    = [
                [GameWrapper._strip_sname(e) for e in fr] for fr in self._last_frame_log_history
            ]

        # [layout] lines are removed from the action log unless the layout option is on
        if not _EMIT_LAYOUT:
            self._last_action_log    = [e for e in self._last_action_log    if not e.startswith("[layout]:")]

        # [reset]/[win]/[miss]/[gameover] lines belong to the action log only, not to the per-frame log
        _RESULT_PREFIXES = ("[reset]:", "[win]:", "[miss]:", "[gameover]:")
        def _strip_results(frames: list[list[str]]) -> list[list[str]]:
            return [[e for e in fr if not e.startswith(_RESULT_PREFIXES)] for fr in frames]
        self._last_frame_log_history    = _strip_results(self._last_frame_log_history)

        # label masks
        mask_snaps = list(getattr(self.game, "_frame_mask_snapshots", []))
        if mask_snaps:
            self._last_frame_mask_history = _fill_gap(
                mask_snaps,
                lambda: GameWrapper._compute_label_masks_for_game(self.game),
            )
        else:
            self._last_frame_mask_history = [
                GameWrapper._compute_label_masks_for_game(self.game)
            ] * n_frames

        # sprite status in display coordinates (the event lines are written in display coordinates by the games)
        cam_t = GameWrapper._camera_transform(self.game)
        if cam_t is not None:
            self._last_frame_sprite_history = [
                GameWrapper._apply_camera_transform_sprites(snap, cam_t)
                for snap in self._last_frame_sprite_history
            ]
            self._last_sprite_status = (
                self._last_frame_sprite_history[-1] if self._last_frame_sprite_history else []
            )

    # ------------------------------------------------------------------
    # frame
    # ------------------------------------------------------------------

    def render_current(self):
        """Current frame as FrameDataRaw, without an action (camera.render of the current level)."""
        self._require_game()
        from arcengine import FrameDataRaw
        frame_arr = self.game.camera.render(self.game.current_level.get_sprites())
        result = FrameDataRaw()
        result.game_id          = self.game_id
        result.frame            = [frame_arr]
        result.state            = self.game._state
        result.levels_completed = self.game._score
        result.win_levels       = self.game.win_score
        result.available_actions = self.game._available_actions
        return result

    # ------------------------------------------------------------------
    # recording
    # ------------------------------------------------------------------

    def save_recording(self, fps: int | None = None, export_options: dict | None = None) -> str:
        """Write the session record (and the requested files) and return the session folder.

        Args:
            fps           : frame rate of play.mp4 (default: default_fps of the game)
            export_options: {"png": bool, "mp4": bool}
        Raises:
            RuntimeError: no recording session
        """
        if self._recorder is None:
            raise RuntimeError("no recording session")
        if fps is None and self.game_id:
            fps = self._games_map[self.game_id].get("default_fps", DEFAULT_FPS)
        return self._recorder.flush(
            export_options=export_options or {},
            fps=fps or DEFAULT_FPS,
        )

    def delete_recording(self) -> None:
        """Delete the current session folder."""
        if self._recorder:
            self._recorder.delete()
            self._recorder = None

    def _require_game(self) -> None:
        if self.game is None:
            raise RuntimeError("no game is loaded")
