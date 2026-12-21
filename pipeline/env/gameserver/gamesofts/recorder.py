"""Session records of the game server.

push() stores the frames of each action in memory; flush() writes session.json (and, if requested, the frames as
PNG files and play.mp4).

session.json:
  {
    "game_id": "+ls20", "session_id": ..., "format_version": 2, "start_time": ..., "end_time": ...,
    "total_frames": ..., "final_state": ..., "game_knowledge": {...},
    "frames": [
      {
        "frame_index":      0,    # frame number in the session
        "action_index":     0,    # action number (0 = initial frame)
        "action":           0,    # 0 = RESET, 1 to 7 = ACTION1 to ACTION7, -1 = further frame of the same action
        "state":            "NOT_FINISHED",
        "levels":           0,    # level index shown in the frame
        "action_log":       [],   # event log of the action (first frame of the action only)
        "action_log_frame": [],   # event lines of this frame
        "reasoning":        null, # reasoning sent with the action, if any (first frame only)
        "sprite_status":    [],
        "nonsprite_status": [],
        "sprite_masks":     {},   # label -> 4096 values (0/1) of the 64x64 mask
        "nonsprite_masks":  {},
        "frame":            [[...64x64 grid...]],
        "click_x": .., "click_y": ..   # ACTION6 only
      },
      ...
    ]
  }
Positions are 64x64 display coordinates (format_version 2). game_knowledge is the GAME_KNOWLEDGE description of the
game file. Times are UTC.

Folder: <save_dir>/<game_id>/<session_id>/ with session.json, png/<frame_index>.png and play.mp4.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from gamesofts.config import CANVAS_SIZE, ACTION_ANIMATION
from gamesofts.utils import array_to_rgb


@dataclass
class ExportOptions:
    """Files written with session.json."""
    png: bool = False
    mp4: bool = False

    @staticmethod
    def from_dict(d: dict) -> "ExportOptions":
        return ExportOptions(
            png = bool(d.get("png", False)),
            mp4 = bool(d.get("mp4", False)),
        )


def _compact_game_knowledge(knowledge: dict | None) -> str:
    """game_knowledge as JSON text: one line per sprite definition and per sprite entry of a level, the other fields
    indented by 2."""
    if knowledge is None:
        return "null"

    ind1  = "    "
    ind2  = "      "
    ind3  = "        "
    ind4  = "          "
    close = "  "

    def _reindent(s: str, ind: str = ind1) -> str:
        """Indent every line after the first by ind."""
        return ("\n" + ind).join(s.split("\n"))

    lines = ["{"]
    items = list(knowledge.items())
    for ki, (k, v) in enumerate(items):
        comma   = "," if ki < len(items) - 1 else ""
        key_str = json.dumps(k, ensure_ascii=False)
        if k == "sprites" and isinstance(v, dict):
            lines.append(f'{ind1}{key_str}: {{')
            sprite_items = list(v.items())
            for si, (sk, sv) in enumerate(sprite_items):
                sc     = "," if si < len(sprite_items) - 1 else ""
                sk_str = json.dumps(sk, ensure_ascii=False)
                sv_str = json.dumps(sv, separators=(",", ":"), ensure_ascii=False)
                lines.append(f'{ind2}{sk_str}: {sv_str}{sc}')
            lines.append(f'{ind1}}}{comma}')
        elif k == "levels" and isinstance(v, list):
            lines.append(f'{ind1}{key_str}: [')
            for li, level in enumerate(v):
                lc = "," if li < len(v) - 1 else ""
                lines.append(f'{ind2}{{')
                level_items = list(level.items())
                for fki, (fk, fv) in enumerate(level_items):
                    fc     = "," if fki < len(level_items) - 1 else ""
                    fk_str = json.dumps(fk, ensure_ascii=False)
                    if fk == "sprites" and isinstance(fv, list):
                        lines.append(f'{ind3}{fk_str}: [')
                        for si, spr in enumerate(fv):
                            sc  = "," if si < len(fv) - 1 else ""
                            lines.append(f'{ind4}{json.dumps(spr, separators=(",", ":"), ensure_ascii=False)}{sc}')
                        lines.append(f'{ind3}]{fc}')
                    else:
                        fv_str = _reindent(json.dumps(fv, ensure_ascii=False, indent=2), ind3)
                        lines.append(f'{ind3}{fk_str}: {fv_str}{fc}')
                lines.append(f'{ind2}}}{lc}')
            lines.append(f'{ind1}]{comma}')
        else:
            v_str = _reindent(json.dumps(v, ensure_ascii=False, indent=2))
            lines.append(f'{ind1}{key_str}: {v_str}{comma}')
    lines.append(f'{close}}}')
    return "\n".join(lines)


class SessionRecorder:
    """Frames and metadata of one session.

    An action that returns N frames is recorded as N frames: the first with the action id, the others with
    ACTION_ANIMATION (-1).
    """

    def __init__(self, save_dir: str | Path, game_id: str) -> None:
        self.save_dir   = Path(save_dir)
        self.game_id    = game_id

        # session_id: <UTC timestamp>_<N>, N = 0 unless the folder exists
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        parent = self.save_dir / game_id
        parent.mkdir(parents=True, exist_ok=True)
        n = 0
        while (parent / f"{ts}_{n}").exists():
            n += 1
        self.session_id  = f"{ts}_{n}"
        self.session_dir = parent / self.session_id
        self.session_dir.mkdir(parents=True, exist_ok=False)

        self._frames:             list[dict]       = []
        self._all_frames:         list[np.ndarray] = []   # frames for the video
        self._global_frame_index: int              = 0
        self._action_index:       int              = 0
        self._start_time:         str              = datetime.now(timezone.utc).isoformat()
        self._final_state:        str | None       = None
        self._game_knowledge:     dict | None      = None

    def set_game_knowledge(self, knowledge: dict) -> None:
        """GAME_KNOWLEDGE of the game file, stored as "game_knowledge" in session.json."""
        self._game_knowledge = knowledge

    def push(
        self,
        frame_raw,
        action_id: int = 0,
        click_x: int | None = None,
        click_y: int | None = None,
        per_frame_sprite:    list[list[dict]] | None = None,
        per_frame_nonsprite: list[list[dict]] | None = None,
        per_frame_logs:      list[list[str]]  | None = None,
        per_frame_masks:     list[dict]        | None = None,
        per_frame_levels:    list[int]         | None = None,
        action_log:          list[str]         | None = None,
        reasoning:           object            | None = None,
    ) -> None:
        """Record the frames of one action (FrameDataRaw).

        Args:
            action_id           : 0 = RESET or initial frame, 1 to 7 = ACTION1 to ACTION7
            click_x, click_y    : grid coordinates of ACTION6 (0 to 63)
            per_frame_sprite    : sprite status of each frame
            per_frame_nonsprite : non-sprite status of each frame
            per_frame_logs      : event lines of each frame (action_log_frame)
            per_frame_masks     : label -> 64x64 uint8 mask, for each frame (stored as 4096 values in sprite_masks);
                                  the non-sprite masks are the bounding boxes of the non-sprite status
            per_frame_levels    : level index of each frame
            action_log          : event log of the action (first frame only)
            reasoning           : reasoning sent with the action (first frame only)
        """
        if frame_raw is None or not frame_raw.frame:
            return

        frames: list[np.ndarray] = frame_raw.frame
        state_name = frame_raw.state.name if frame_raw.state else None

        for i, frame_arr in enumerate(frames):
            action = action_id if i == 0 else ACTION_ANIMATION

            ns_this = (per_frame_nonsprite[i] if per_frame_nonsprite and i < len(per_frame_nonsprite) else [])

            sprite_masks: dict[str, list[int]] = {}
            if per_frame_masks and i < len(per_frame_masks):
                for label, arr in per_frame_masks[i].items():
                    sprite_masks[label] = arr.flatten().tolist()

            nonsprite_masks: dict[str, list[int]] = {}
            for ns in ns_this:
                arr = np.zeros((64, 64), dtype=np.uint8)
                x = int(ns.get("x", 0));  y = int(ns.get("y", 0))
                w = int(ns.get("width", 0)); h = int(ns.get("height", 0))
                y1, y2 = max(0, y), min(64, y + h)
                x1, x2 = max(0, x), min(64, x + w)
                if y2 > y1 and x2 > x1:
                    arr[y1:y2, x1:x2] = 1
                nonsprite_masks[ns.get("name", "unknown")] = arr.flatten().tolist()

            # level index of the frame (levels_completed of the action if not given)
            _frame_level = (
                per_frame_levels[i]
                if per_frame_levels is not None and i < len(per_frame_levels)
                else frame_raw.levels_completed
            )
            entry: dict = {
                "frame_index":      self._global_frame_index,
                "action_index":     self._action_index,
                "action":           action,
                "state":            state_name,
                "levels":           _frame_level,
                "action_log":       (action_log or []) if i == 0 else [],
                "action_log_frame": per_frame_logs[i] if per_frame_logs and i < len(per_frame_logs) else [],
                "reasoning":        reasoning if i == 0 else None,
                "sprite_status":    per_frame_sprite[i] if per_frame_sprite and i < len(per_frame_sprite) else [],
                "nonsprite_status": ns_this,
                "sprite_masks":     sprite_masks,
                "nonsprite_masks":  nonsprite_masks,
                "frame":            frame_arr.tolist(),
            }
            if click_x is not None and i == 0:
                entry["click_x"] = click_x
                entry["click_y"] = click_y

            self._frames.append(entry)
            self._global_frame_index += 1

        self._all_frames.extend(frames)
        self._action_index += 1
        self._final_state = state_name

    def flush(self, export_options: ExportOptions | dict, fps: int = 10) -> str:
        """Write session.json and the requested files; return the session folder."""
        if isinstance(export_options, dict):
            export_options = ExportOptions.from_dict(export_options)

        self.session_dir.mkdir(parents=True, exist_ok=True)
        self._write_json(end_time=datetime.now(timezone.utc).isoformat())

        if not self._all_frames:
            return str(self.session_dir)

        if export_options.png:
            self._export_png()

        if export_options.mp4:
            try:
                _save_mp4(self._all_frames, self.session_dir / "play.mp4", fps)
            except Exception as e:
                (self.session_dir / "mp4_error.txt").write_text(str(e))

        return str(self.session_dir)

    def delete(self) -> None:
        """Delete the session folder."""
        if self.session_dir.exists():
            shutil.rmtree(self.session_dir)

    def _write_json(self, end_time: str | None) -> None:
        """Write session.json: header fields indented by 2, game_knowledge, then one line per frame."""
        self.session_dir.mkdir(parents=True, exist_ok=True)

        meta_head: list[tuple[str, object]] = [
            ("game_id",        self.game_id),
            ("session_id",     self.session_id),
            ("format_version", 2),   # positions in 64x64 display coordinates
            ("start_time",     self._start_time),
            ("end_time",       end_time),
            ("total_frames",   self._global_frame_index),
            ("final_state",    self._final_state),
        ]

        path = self.session_dir / "session.json"
        with path.open("w", encoding="utf-8") as f:
            f.write("{\n")
            for k, v in meta_head:
                f.write(f'  "{k}": {json.dumps(v, ensure_ascii=False)},\n')
            f.write('  "game_knowledge": ')
            f.write(_compact_game_knowledge(self._game_knowledge))
            f.write(",\n")
            f.write('  "frames": [\n')
            n = len(self._frames)
            for i, entry in enumerate(self._frames):
                f.write("    ")
                f.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")))
                if i < n - 1:
                    f.write(",")
                f.write("\n")
            f.write("  ]\n")
            f.write("}\n")

    def _export_png(self) -> None:
        """png/<frame_index:05d>.png, scaled to CANVAS_SIZE x CANVAS_SIZE (nearest neighbour)."""
        out_dir = self.session_dir / "png"
        out_dir.mkdir(parents=True, exist_ok=True)

        for entry in self._frames:
            arr  = np.array(entry["frame"], dtype=np.int8)
            rgb  = array_to_rgb(arr)
            img  = Image.fromarray(rgb)
            img  = img.resize((CANVAS_SIZE, CANVAS_SIZE), Image.NEAREST)
            img.save(out_dir / f"{entry['frame_index']:05d}.png", format="PNG", optimize=False)


def _save_mp4(frames: list[np.ndarray], output_path: Path, fps: int) -> None:
    """play.mp4 with imageio-ffmpeg (H.264, CRF 18, yuv444p), frames scaled to CANVAS_SIZE (nearest neighbour)."""
    import imageio_ffmpeg

    output_path.parent.mkdir(parents=True, exist_ok=True)

    rgb_frames = [array_to_rgb(f) for f in frames]
    pil_frames = [
        np.array(Image.fromarray(f).resize((CANVAS_SIZE, CANVAS_SIZE), Image.NEAREST))
        for f in rgb_frames
    ]

    writer = imageio_ffmpeg.write_frames(
        str(output_path),
        size=(CANVAS_SIZE, CANVAS_SIZE),
        fps=fps,
        codec="libx264",
        quality=None,
        bitrate=None,
        macro_block_size=1,
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv444p",
        output_params=["-crf", "18", "-preset", "veryslow"],
    )
    writer.send(None)
    for f in pil_frames:
        writer.send(f.tobytes())
    writer.close()
