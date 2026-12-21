"""Local ARC-AGI-3 game server used for the RQ1 runs, the RQ2 continuations and the GT regeneration.

It serves the ARC-AGI-3 agent API for the instrumented games in gamesofts/modify/ and records every session:

  GET  /api/healthcheck                    -> "okay"
  GET  /api/games                          -> list of games (game_id, title, default_fps, tags)
  GET  /api/games/{game_id}                -> one game
  POST /api/scorecard/open                 -> {"card_id": ...}; each card has its own game instance and recording
  POST /api/scorecard/close                -> saves the recording of the card and releases it
  GET  /api/scorecard/{card_id}            -> empty scorecard (404 for an unknown card)
  GET  /api/scorecard/{card_id}/{game_id}  -> empty scorecard
  POST /api/cmd/RESET, /api/cmd/ACTION1 ... ACTION7
                                           -> one action; ACTION6 takes x and y (0 to 63)
  POST /recording/save                     -> writes the session record (session.json) of a card and returns its folder

Every /api/cmd/* request carries a card_id; a card that was not opened is created on its first command. The response
of an action has the fields of the ARC-AGI-3 frame data and `action_log`: the descriptions of the game's event lines
for the action (the full lines are in the session record). `frame_image_b64` and `state_value` are always null.

Recordings: recordings/agent/<run>/<game_id>/<session>/session.json, one run folder per card (agent.json holds the
card's metadata). A session is saved on /recording/save, when a level sequence is won, before the card switches to
another game, and on /api/scorecard/close (session.json, PNG frames and play.mp4 unless other export options are given).

Start: python server.py -p 8001 --host 127.0.0.1   (or: python -m uvicorn server:app --port 8001)
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, HTTPException, Response
from pydantic import BaseModel

from arcengine import GameAction

from gamesofts.wrapper import GameWrapper, RECORDINGS_DIR

# export options of the automatic saves (win, game switch, scorecard close)
AGENT_AUTO_SAVE_OPTIONS: dict[str, bool] = {"png": True, "mp4": True}

AGENT_RECORDINGS_DIR = RECORDINGS_DIR / "agent"

# card_id -> run information: card_id, agent_name, agent_meta, started_at, ended_at, run_dir
_AGENT_RUNS: dict[str, dict] = {}

# card_id -> GameWrapper of the card
_card_wrappers: dict[str, GameWrapper] = {}

app = FastAPI()
wrapper = GameWrapper()   # game list only


def _now() -> datetime:
    return datetime.now(timezone.utc)


# ------------------------------------------------------------------
# runs and cards
# ------------------------------------------------------------------

def _new_agent_run_dir() -> Path:
    """recordings/agent/<YYYYMMDD_HHMMSS>[_N]/ (UTC; _N added when the name exists)."""
    ts = _now().strftime("%Y%m%d_%H%M%S")
    run_dir = AGENT_RECORDINGS_DIR / ts
    counter = 1
    while run_dir.exists():
        run_dir = AGENT_RECORDINGS_DIR / f"{ts}_{counter}"
        counter += 1
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _write_agent_meta(info: dict) -> None:
    """Write run_dir/agent.json."""
    run_dir: Path = info["run_dir"]
    payload = {k: v for k, v in info.items() if k != "run_dir"}
    payload["run_dir"] = str(run_dir)
    try:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "agent.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    except Exception as e:
        print(f"[agent_meta] write failed: {e}", flush=True)


def _register_agent_run(card_id: str, agent_name: str | None, agent_meta: dict | None) -> Path:
    """Register the run of a card and return its folder (the existing one if the card is registered)."""
    if card_id in _AGENT_RUNS:
        return _AGENT_RUNS[card_id]["run_dir"]
    info = {
        "card_id":    card_id,
        "agent_name": agent_name or "unknown_agent",
        "agent_meta": agent_meta or {},
        "started_at": _now().isoformat(),
        "ended_at":   None,
        "run_dir":    _new_agent_run_dir(),
    }
    _AGENT_RUNS[card_id] = info
    _write_agent_meta(info)
    return info["run_dir"]


def _finalize_agent_run(card_id: str) -> None:
    """Record the end time of the run in agent.json."""
    info = _AGENT_RUNS.get(card_id)
    if info is None:
        return
    info["ended_at"] = _now().isoformat()
    _write_agent_meta(info)


def _wrapper_for_card(card_id: str) -> GameWrapper:
    w = _card_wrappers.get(card_id)
    if w is None:
        raise HTTPException(status_code=404, detail={"error": "card_not_found", "card_id": card_id})
    return w


def _create_wrapper_for_card(card_id: str) -> GameWrapper:
    w = _card_wrappers.get(card_id)
    if w is None:
        w = GameWrapper()
        _card_wrappers[card_id] = w
    return w


def _drop_wrapper_for_card(card_id: str, *, save: bool, export_options: dict | None = None) -> dict:
    """Close a card: save (or delete) its recording and release its game."""
    w = _card_wrappers.pop(card_id, None)
    if w is None:
        return {"ok": False, "error": "wrapper not found"}
    out: dict = {"ok": True, "saved": save}
    try:
        if save:
            if w._recorder is not None:
                try:
                    path = w.save_recording(export_options=export_options or AGENT_AUTO_SAVE_OPTIONS)
                    p = Path(path)
                    out["path"] = path
                    out["game_id"] = p.parent.name
                    out["session_id"] = p.name
                    out["run_id"] = Path(w.agent_run_dir).name
                except Exception as e:
                    print(f"[card close] save failed for {card_id[:8]}: {e}", flush=True)
                    out["ok"] = False
                    out["error"] = str(e)
        else:
            try:
                w.delete_recording()
            except Exception:
                pass
    finally:
        try:
            w.unload_game()
        except Exception:
            pass
    return out


def _ensure_agent_mode(card_id: str | None) -> None:
    """Register a card on its first command and record its sessions under its run folder."""
    if not card_id:
        return
    if card_id not in _AGENT_RUNS:
        _register_agent_run(card_id, "unknown_agent", {})
    w = _create_wrapper_for_card(card_id)
    w.set_agent_run_dir(_AGENT_RUNS[card_id]["run_dir"])


def _auto_save_agent_recording(card_id: str) -> None:
    """Save the current session of a card (best effort)."""
    w = _card_wrappers.get(card_id)
    if w is None or w.agent_run_dir is None or w._recorder is None:
        return
    try:
        w.save_recording(export_options=AGENT_AUTO_SAVE_OPTIONS)
    except RuntimeError:
        pass
    except Exception as e:
        print(f"[auto_save {card_id[:8]}] failed: {e}", flush=True)


# ------------------------------------------------------------------
# request bodies
# ------------------------------------------------------------------

class ExportOptionsModel(BaseModel):
    """Files written with session.json."""
    png: bool = False
    mp4: bool = False


class SaveRecordingRequest(BaseModel):
    card_id: str
    fps: int | None = None   # default: default_fps of the game
    export_options: ExportOptionsModel = ExportOptionsModel()


class CmdRequest(BaseModel):
    game_id: str
    guid: str | None = None
    card_id: str | None = None
    x: int | None = None
    y: int | None = None
    reasoning: Any | None = None


class ScorecardOpenRequest(BaseModel):
    tags: list[str] | None = None
    agent_name: str | None = None
    agent_meta: dict | None = None


class ScorecardCloseRequest(BaseModel):
    card_id: str
    save: bool = True
    export_options: ExportOptionsModel | None = None


# ------------------------------------------------------------------
# actions
# ------------------------------------------------------------------

def _strip_action_log_prefix(line: str) -> str:
    """Description part of a `[verb]:[target]:[params]:description` line (other lines unchanged)."""
    if not isinstance(line, str):
        return ""
    parts = line.split(":", 3)
    return parts[3] if len(parts) >= 4 else line


def _frame_to_response(frame, game_id: str, guid: str, action_id: int, action_data: dict, full_reset: bool,
                       reasoning: Any | None, action_log: list[str]) -> dict:
    """Frame data of an action in the format of the ARC-AGI-3 agent API, with the event descriptions."""
    return {
        "game_id":           game_id,
        "frame":             [arr.tolist() for arr in frame.frame],
        "state":             frame.state.name,
        "levels_completed":  frame.levels_completed,
        "win_levels":        frame.win_levels,
        "action_input": {
            "id":        action_id,
            "data":      action_data,
            "reasoning": reasoning,
        },
        "guid":              guid,
        "full_reset":        full_reset,
        "available_actions": frame.available_actions,
        "action_log":        list(action_log),
        "frame_image_b64":   None,
        "state_value":       None,
    }


def _ensure_loaded(card_id: str, game_id: str) -> None:
    """Load the game for the card; the session of another game is saved first."""
    w = _wrapper_for_card(card_id)
    if w.game_id != game_id:
        _auto_save_agent_recording(card_id)
        w.load_game(game_id)


def _exec_cmd(action_id: int, req: CmdRequest) -> dict:
    if not req.card_id:
        raise HTTPException(
            status_code=400,
            detail={"error": "VALIDATION_ERROR", "message": "card_id is required for /api/cmd/*"},
        )
    _ensure_agent_mode(req.card_id)
    w = _wrapper_for_card(req.card_id)

    full_reset = False
    if action_id == GameAction.RESET.value:
        # a new game is loaded (full reset); RESET of the loaded game resets the current level
        if w.game_id != req.game_id:
            _auto_save_agent_recording(req.card_id)
            w.load_game(req.game_id)
            full_reset = True
            frame = w.latest_frame
        else:
            frame = w.send_action(action_id, reasoning=req.reasoning)
        guid = req.guid or str(uuid.uuid4())
        action_data: dict = {}
    else:
        if not req.guid:
            raise HTTPException(
                status_code=400,
                detail={"error": "VALIDATION_ERROR", "message": "missing `guid` for any action other than RESET"},
            )
        _ensure_loaded(req.card_id, req.game_id)
        guid = req.guid
        action_data = {"x": int(req.x or 0), "y": int(req.y or 0)} if action_id == GameAction.ACTION6.value else {}
        frame = w.send_action(action_id, x=req.x, y=req.y, reasoning=req.reasoning)

    # the session is saved when the game is won
    try:
        if frame is not None and frame.state is not None and frame.state.name == "WIN":
            _auto_save_agent_recording(req.card_id)
    except Exception as e:
        print(f"[auto_save WIN] failed: {e}", flush=True)

    alog = [_strip_action_log_prefix(line) for line in (w._last_action_log or [])]
    return _frame_to_response(frame, game_id=req.game_id, guid=guid, action_id=action_id, action_data=action_data,
                              full_reset=full_reset, reasoning=req.reasoning, action_log=alog)


# ------------------------------------------------------------------
# endpoints
# ------------------------------------------------------------------

@app.get("/api/healthcheck")
def api_healthcheck() -> Response:
    return Response(content="okay", media_type="text/plain")


def _to_environment_info(g: dict) -> dict:
    return {
        "game_id":     g["game_id"],
        "title":       g.get("title"),
        "default_fps": g.get("default_fps", 5),
        "tags":        g.get("tags", []),
    }


@app.get("/api/games")
def api_games() -> list[dict]:
    return [_to_environment_info(g) for g in wrapper.list_games()]


@app.get("/api/games/{game_id}")
def api_game_info(game_id: str) -> dict:
    for g in wrapper.list_games():
        if g["game_id"] == game_id or g["game_id"].startswith(f"{game_id}-"):
            return _to_environment_info(g)
    raise HTTPException(status_code=404, detail={"error": "SERVER_ERROR", "message": f"game {game_id} not found"})


@app.post("/api/scorecard/open")
def api_scorecard_open(req: ScorecardOpenRequest = Body(default_factory=ScorecardOpenRequest)) -> dict:
    card_id = str(uuid.uuid4())
    w = _create_wrapper_for_card(card_id)
    w.set_agent_run_dir(_register_agent_run(card_id, req.agent_name, req.agent_meta))
    return {"card_id": card_id}


@app.post("/api/scorecard/close")
def api_scorecard_close(req: ScorecardCloseRequest) -> dict:
    if req.card_id in _AGENT_RUNS:
        _finalize_agent_run(req.card_id)
    opts = req.export_options.model_dump() if req.export_options is not None else None
    drop_result = _drop_wrapper_for_card(req.card_id, save=req.save, export_options=opts)
    _AGENT_RUNS.pop(req.card_id, None)
    return {"card_id": req.card_id, "scores": {}, **drop_result}


@app.get("/api/scorecard/{card_id}")
def api_scorecard_get(card_id: str) -> dict:
    if card_id not in _card_wrappers:
        raise HTTPException(status_code=404, detail={"error": "card_not_found"})
    return {"card_id": card_id, "scores": {}}


@app.get("/api/scorecard/{card_id}/{game_id}")
def api_scorecard_get_game(card_id: str, game_id: str) -> dict:
    return {"card_id": card_id, "game_id": game_id, "scores": {}}


@app.post("/api/cmd/RESET")
def api_cmd_reset(req: CmdRequest) -> dict:
    return _exec_cmd(GameAction.RESET.value, req)


@app.post("/api/cmd/ACTION1")
def api_cmd_action1(req: CmdRequest) -> dict:
    return _exec_cmd(GameAction.ACTION1.value, req)


@app.post("/api/cmd/ACTION2")
def api_cmd_action2(req: CmdRequest) -> dict:
    return _exec_cmd(GameAction.ACTION2.value, req)


@app.post("/api/cmd/ACTION3")
def api_cmd_action3(req: CmdRequest) -> dict:
    return _exec_cmd(GameAction.ACTION3.value, req)


@app.post("/api/cmd/ACTION4")
def api_cmd_action4(req: CmdRequest) -> dict:
    return _exec_cmd(GameAction.ACTION4.value, req)


@app.post("/api/cmd/ACTION5")
def api_cmd_action5(req: CmdRequest) -> dict:
    return _exec_cmd(GameAction.ACTION5.value, req)


@app.post("/api/cmd/ACTION6")
def api_cmd_action6(req: CmdRequest) -> dict:
    return _exec_cmd(GameAction.ACTION6.value, req)


@app.post("/api/cmd/ACTION7")
def api_cmd_action7(req: CmdRequest) -> dict:
    return _exec_cmd(GameAction.ACTION7.value, req)


@app.post("/recording/save")
def recording_save(req: SaveRecordingRequest):
    """Write the session record of a card; returns its folder."""
    w = _wrapper_for_card(req.card_id)
    try:
        path = w.save_recording(fps=req.fps, export_options=req.export_options.model_dump())
        p = Path(path)
        return {"ok": True, "path": path, "game_id": p.parent.name, "session_id": p.name}
    except RuntimeError as e:
        return {"error": str(e)}


if __name__ == "__main__":
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description="Local ARC-AGI-3 game server")
    parser.add_argument("-p", "--port", type=int, default=8000, help="port (default 8000)")
    parser.add_argument("--host", default="127.0.0.1", help="bind address (default 127.0.0.1)")
    args = parser.parse_args()
    print(f"[server] binding to {args.host}:{args.port}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port)
