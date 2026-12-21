#!/usr/bin/env python3
"""Regenerate the RQ1 ground truth (GT) of saved runs by replaying them on the game server of pipeline/env/gameserver.

For each run the script

  1. reads the run's call ledger and game recording (logs/rq1/<run_id>/),
  2. replays the recorded actions on a local game server with a GT builder from
     ``replay/``; the builder checks every replayed frame against the recorded
     frame by hash and reads the server's per-action event log,
  3. writes ``<out-dir>/<run_id>/gt.jsonl`` and, with ``--compare-dir``,
     compares it byte for byte with the released file.

Builders and row layouts (see REGENERATE.md):
  layout no_reason_code  replay/build_gt.py
  layout full            replay/build_gt_with_reason_codes.py
  layout basic           replay/build_gt_with_reason_codes.py, without the two transient fields

run_builders.csv gives the game-server revision, builder and row layout of each of the 400 RQ1 runs
(``--layout auto``, the default); a run that is not listed there uses layout no_reason_code and the revision of
its game.

Each run has one game-server revision (``expected_revision``). For each revision the
script copies the game server (``--gameserver``, default ``pipeline/env/gameserver``, revision
4327c11) to ``<out-dir>/gameserver_<revision>/``, puts the game files of the revision
from ``source/rev_<revision>/gamesofts/`` into the copy (for the five KA59 Opus5 runs
also ``source/rev_d02ecff/ka59_push_timing.patch``), starts the copy's ``server.py``
on 127.0.0.1, replays the runs of the revision and stops the server. The copies are
removed at the end unless ``--keep-sessions`` is given. ``--revision`` restricts the
runs to one revision; with ``--server-url``, a server that is already running is used
for the runs of ``--revision``. No model or judge API is called.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPLAY = HERE / "replay"
SOURCE = HERE / "source"
RUN_BUILDERS = HERE / "run_builders.csv"
DEFAULT_GAMESERVER = HERE.parent / "env" / "gameserver"
# game-server revision of each game for runs not listed in run_builders.csv
GAMES_42FF8FA = {"ar25", "cd82", "ft09", "lp85", "ls20", "m0r0", "tr87", "tu93", "vc33", "wa30"}
GAMES_D02ECFF = {"dc22", "ka59", "r11l", "re86", "s5i5", "sb26", "sc25", "sk48", "su15", "tn36"}
REVISION = {
    "42ff8fa": "42ff8fac7e657730d0196d6ca5615cb80b0aa1bc",
    "4327c11": "4327c113bd23b08dea864f9a702683f7c798ca56",
    "d02ecff": "d02ecff5c3270dd1198f1b6a6db4d47e6c2e0e2c",
}
PUSH_TIMING = "ka59_push_timing"
PUSH_TIMING_PATCH = SOURCE / "rev_d02ecff" / "ka59_push_timing.patch"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def open_text(path: Path):
    return gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else open(path, encoding="utf-8")


def read_jsonl(path: Path) -> list[dict]:
    with open_text(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def find_input(run_dir: Path, stem: str) -> Path:
    for name in (f"{stem}.jsonl", f"{stem}.jsonl.gz"):
        if (run_dir / name).is_file():
            return run_dir / name
    raise FileNotFoundError(f"{run_dir}/{stem}.jsonl[.gz] not found")


def select_run_rows(ledger: list[dict], recording: list[dict]) -> list[dict]:
    """Ledger rows of the recorded run; one action call per recorded frame after the reset."""
    frames = [r["data"] for r in recording if isinstance(r.get("data"), dict) and "frame" in r["data"]]
    guids = {f.get("guid") for f in frames if f.get("guid")}
    if len(guids) != 1:
        raise ValueError(f"recording does not identify a single run (guids={len(guids)})")
    guid = next(iter(guids))
    rows = [r for r in ledger if r.get("guid") == guid]
    if not rows:
        raise ValueError("ledger has no rows for the recorded run")
    n_actions = sum(1 for r in rows if r.get("call_kind") == "action")
    if n_actions + 1 != len(frames):
        raise ValueError(f"{n_actions} actions but {len(frames)} recorded frames")
    return rows


def read_run_builders(path: Path = RUN_BUILDERS) -> dict[str, dict]:
    """run_id -> {revision, builder, layout} from run_builders.csv."""
    with open(path, newline="", encoding="utf-8") as f:
        return {r["run_id"]: r for r in csv.DictReader(f)}


def expected_revision(game: str, layout: str, model: str = "") -> str:
    if game == "ka59" and model == "opus5":
        # the Opus5 runs were played on revision d29c55b; their GT uses d02ecff with the push timing of that revision
        return REVISION["d02ecff"] + "+" + PUSH_TIMING
    if game in GAMES_D02ECFF:
        return REVISION["d02ecff"]
    return REVISION["4327c11"] if layout == "basic" else REVISION["42ff8fa"]


def given_revision(text: str) -> str:
    """Revision given with --revision: a full or abbreviated (at least 7 characters) commit of the table,
    optionally followed by '+ka59_push_timing'."""
    commit, plus, suffix = text.strip().partition("+")
    commit = commit.lower()
    known = {v for v in REVISION.values() if len(commit) >= 7 and v.startswith(commit)}
    if len(known) != 1:
        raise ValueError(f"unknown revision {text!r} (known: {', '.join(sorted(REVISION))})")
    return known.pop() + (f"+{suffix}" if plus else "")


def revision_label(revision: str) -> str:
    commit, plus, suffix = revision.partition("+")
    return commit[:7] + (f"_{suffix}" if plus else "")


def apply_patch(patch: Path, root: Path) -> None:
    """Apply a unified diff to the files under root; every hunk must match exactly."""
    lines = patch.read_text(encoding="utf-8").splitlines(keepends=True)
    i = 0
    while i < len(lines):
        if not (lines[i].startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ ")):
            i += 1
            continue
        name = lines[i + 1][4:].split("\t")[0].strip()
        target = root / (name[2:] if name.startswith("b/") else name)
        src = target.read_text(encoding="utf-8").splitlines(keepends=True)
        out, pos = [], 0
        i += 2
        while i < len(lines) and lines[i].startswith("@@ "):
            m = re.match(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", lines[i])
            start, n_old, n_new = int(m.group(1)) - 1, int(m.group(2) or 1), int(m.group(4) or 1)
            if n_old == 0:
                start += 1
            i += 1
            old, new = [], []
            while len(old) < n_old or len(new) < n_new:
                line = lines[i]
                i += 1
                if line.startswith("\\"):
                    continue
                kind, text = (line[0], line[1:]) if line not in ("\n", "\r\n") else (" ", line)
                if kind in " -":
                    old.append(text)
                if kind in " +":
                    new.append(text)
            if src[start:start + len(old)] != old:
                raise ValueError(f"{patch.name} does not apply to {target} at line {start + 1}")
            out += src[pos:start] + new
            pos = start + len(old)
        target.write_text("".join(out + src[pos:]), encoding="utf-8")


def build_gameserver(base: Path, revision: str, dest: Path) -> Path:
    """Copy of the game server at base with the game files of the revision."""
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(base, dest, ignore=shutil.ignore_patterns(".venv", "recordings", "__pycache__", "variants"))
    commit, _, suffix = revision.partition("+")
    overlay = SOURCE / f"rev_{commit[:7]}" / "gamesofts"
    if overlay.is_dir():
        for f in sorted(p for p in overlay.rglob("*") if p.is_file()):
            target = dest / "gamesofts" / f.relative_to(overlay)
            if not target.is_file():
                raise FileNotFoundError(f"{target} (from {f}) is not a file of the game server")
            shutil.copyfile(f, target)
    if suffix == PUSH_TIMING:
        apply_patch(PUSH_TIMING_PATCH, dest)
    elif suffix:
        raise ValueError(f"unknown revision suffix {suffix!r}")
    return dest


def wait_ready(url: str, proc: subprocess.Popen | None = None, timeout: float = 120.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"game server exited with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=5):
                return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"game server not ready at {url}")


def start_server(gameserver: Path, python: str, port: int, log: Path) -> subprocess.Popen:
    f = open(log, "a")
    proc = subprocess.Popen([python, "server.py", "-p", str(port), "--host", "127.0.0.1"],
                            cwd=gameserver, stdout=f, stderr=subprocess.STDOUT, start_new_session=True,
                            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    try:
        wait_ready(f"http://127.0.0.1:{port}/api/healthcheck", proc)
    except Exception:
        stop_server(proc)
        raise
    return proc


def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def remove_session(session: Path, gameserver: Path) -> None:
    """Delete the replay session the builder saved under <gameserver>/recordings/agent/<card>/."""
    agent_dir = (gameserver / "recordings" / "agent").resolve()
    card_dir = session.resolve().parent.parent
    if card_dir.parent != agent_dir:
        return
    shutil.rmtree(session.resolve(), ignore_errors=True)
    if all(p.name == "agent.json" for p in card_dir.rglob("*") if p.is_file()):
        shutil.rmtree(card_dir, ignore_errors=True)


def plan(run_id: str, args, builders: dict[str, dict]) -> dict:
    game = run_id.split("_")[0]
    if game not in GAMES_42FF8FA | GAMES_D02ECFF:
        raise ValueError(f"unknown game {game}")
    ref = args.compare_dir / run_id / "gt.jsonl" if args.compare_dir else None
    listed = builders.get(run_id)
    layout = args.layout if args.layout != "auto" else (listed["layout"] if listed else "no_reason_code")
    if game in GAMES_D02ECFF and layout != "no_reason_code":
        raise ValueError("the games of revision d02ecff use layout no_reason_code")
    if listed and layout == listed["layout"]:
        builder, revision = REPLAY / listed["builder"], listed["revision"]
    else:
        builder = REPLAY / ("build_gt.py" if layout == "no_reason_code" else "build_gt_with_reason_codes.py")
        revision = expected_revision(game, layout, run_id.split("_")[1])
    return dict(run_id=run_id, game=game, layout=layout, builder=builder,
                ref=ref if ref and ref.is_file() else None, expected_revision=revision)


def regenerate_one(p: dict, args, tmp: Path, gameserver: Path | None) -> dict:
    run_id, game = p["run_id"], p["game"]
    run_dir = args.runs_dir / run_id
    recording_path = find_input(run_dir, "recording")
    rows = select_run_rows(read_jsonl(find_input(run_dir, "ledger")), read_jsonl(recording_path))
    work = tmp / run_id
    work.mkdir(parents=True, exist_ok=True)
    ledger_in, rec_in, raw_out = work / "ledger.jsonl", work / "recording.jsonl", work / "builder_out.jsonl"
    with open(ledger_in, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open_text(recording_path) as src, open(rec_in, "w", encoding="utf-8") as dst:
        shutil.copyfileobj(src, dst)
    proc = subprocess.run([sys.executable, str(p["builder"]), "--ledger", str(ledger_in),
                           "--recording", str(rec_in), "--port", str(args.port),
                           "--game-id", "+" + game, "--out", str(raw_out)],
                          capture_output=True, text=True)
    summary = {}
    for line in reversed(proc.stdout.splitlines()):
        try:
            summary = json.loads(line)
            break
        except ValueError:
            continue
    if summary.get("replay_session") and gameserver is not None and not args.keep_sessions:
        remove_session(Path(summary["replay_session"]), gameserver)
    if not raw_out.is_file():
        raise RuntimeError(f"builder wrote no output (rc={proc.returncode}): {proc.stderr[-500:]}")
    out = args.out_dir / run_id / "gt.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in read_jsonl(raw_out):
            if p["layout"] == "basic":
                r.pop("transient_verified", None)
                r.pop("transient_rule", None)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    shutil.rmtree(work, ignore_errors=True)
    result = dict(builder_rc=proc.returncode, frame_hash_match=summary.get("hash_match"),
                  identity_ok=summary.get("identity_ok"), sha256=sha256(out))
    if p["ref"]:
        result["reference_sha256"] = sha256(p["ref"])
        result["match"] = result["sha256"] == result["reference_sha256"]
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", type=Path, required=True,
                    help="folder with <run_id>/ledger.jsonl[.gz] and <run_id>/recording.jsonl[.gz]")
    ap.add_argument("--runs", nargs="+", required=True,
                    help="run ids (e.g. cd82_opus5_plain_s1), or 'all' for every run in run_builders.csv")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--compare-dir", type=Path, help="released GT as <run_id>/gt.jsonl (results/rq1/inputs)")
    ap.add_argument("--layout", choices=["auto", "full", "no_reason_code", "basic"], default="auto",
                    help="row layout; auto takes it from run_builders.csv")
    ap.add_argument("--gameserver", type=Path, default=DEFAULT_GAMESERVER,
                    help="game server (default: pipeline/env/gameserver); a copy of it is started for each revision")
    ap.add_argument("--server-python",
                    help="python with the game-server dependencies (default: <gameserver>/.venv/bin/python if it "
                         "exists, else this python)")
    ap.add_argument("--server-url", help="use a server already running on http://127.0.0.1:<port> (needs --revision)")
    ap.add_argument("--port", type=int, default=8461)
    ap.add_argument("--revision",
                    help="only the runs of this game-server revision (commit, optionally +ka59_push_timing)")
    ap.add_argument("--any-revision", action="store_true",
                    help="with --server-url: also run the runs of other revisions on that server")
    ap.add_argument("--keep-sessions", action="store_true",
                    help="keep the game-server copies and the replay sessions they save under recordings/")
    args = ap.parse_args()
    if args.server_url:
        args.port = int(args.server_url.rstrip("/").rsplit(":", 1)[1])
        if not args.revision:
            ap.error("--server-url needs --revision (the revision of the running server)")
    elif args.any_revision:
        ap.error("--any-revision needs --server-url")
    if not args.server_url and not (args.gameserver / "server.py").is_file():
        ap.error(f"{args.gameserver} has no server.py")
    args.gameserver = Path(os.path.abspath(args.gameserver))
    if not args.server_python:
        venv = args.gameserver / ".venv" / "bin" / "python"
        args.server_python = str(venv) if venv.exists() else sys.executable
    args.server_python = os.path.abspath(args.server_python)   # the server is started in a copy of the game server
    try:
        only = given_revision(args.revision) if args.revision else None
    except ValueError as e:
        ap.error(str(e))
    builders = read_run_builders()
    if args.runs == ["all"]:
        args.runs = sorted(builders)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    groups: dict[str, list[dict]] = {}
    results = []
    for run_id in args.runs:
        try:
            p = plan(run_id, args, builders)
        except Exception as e:
            results.append(dict(run_id=run_id, error=f"{type(e).__name__}: {e}"))
            continue
        if only and p["expected_revision"] != only and not args.any_revision:
            continue
        groups.setdefault(only if args.server_url else p["expected_revision"], []).append(p)

    for revision in sorted(groups):
        server, gameserver = None, None
        try:
            if not args.server_url:
                gameserver = build_gameserver(args.gameserver, revision,
                                              args.out_dir / f"gameserver_{revision_label(revision)}")
                server = start_server(gameserver, args.server_python, args.port, args.out_dir / "gameserver.log")
            with tempfile.TemporaryDirectory(prefix="gt_regen_") as tmp:
                for p in groups[revision]:
                    r = dict(run_id=p["run_id"], game=p["game"], gameserver_revision=revision,
                             expected_revision=p["expected_revision"], builder=p["builder"].name,
                             layout=p["layout"])
                    try:
                        r.update(regenerate_one(p, args, Path(tmp), gameserver))
                    except Exception as e:  # report and continue with the next run
                        r["error"] = f"{type(e).__name__}: {e}"
                    results.append(r)
                    print(json.dumps(r, ensure_ascii=False), flush=True)
        except Exception as e:  # the server of this revision could not be started
            for p in groups[revision]:
                if not any(r.get("run_id") == p["run_id"] for r in results):
                    results.append(dict(run_id=p["run_id"], game=p["game"], gameserver_revision=revision,
                                        expected_revision=p["expected_revision"], error=f"{type(e).__name__}: {e}"))
        finally:
            if server is not None:
                stop_server(server)
            if gameserver is not None and not args.keep_sessions:
                shutil.rmtree(gameserver, ignore_errors=True)

    cols = ["run_id", "game", "gameserver_revision", "expected_revision", "builder", "layout",
            "builder_rc", "frame_hash_match", "identity_ok", "sha256", "reference_sha256", "match", "error"]
    with open(args.out_dir / "regenerate_summary.tsv", "w", encoding="utf-8") as f:
        f.write("\t".join(cols) + "\n")
        for r in results:
            f.write("\t".join(str(r.get(c, "")) for c in cols) + "\n")
    compared = [r for r in results if "match" in r]
    total = dict(runs=len(results), compared=len(compared),
                 identical=sum(r["match"] is True for r in compared),
                 errors=sum("error" in r for r in results),
                 skipped_other_revision=len(args.runs) - len(results))
    print(json.dumps(total))
    return 0 if total["identical"] == total["compared"] and not total["errors"] else 1


if __name__ == "__main__":
    sys.exit(main())
