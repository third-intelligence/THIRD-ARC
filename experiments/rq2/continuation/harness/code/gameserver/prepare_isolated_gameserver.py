#!/usr/bin/env python3
"""Build a game-server tree for one worker, with its own recordings folder.

The server writes its recordings next to ``gamesofts/wrapper.py``. The worker tree therefore holds copies of
``server.py`` and ``gamesofts/wrapper.py`` (and ``gamesofts/__init__.py``), links to every other entry of the
game server, and its own ``recordings`` folder.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Iterable


COPIED_ROOT_FILES = ("server.py",)
COPIED_GAMESOFTS_FILES = ("__init__.py", "wrapper.py")
SKIPPED_ROOT_ENTRIES = frozenset({"recordings", "gamesofts", "__pycache__"})
SKIPPED_GAMESOFTS_ENTRIES = frozenset({*COPIED_GAMESOFTS_FILES, "__pycache__"})


class IsolationError(RuntimeError):
    """The isolated tree cannot be built without an ambiguous overwrite."""


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _link_entries(source: Path, target: Path, skipped: Iterable[str]) -> int:
    skipped_names = frozenset(skipped)
    linked = 0
    for child in sorted(source.iterdir(), key=lambda path: path.name):
        if child.name in skipped_names:
            continue
        destination = target / child.name
        if destination.is_symlink():
            if destination.resolve() != child.resolve():
                raise IsolationError(
                    f"existing symlink {destination} does not point to {child}"
                )
        elif destination.exists():
            raise IsolationError(f"will not replace existing path {destination}")
        else:
            destination.symlink_to(child.resolve(), target_is_directory=child.is_dir())
        linked += 1
    return linked


def _copy_file(source: Path, target: Path) -> None:
    if not source.is_file():
        raise IsolationError(f"required source file is unavailable: {source}")
    if target.is_symlink() or (target.exists() and not target.is_file()):
        raise IsolationError(f"will not replace non-file path {target}")
    temporary = target.with_name(target.name + ".isolation.tmp")
    shutil.copy2(source, temporary)
    os.replace(temporary, target)


def prepare_isolated_tree(source: Path, target: Path) -> dict[str, object]:
    source = source.expanduser().resolve()
    target = target.expanduser().absolute()
    if not (source / "server.py").is_file() or not (source / "gamesofts").is_dir():
        raise IsolationError(f"source is not a game server: {source}")
    if target == source or source in target.parents:
        raise IsolationError("isolated target must not be the source or inside it")

    target.mkdir(parents=True, exist_ok=True)
    gamesofts_target = target / "gamesofts"
    gamesofts_target.mkdir(exist_ok=True)
    recordings_target = target / "recordings"
    recordings_target.mkdir(exist_ok=True)
    if recordings_target.is_symlink():
        raise IsolationError(f"recordings path must be worker-local: {recordings_target}")

    root_links = _link_entries(source, target, SKIPPED_ROOT_ENTRIES | set(COPIED_ROOT_FILES))
    gamesofts_links = _link_entries(
        source / "gamesofts", gamesofts_target, SKIPPED_GAMESOFTS_ENTRIES
    )
    for name in COPIED_ROOT_FILES:
        _copy_file(source / name, target / name)
    for name in COPIED_GAMESOFTS_FILES:
        _copy_file(source / "gamesofts" / name, gamesofts_target / name)

    report: dict[str, object] = {
        "source": str(source),
        "target": str(target),
        "recordings_dir": str(recordings_target),
        "server_py_sha256": file_sha256(target / "server.py"),
        "wrapper_py_sha256": file_sha256(gamesofts_target / "wrapper.py"),
        "root_symlinks": root_links,
        "gamesofts_symlinks": gamesofts_links,
    }
    marker = target / ".isolation.json"
    temporary_marker = marker.with_suffix(".json.tmp")
    temporary_marker.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_marker, marker)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(prepare_isolated_tree(args.source, args.target), sort_keys=True))
        return 0
    except (OSError, IsolationError) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
