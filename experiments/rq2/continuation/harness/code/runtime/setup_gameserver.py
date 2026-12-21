#!/usr/bin/env python3
"""Start (or, with --stop, stop) one local game-server worker on port RQ2_PORT_BASE + worker - 1.

RQ2_GAMESERVER_SOURCE is the game server (pipeline/env/gameserver, or the view of it that make_campaign.py builds for a
condition with game_server_files), with its Python environment in .venv. Each worker runs in its own folder under
RQ2_SERVER_ROOT (harness/code/gameserver/prepare_isolated_gameserver.py), so that its recordings are kept apart.
"""

import argparse, importlib.util, json, os, socket, subprocess, time
from pathlib import Path
from urllib.request import urlopen


def identity(pid, target, port):
    try:
        parts = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
        return (
            b'uvicorn' in parts
            and str(port).encode() in parts
            and Path(f'/proc/{pid}/cwd').resolve() == target.resolve()
        )
    except OSError:
        return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--worker', required=True, type=int)
    p.add_argument('--stop', action='store_true')
    a = p.parse_args()
    if a.worker < 1:
        raise ValueError('worker must be at least 1')
    target = Path(os.environ.get('RQ2_SERVER_ROOT', str(Path(__file__).resolve().parents[1] / 'servers'))) / (
        'w' + str(a.worker)
    )
    pidfile = target / 'server.pid'
    port = int(os.environ.get('RQ2_PORT_BASE', '8250')) + a.worker - 1
    if a.stop:
        if pidfile.exists():
            pid = int(pidfile.read_text())
            if identity(pid, target, port):
                os.kill(pid, 15)
        return
    if pidfile.exists():
        pid = int(pidfile.read_text())
        if identity(pid, target, port):
            print(json.dumps({'status': 'running', 'worker': a.worker, 'port': port}))
            return
    with socket.socket() as sock:
        if sock.connect_ex(('127.0.0.1', port)) == 0:
            raise RuntimeError(f'port {port} is used by another process')
    if not os.environ.get('RQ2_GAMESERVER_SOURCE'):
        raise SystemExit('RQ2_GAMESERVER_SOURCE must point to the game server (pipeline/env/gameserver)')
    source = Path(os.environ['RQ2_GAMESERVER_SOURCE']).expanduser().resolve()
    script = Path(__file__).resolve().parents[1] / 'gameserver/prepare_isolated_gameserver.py'
    spec = importlib.util.spec_from_file_location('isolated_gameserver', script)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.prepare_isolated_tree(source, target)
    python = source / '.venv/bin/python'
    if not python.exists():
        raise FileNotFoundError(f'{python} not found (Python environment of the game server)')
    with open(target / 'server.log', 'ab') as log, open(os.devnull, 'rb') as null:
        proc = subprocess.Popen(
            ['nohup', str(python), '-m', 'uvicorn', 'server:app', '--host', '127.0.0.1', '--port', str(port)],
            cwd=target,
            stdin=null,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'},
        )
    pidfile.write_text(str(proc.pid) + '\n')
    ready = False
    for attempt in range(50):
        if proc.poll() is not None:
            raise RuntimeError('game server exited; see server.log')
        try:
            with urlopen(f'http://127.0.0.1:{port}/api/healthcheck', timeout=1) as response:
                ready = response.status == 200
        except Exception:
            pass
        if ready:
            break
        time.sleep(0.1)
    print(json.dumps({'status': 'started' if ready else 'starting', 'worker': a.worker, 'port': port}))


if __name__ == '__main__':
    main()
