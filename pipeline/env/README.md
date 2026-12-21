# env

Software environment and local game server of the experiments (Section 4.1, Appendices C and D). The code requires Python 3.12 and runs with Python 3.12.13.

Terms are defined in [experiments/FORMATS.md](../../experiments/FORMATS.md#terms).

## Files

- `requirements.txt` lists the packages for the judges, the RQ2 scorer and the aggregation scripts.
- `requirements-gameserver.txt` lists the exact package versions of the game server (`gameserver/.venv`).
- `gameserver/server.py` serves the 20 games through the ARC-AGI-3 agent API on a local port and saves a session record of each game under `gameserver/recordings/`. RQ1 runs, RQ2 continuations and the GT regeneration use it.
- `gameserver/gamesofts/modify/<game>/` contains the instrumented game file and `metadata.json` of each game ([source of the games](../gt/README.md#source-of-the-games)).
- `gameserver/variants/ka59.py` is the KA59 game file of revision d29c55b.
- `environment.json` records the Python version and, for each game-server revision, its files (`files`) and uses (`used_for`).

The agent harness has its own environment (`pipeline/harness/pyproject.toml`).

## Installing

To install the packages and the game-server environment, run:
```bash
pip install -r pipeline/env/requirements.txt
python3.12 -m venv pipeline/env/gameserver/.venv
pipeline/env/gameserver/.venv/bin/pip install -r pipeline/env/requirements-gameserver.txt
```

## What the agents see

The server's response to an action also carries `action_log`, the transition record of the action, which the agents never see. The RQ1 harness keeps only the frame data fields of the agent API. The RQ2 continuation code passes only the frames, the state and the number of completed levels.

## Game-server revisions

`gameserver/` is revision 4327c11, which the RQ2 continuations use. The RQ2 condition of Opus5 on KA59 uses the KA59 game file of revision d29c55b.

Replaying the actions of 395 of the 400 RQ1 runs on `gameserver/` returns their recorded frames. The five KA59 runs of Opus5 need a copy with `variants/ka59.py` as the KA59 game file. To make the copy and start it on port 8472, run:
```bash
mkdir -p work && cp -r pipeline/env/gameserver work/gameserver_ka59
cp pipeline/env/gameserver/variants/ka59.py work/gameserver_ka59/gamesofts/modify/ka59/ka59.py
(cd work/gameserver_ka59 && .venv/bin/python server.py -p 8472 --host 127.0.0.1) &
```

[`pipeline/gt/REGENERATE.md`](../gt/REGENERATE.md#checking-the-frames-on-the-game-server) compares the frames of the saved runs with a running server.
