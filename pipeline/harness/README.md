# harness

Agent harness and runner of the RQ1 runs (Sections 3.1 and 4.1, Appendix D). It builds on the official ARC-AGI-3 agent implementation (`main.py`, `agents/`; license in [`LICENSE`](LICENSE)).

Terms are defined in [experiments/FORMATS.md](../../experiments/FORMATS.md#terms).

## Agents

| Agent in `agents/templates/` | Models |
|---|---|
| `perception_official_text.py` | Opus5, Gemma4 31B |
| `perception_qwenmax_text.py` | Qwen3.8-Max |
| `perception_qwen27b_text.py` | Qwen3.8-27B |

Each agent subclasses the official `LLM` agent (`agents/templates/llm_agents.py`). It sends the frames of each observation as text grids, asks for a Reasoning Log and then for one action, and writes every model call to the ledger.

## Other files

- The 16 colors of Table 3 are `ARC_PALETTE` in `pipeline/env/gameserver/gamesofts/utils.py`.
- `configs/rq1_models.json` sets the model ID, output limits and generation settings of each model. All models share 50 actions per run, a request history of 10 messages and a context budget of 250k tokens.
- `agents/tracing.py` disables the AgentOps tracing.
- `pyproject.toml` and `uv.lock` define the environment.

## Running one RQ1 run

To run Opus5 on LS20 as original trial 2 against the [game server](../env/README.md) on port 8001, run:
```bash
(cd pipeline/harness && uv sync)
export OPENAI_API_KEY=<OpenRouter key>
(cd pipeline/harness && uv run python run_rq1.py --model opus5 --game ls20 --replicate 2 --port 8001 \
    --out ../../work/rq1_runs/ls20_opus5_plain_s2)
```
- `--model`: `opus5`, `qwen38max`, `qwen27b` or `gemma`. For `qwen27b` and `gemma`, set the self-hosted endpoint in `OPENAI_BASE_URL`.
- `--replicate`: the original trial (1 to 5), used only as a label.
- `--out`: receives `ledger.jsonl` and `recording.jsonl`.
- `--dry-run`: prints the settings without running.

`run_rq1.py` passes the API key and the game-server address (`SCHEME`, `HOST`, `PORT`) to the agent as environment variables, so no `.env` file is needed. `main.py` reads a `.env` file after these variables, and its values take precedence.

## Frames that exceed the context budget

When the estimated request exceeds 95% of the context budget, the agent replaces each frame message longer than 40,000 characters with a `[FRAME OMITTED: ...]` notice ([format](../../experiments/FORMATS.md#rq1-runs-logsrq1run_id)).
