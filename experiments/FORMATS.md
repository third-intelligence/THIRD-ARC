# Terms, Identifiers and File Formats

This file defines the terms used in this repository. It also maps column names to the words of the paper and describes the files of `logs/` and `results/`.

All paths are relative to the repository root. `results/` has the folder layout of `experiments/`.

## Terms

### Runs and observations

| Term | Definition |
|---|---|
| RQ1 run | One attempt of up to 50 actions by one model at one game. Four models play each of the 20 games five times, which gives 400 runs. |
| Original trial | The number (1 to 5) of an RQ1 run among the five runs of one model at one game. The paper also calls an RQ1 run a replicate, as in "replicate s1". |
| Action | One command sent to the game server, named as in Table 4 (`ACTION1` to `ACTION7`, `RESET`). ACTION6 is a click with `x` and `y` coordinates from 0 to 63. |
| Frame | One 64 × 64 grid of integers from 0 to 15. One action can return several frames. |
| Observation | The frames shown to the agent after one action. Observations are numbered by `step`. |
| Reasoning Log | The free-form text that the agent writes for an observation before it chooses the next action. |
| Observation call, action call | The two model calls of each observation (`call_kind`). The observation call returns the Reasoning Log, and the action call returns the action. |
| Frame message | A message that carries the frames of one observation as text, each frame labeled `Grid k:` from `Grid 0:` on. |
| Agent harness | The code that sends observations to the model, reads its actions and records the run (`pipeline/harness/`). It builds on the official ARC-AGI-3 agent implementation. |
| Game server | The local ARC-AGI-3 server that runs the 20 games (`pipeline/env/gameserver/`). |
| Game-server revision | The commit of the game files that a run was played on. `revision` in `pipeline/gt/run_builders.csv` gives the game version used to regenerate GT for each RQ1 run (see [REGENERATE.md](../pipeline/gt/REGENERATE.md) for execution versions). `pipeline/env/gameserver/` holds revision 4327c11, and `pipeline/gt/source/rev_<revision>/` holds the instrumented game files of revisions 42ff8fa and d02ecff. |
| Context budget | The request size, in tokens, that the agent harness plans for: 250,000 tokens in RQ1 and up to 1M tokens in RQ2 (`context_budget_tokens` in `pipeline/harness/configs/rq1_models.json` for RQ1; `conditions()` in `experiments/rq2/continuation/harness/code/runtime/run_one.py` for RQ2). |
| Level attainment | The completion of a game level: the number of completed levels (`levels_completed`) rises after an action. |
| Ledger | The harness's record of every model call of a run, with the messages sent and the response (`ledger.jsonl`). |
| Recording | The harness's record of the game states of a run (`recording.jsonl`). The game server also saves its own record of each session under `recordings/` (server recording). |
| Entry point | A script that calls a model API: `pipeline/harness/run_rq1.py`, `pipeline/judging/score_rq1.py`, `experiments/rq2/continuation/campaign.py` and `experiments/rq2/judging/score_rq2.py`. |

### Ground truth

| Term | Definition |
|---|---|
| Ground truth (GT) | The reference record of the visible changes after each action. It is built from transition records and checked against the screens (Section 3.2). |
| Instrumented game file | A game file of the ARC-AGI-3 Public Demo Set with added code that writes a transition record for each action. These files are in `pipeline/gt/source/` and `pipeline/env/gameserver/`. |
| Transition record | The lines that the instrumented game files write for one action (`action_log`). The agent never sees them. |
| GT builder | A script that turns the transition records of a run into GT lines (`pipeline/gt/replay/`). |
| GT line | The text of one GT entry, in the form `[verb]:[target]:[details]:sentence`. |
| GT event | One GT line, that is, one visible change after an action, assigned to a game mechanic. |
| Game mechanic | A game-specific category of change, such as `player` or `budget_bar`. |
| Codebook | The list of game mechanics of a game, with the rules that tell the judges which entity and which change each mechanic covers. |
| Codebook mapping | A table that assigns each GT line of a game to a game mechanic. Ten games have one (`pipeline/gt/codebooks/mappings/`). |
| Evaluation scope | The 99 game–mechanic pairs that are scored (`experiments/rq1/scope/`, Appendix G.2). |

### Scoring

| Term | Definition |
|---|---|
| Judge | An LLM that compares a Reasoning Log with the GT events of its observation. GPT-5.6 Sol is the primary judge and GLM-5.2 the second judge. |
| Evaluation prompt | The system prompt of the judges for one game. It combines the common judging procedure, the game's rules and its codebook. Both judges use the same evaluation prompt. |
| Judge input | The file `predictions.json` of a run. It pairs the Reasoning Log of each observation with the GT lines of the frame shown. |
| Fully correct, misreported, unreported | A GT event is fully correct if the Reasoning Log reports it with the right entity and the right content, misreported if it reports it otherwise, and unreported if it does not mention it. |
| Claim | A change that a Reasoning Log asserts. The judge labels each claim linked, unsupported, out of scope or indeterminate. |
| Unsupported claim | A claim about a game mechanic that no GT event of the observation matches. |
| Unscored observation | An observation that is not judged, for a reason listed in `results/rq1/aggregate/outputs/unscored_observations.csv`. |
| Scoring manifest | A JSON file `{"cells": [...]}` that lists the runs to score, with the paths of each run's judge input and GT. `pipeline/judging/build_manifest.py` writes the manifest of the 400 runs. |
| Phase | A stage of the scoring scripts (`--phase`). `plan` lists the observations to score, `smoke` scores one observation per model as a first check, and `all` scores the rest. |

Claim aggregation classifies claims using reported-event evidence through `experiments/claim_linking.py` in RQ1 and RQ2: a claim is linked when its text matches the evidence of a reported GT event of the same observation and game mechanic. `build_records.py` produces the RQ1 claim table; `flatten_judgments.py` produces the RQ2 claim table.

### RQ2

| Term | Definition |
|---|---|
| Condition | One of the 40 RQ2 model–game pairs (20 games for each of Qwen3.8-Max and Opus5), with one source run, one observation and one target event. |
| Common rule | The rule of Section 4.3 that selects the target event of each condition from the RQ1 judgments. |
| Target event | The GT event that the common rule selects for a condition. |
| Source run | The RQ1 run that a condition resumes. |
| Checkpoint | The saved state and history of the source run at the observation of a condition (`experiments/rq2/continuation/checkpoints.csv`). |
| Continuation | A run that resumes from a checkpoint and plays 15 new actions. |
| Arm | The None (`none`), Target-only (`target_only`, Qwen3.8-Max only) and Target+Change (`target_change`) arms of a condition. In the paper, None is the baseline and Target+Change is the intervention. Each arm has 10 continuations. |
| Intervention message | An anonymized description identifying the target (Target-only) or identifying it and describing its change (Target+Change). The Target-only and Target+Change arms receive it once, in the request of the first resumed observation. |
| Replicate | In RQ2, the number of a continuation within its arm (`r01` to `r10`). In RQ1, the paper uses "replicate" for an original trial. |
| First resumed observation, first resumed report | The first observation of a continuation, at its checkpoint, and its Reasoning Log. Both judges score the first resumed report against the target event. |
| Attaining run | A continuation that attains a level: its number of completed levels rises above the value at resumption within the 15 actions. |
| Campaign | One set of continuations started together: the conditions to run, the number of continuations per arm and the game-server ports (`campaign.json`, written by `make_campaign.py`). |
| Exploratory comparison | A comparison of a None arm (`none`) and a one-time change message arm (`message`, displayed as Message) whose target was identified from the RQ1 scores, Reasoning Logs and screens instead of by the common rule (Appendices I.3 to I.9). |

## Column Names and the Words of the Paper

Some column names, keys and file names differ from the words of the paper. They are kept as they are, because the logs and the saved judgments use them.

| Column or key | Word of the paper |
|---|---|
| `gimmick`, `mechanic`, `declared_gimmicks`, `gimmicks_mentioned` | Game mechanic |
| `cue` | Intervention message |
| `seed`, `s<k>`, `trial<k>`, `original_trial`, `trial`, `source_seed`, `source_run` (an integer), `run_rq1.py --replicate` | Original trial |
| `step`, `obs<n>`, `observation` | Observation number |
| `replicate`, `r<NN>`, `repeat` (continuations) | Replicate of a continuation |
| `cell_id`, `cell`, `source_cell`, `source_run` (a run ID, as in `resume.json`) | Run ID of an RQ1 run |
| `plain`, `mode`, `elicitation` | The single RQ1 setup, in which the agent receives only the harness prompts and the game frames |
| `arm`, `condition` (in `steps.jsonl` of a continuation) | RQ2: `none` / `target_only` / `target_change`; exploratory comparisons: `none` / `message` |
| `case` | Condition ID |
| `source_run_id` (in `results/rq2/judgments/run_judgments.csv`) | Run ID of the continuation |
| `target_id` | Checkpoint ID |
| `scope` (in `results/exploratory/judgments/judged_observations.csv`) | Which Reasoning Logs of an exploratory comparison are judged: the first resumed report only (`immediate`), every Reasoning Log of the continuation (`continuation`) or the R11L target events at the first resumed report (`r11l_target`) |

## Identifiers

- An RQ1 run has the run ID `<game>_<model>_plain_s<k>`, for example `ls20_opus5_plain_s2`. `k` is the original trial. The model keys are `gemma` for Gemma4 31B, `qwen27b` for Qwen3.8-27B, `qwen38max` for Qwen3.8-Max and `opus5` for Opus5.
- An RQ2 continuation has the run ID `<game>_<model>_trial<k>_obs<n>_<arm>_r<NN>`. It resumes the RQ1 run `<game>_<model>_plain_s<k>` at observation `n`. `<arm>` is `none`, `target_only` (Qwen3.8-Max only) or `target_change`, and `NN` is the replicate.
- In the RQ2 tables (`results/rq2/`), the same continuation has the run key `<model>_<game>_<arm>_r<NN>`. `results/rq2/aggregate/inputs/rq2_runs.csv` lists both names.
- An exploratory comparison is named `<game>_<model>_trial<k>_obs<n>_<change>`, for example `vc33_opus5_trial1_obs22_white_region_shrinks`. `<change>` names the change that the intervention message describes, as in Figure 38 and Appendix I.9. The runs of a comparison are named `<comparison>_<arm>_r<NN>`, with `arm=none` or `arm=message`. Shared RQ2 runs retain their RQ2 identifiers and paths; `rq2_run_key` links to them.
- Some comparisons at one observation share a None arm, whose runs are named `<game>_<model>_trial<k>_obs<n>_none_r<NN>`. The three comparisons that share their continuations with RQ2 conditions use the RQ2 run IDs.
- In the logs, `guid` is the run ID and `step` is the observation number. `game_id` is the name of the game on the game server, for example `+ls20`. `model` is the API model ID of Table 12.

The RQ2 condition of Qwen3.8-Max on AR25 at original trial 2 and observation 2, and its None continuation `r01`, have these names.

| Form | Example | Used in |
|---|---|---|
| Condition ID (`case`) | `ar25_qwen38max_s2_step2` | `experiments/rq2/continuation/conditions.json`, `make_campaign.py --cases` |
| Run ID | `ar25_qwen38max_trial2_obs2_none_r01` | `logs/rq2/`, `guid` and `run_id` in the logs |
| Run key | `qwen38max_ar25_none_r01` | `results/rq2/` |
| Judgment files | `qwen38max/ar25/none/r01.{Sol,GLM}.json` | `results/rq2/judgments/raw/` |
| Checkpoint ID | `ar25_qwen38max_plain_s2__step2` | `target_id` in `steps.jsonl` |


## RQ1 runs (`logs/rq1/<run_id>/`)

The ledger `ledger.jsonl.gz` has one line per model call, with the messages sent and the response.

- `step`, `call_kind` (`observation` or `action`), `game_id`, `guid` and `model` identify the call.
- `actual_messages` holds the messages sent, and `n_messages` gives their number.
- `response_text` holds the response, or null when no text came back. `finish_reason` is the value that the API returned (`stop`, `length`, `content_filter` or `error`).
- `frame_msg_hashes` lists, in order, the SHA-1 of the text of each message sent that contains `Grid 0:`. `n_frame_msgs` gives their number.
- `prev_frame_present` is true when the messages sent hold at least two frame messages. `prev_frame_changed` is true when the last two of them differ.
- `overflow_flag` is true when the prompt token count that the API reported exceeds 90% of the context budget.

The recording `recording.jsonl.gz` is the harness's record of the run's game states. Each line holds one object under `data`.

- The first line holds the frame data that the game server returned after the reset.
- Each action then adds three lines. The first two have the field `assistant` and hold the recorded texts of the observation call and the action call. The first text is empty when the response had no text, and the second is always empty. The third line holds the frame data that the game server returned after the action.
- When present, the last prompt line holds the prompt texts and tool definitions that the agent class builds for the last frames (`llm_user_prompt`, `llm_tool_resp_prompt`, `llm_tools`); the messages sent are in the ledger's `actual_messages`. A line with an empty object may follow it.
- Frame data has the fields `frame`, `state`, `levels_completed`, `win_levels`, `available_actions`, `game_id`, `guid`, `full_reset` and `action_input`. `action_input` is always `{"id": 0, "data": {}}` in these records.

When the estimated size of a request exceeds 95% of the context budget, the harness sends this notice in place of each frame message longer than 40,000 characters.

```
[FRAME OMITTED: a N-grid frame exceeded the context budget and was not sent; this step is not measurable in the text arm. frame_text_sha1=<hex>]
```

`N` is the number of frames in the message, and `<hex>` is the first 16 hex digits of the SHA-1 of the frame message text. "Text arm" in the notice means the text form of the frame input, which all runs use.

The harness reads the action of each observation from the response of its action call. If the response is empty or names no action, the harness sends ACTION5. If the response is not valid JSON, the harness reads the action name from the text, together with the `x` and `y` of ACTION6. A missing coordinate becomes 0, and coordinates are limited to 0 to 63. In the history of later requests, an empty action response appears as `{"action": "ACTION5"}`. The continuations follow the same rules.

Three files describe these runs.

- `results/rq1/aggregate/outputs/unscored_observations.csv` lists the unscored observations. It has one row, with `run`, `step` and `reason`, for each observation of a ledger that is not judged. The reason codes are `first_observation`, `frame_not_presented`, `previous_frame_not_presented`, `not_aligned`, `overflow`, `unmatched_gt`, `request_check` and `empty_reasoning_log`, and `experiments/rq1/aggregate/list_unscored.py` defines them.
- `results/rq1/inputs/excluded_observations.csv` lists the observations that the input checks leave out of the judge input. Its columns are `run`, `step` and `reason`, which is `unmatched_gt` or `request_check`.
- `pipeline/gt/run_builders.csv` gives, for each `run_id`, the game-server `revision`, the GT `builder` and the row `layout` of the run's GT (see `pipeline/gt/REGENERATE.md`).

## Continuations (`logs/rq2/<run_id>/run.tar.gz`, `logs/exploratory/<run_id>/run.tar.gz`)

Up to the checkpoint, a continuation shares its history with the source run, whose logs are in `logs/rq1/<source_run>/`. [Three AR25 comparisons](#ar25-opus5-continuations-at-observation-15) use another layout.

| Member | Contents |
|---|---|
| `resume.json` | The source run (`source_run`), the observation of the checkpoint (`source_step`), the arm, the replicate and the number of actions. It also gives the intervention message as sent (`intervention_message`, null in the None arm) and where the request carries it (`inserted`). |
| `steps.jsonl` | One line per action, with the fields listed below |
| `responses.jsonl` | The model responses after resumption, one per model call in call order, with `step`, `call_kind` and `text`. `text` is empty when the response was empty. |

Each line of `steps.jsonl` has these fields.

- `step` is the observation number, `report` is the Reasoning Log, and `action` is the action sent to the game server.
- `observation` and `after` hold the game server's response before and after the action. Their fields are those of the frame data in the RQ1 recording. Here `action_input` holds the action that produced the frames, with `x` and `y` in `data` for ACTION6.
- The agent receives the frames, state and completed levels of `observation`.
- `injected` is true at the observation that received the intervention message. `frame_omitted` is true when the request carried the `[FRAME OMITTED: ...]` notice in place of the frames of the observation.
- `target_id` is the checkpoint ID `<source_run>__step<source_step>`. `run_id` is the run ID and equals `guid`, and `condition` is the arm.

The GT used to score the RQ1 runs and the first resumed observations is in `results/rq1/inputs/<run_id>/gt.jsonl`. The column `gt_events_json` of `results/rq2/judgments/first_resumed_reports.csv` also gives the GT events of each first resumed report.

The agent harness in `experiments/rq2/continuation/harness/` assembles each model request of a continuation from the RQ1 history up to `source_step`, followed by the observations, responses and actions of the continuation. The intervention message is added once, to the observation request at `source_step`.

For Opus5, when no recognized action is obtained, ACTION5 is used and the continuation proceeds through all 15 actions.

### AR25 Opus5 continuations at observation 15

The comparisons `ar25_opus5_trial1_obs15_band_change`, `ar25_opus5_trial3_obs15_band_change` and `ar25_opus5_trial3_obs15_piece_movement`, rows 5 to 7 of Figure 38, use the layout below. Each archive holds `resume.json` and `run.jsonl`. The first request of these continuations holds a short history, which `restart_context` in `resume.json` describes.

`run.jsonl` holds four kinds of records.

- `run_meta` gives the run settings. `cell` is the source run, `repeat` is the replicate, and `injection.mode` is `one_latest_observation_prompt` in the `message` arm and `none` in the None arm.
- `prefix_audit` records the check that the replayed actions of the source run reproduce its frames.
- Each action has one `window_step` record. It holds the observation request with the frames (`presented_prompt`), the observation and action responses, the action, and the levels and state before and after the action. Its `slot_index`, also in its `action`, is the position of the action among the 15 actions of the continuation (0 to 14).
- `run_summary` summarizes the run.

In the `message` arm, the message of `resume.json` is placed as `inserted` describes and is not part of `presented_prompt`.

## Exploratory judgments (`results/exploratory/judging/`)

`results/exploratory/judgments/judged_observations.csv` lists the judged observations. For the comparisons of Figure 38 and for R11L, the judges score the first resumed report of each run. For the LS20 and AR25 comparisons of Table 62, they score every Reasoning Log of the 15-action continuation that is not empty. An empty Reasoning Log at the first resumed observation is judged too, with every GT event counted as unreported.

The GT of these continuations is in `results/exploratory/continuation_gt/`, and [`experiments/exploratory/README.md`](exploratory/README.md#gt-of-the-continuations) explains how it is built.

Each comparison and arm has a folder `results/exploratory/judging/<comparison>/<arm>/`. Each judge archive in it holds one folder `<run>/step<NNN>/` per run and observation, with the judgment `result.json`.

- `sol.tar.gz` holds the judgments of GPT-5.6 Sol (primary judge), and `glm.tar.gz` those of GLM-5.2 (second judge). In `result.json`, `judgement` holds the judge output (`events`, `claims`, `generic_report`, `gimmicks_mentioned` and `reasoning`). The constants that the Sol schema repeats are not written (`step`, `n_gt`, `n_mapped`, `gt`, `expected_mapping`, `mapping_audit`).
- For R11L, `scores.tar.gz` holds the judgments of both judges under `judges/<judge>/<run>/step<NNN>/`. The judgments of the shared R11L None runs are under `r11l_opus5_trial1_obs29/none/`.

A None arm shared by two comparisons is stored once. The None arm of `ar25_opus5_trial3_obs15_band_change` is under `ar25_opus5_trial3_obs15_piece_movement/none/`. For runs shared with the RQ2 conditions, the RQ2 judgments in `results/rq2/judgments/raw/` cover the observations that these folders do not hold.

## Mechanic descriptions and examples (`experiments/rq1/`, `results/rq1/examples/`)

| File | One row per | Columns |
|---|---|---|
| `experiments/rq1/aggregate/mechanic_descriptions.csv` | Game mechanic of the illustrated guide (Appendix E.8) | `game`, `mechanic` (game mechanic), `run_id`, `before_action_idx` and `before_frame`, `after_action_idx` and `after_frame` (the `action_idx` of the GT row and the frame of that observation, -1 for the last frame, shown before and after the change), `crop_row`, `crop_col`, `crop_height`, `crop_width` (the region shown), `observed_change` (the description that `assign_change_types.py` reads) |
| `results/rq1/examples/table5_denied_changes.csv` | Observation of Table 5 (Appendix B.3) | `game`, `run_id`, `model` (model key), `trial` (original trial), `observation`, `representative` (1 for the example shown in Table 5), `entity_change` (the change of the example) |
| `results/rq1/examples/figure2_examples.csv` | Example of Figure 2 and Table 49 | `row`, `category` and `category_label` (the category of Figure 2), `run_id`, `observation`, `mechanic` (game mechanic), `gt_caption` (the GT shown), `report_sentence` (the text shown when the Reasoning Log has no sentence on the game mechanic), `excerpt` and `highlight` (the part of the Reasoning Log shown) |

## RQ2 run list (`results/rq2/aggregate/inputs/rq2_runs.csv`)

The file has one row per RQ2 continuation, with `run_id` (run ID), `run_key` (run key in `results/rq2/`), `model`, `game`, `arm`, `replicate` and `path` (the run archive in `logs/rq2/`).

## RQ2 aggregate outputs (`results/rq2/aggregate/out/`)

`table56_qwen38max.csv` and `table57_opus5.csv` store None → Target+Change; `qwen38max_three_conditions.csv` stores None / Target-only / Target+Change in each outcome cell. `qwen38max_pairwise_inference.json` contains the nine pairwise tests; `qwen38max_points_target_{only,change}.csv` contains the Qwen3.8-Max comparison points.

- `attainment_baseline_error_points.csv`
- `attainment_by_selection_error.csv`
- `nontarget_changes_after_message.csv`
