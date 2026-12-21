#!/usr/bin/env python3
"""Judge input and output checks shared by pipeline/judging/score_rq1.py and experiments/rq2/judging/score_rq2.py (no API calls).

prepare_steps() builds the user message of each observation: the numbered GT lines and the Reasoning Log, and for
games with a codebook mapping (pipeline/judging/game_config.json) the evaluated mechanic of each GT line. validate() checks a
judge output: on mapped games with common/judge_common.validate_step (GLM) or against the JSON schema sent to Sol
(schema_for_step); on the other games with the game's validator in pipeline/judging/validators/.
"""
import copy
import hashlib
import importlib.util
import json
from functools import lru_cache
from pathlib import Path

HERE=Path(__file__).resolve().parent

def module_at(path):
    path=Path(path); spec=importlib.util.spec_from_file_location('rq1_'+hashlib.sha256(str(path).encode()).hexdigest()[:12],path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

COMMON=module_at(HERE/'common/judge_common.py')

@lru_cache(maxsize=32)
def mapping_at(path,variant):
    return COMMON.load_mapping(Path(path),variant)

@lru_cache(maxsize=32)
def game_validator(path):
    """validate(judgement, n_gt) of a validator file in pipeline/judging/validators/."""
    return module_at(path).validate

def prepare_steps(cell):
    if isinstance(cell,(str,Path)):cell=json.loads(Path(cell).read_text())
    preds=json.loads(Path(cell['predictions']).read_text())
    result=[]
    for p in preds:
        if p.get('step')==1 or p.get('judge_skip'):continue
        gt=p.get('actual_action_log')
        if not isinstance(gt,list):raise ValueError('actual_action_log missing')
        log=(p.get('raw_response') or p.get('predicted_action_log') or '')[:50000]
        if cell.get('mapping'):
            rows=mapping_at(cell['mapping'],cell['scope_variant'])
            expected,audit=COMMON.resolve_gt(gt,rows,cell['scope_variant'])
            text='\n'.join(f'[{i+1}] {x}' for i,x in enumerate(gt)) if gt else '(empty GT)'
            mapped=json.dumps(expected,ensure_ascii=False,separators=(',',':'))
            user=f'Original GT lines (numbered before filtering):\n{text}\n\nVerified evaluated mapping rows:\n{mapped}\n\nPlayer reasoning log:\n{log}'
        else:
            expected=[];audit=[]
            text='\n'.join(f'[{i+1}] {x}' for i,x in enumerate(gt)) if gt else '(no GT events this step)'
            user=f'GT events for this step (numbered 1..N):\n{text}\n\nPlayer reasoning log for this step:\n{log}'
        result.append({'pred':p,'user':user,'expected':expected,'audit':audit})
    return result

@lru_cache(maxsize=1)
def sol_template():
    return json.loads((HERE/'common/sol_schema_template.json').read_text())

@lru_cache(maxsize=1)
def sol_checker():
    return module_at(HERE/'common/sol_schema_check.py').check

def schema_for_step(cell,pred):
    """JSON schema of the Sol output for one observation of a mapped game (None for the other games)."""
    if isinstance(cell,(str,Path)):cell=json.loads(Path(cell).read_text())
    if not cell.get('mapping'):return None
    rows=mapping_at(cell['mapping'],cell['scope_variant'])
    expected,audit=COMMON.resolve_gt(pred['actual_action_log'],rows,cell['scope_variant'])
    schema=copy.deepcopy(sol_template());props=schema['properties']
    const={'step':pred['step'],'n_gt':len(pred['actual_action_log']),'n_mapped':len(expected),'gt':pred['actual_action_log'],'expected_mapping':expected,'mapping_audit':audit}
    for key,value in const.items():props[key]['const']=value
    event_template=copy.deepcopy(props['events']['prefixItems'][0]);events=[]
    for item in expected:
        event=copy.deepcopy(event_template)
        event['properties']['gt_event_id']['const']=item['gt_event_id']
        event['properties']['gimmick']['const']=item['category']
        events.append(event)
    props['events']['prefixItems']=events
    props['events']['minItems']=props['events']['maxItems']=len(events)
    return schema

def validate(cell,rec,pred,judge='glm'):
    """Errors of one judge output (empty list if valid)."""
    if isinstance(cell,(str,Path)):cell=json.loads(Path(cell).read_text())
    if not isinstance(rec,dict):return ['judgement not object']
    try:
        if cell.get('mapping'):
            if judge=='sol':return sol_checker()(rec,schema_for_step(cell,pred))
            rows=mapping_at(cell['mapping'],cell['scope_variant'])
            expected,_=COMMON.resolve_gt(pred['actual_action_log'],rows,cell['scope_variant'])
            return COMMON.validate_step(rec,expected,cell['declared'])
        return game_validator(cell['validator'])(rec,len(pred['actual_action_log']))
    except (ValueError,TypeError,KeyError,AttributeError):return ['invalid schema or mapping']
