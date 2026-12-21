"""Use ACTION5 when no recognized Opus5 action is obtained."""
import copy,json,re
from types import SimpleNamespace
CAPS=(512,2000,8000,32000)
def recognized(text):
    try:return json.loads(text).get('action') in ('RESET',*[f'ACTION{i}' for i in range(1,7)])
    except Exception:return bool(re.search(r'"action"\s*:\s*"(RESET|ACTION[1-6])"',text or ''))
def action_completion(send,kwargs):
    """Use ACTION5 when no recognized action is obtained and continue all 15 actions."""
    if kwargs.get('model')!='anthropic/claude-opus-5' or 'response_format' not in kwargs:
        return send(**kwargs)
    if kwargs.get('max_tokens')!=512:raise ValueError('Opus5 action base limit must be 512')
    for cap in CAPS:
        request=copy.deepcopy(kwargs);request['max_tokens']=cap
        response=send(**request);choice=response.choices[0];message=choice.message
        if (getattr(message,'refusal',None)
            or getattr(choice,'finish_reason',None) in ('refusal','content_filter')
            or getattr(choice,'native_finish_reason',None) in ('refusal','content_filter')):
            break
        text=message.content or ''
        if not isinstance(text,str):raise ValueError('unexpected response content type')
        if recognized(text) or (cap==512 and text.strip()):return response
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=''),finish_reason='stop')],usage=getattr(response,'usage',None))
