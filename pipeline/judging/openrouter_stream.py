"""Receive a chat completion as a stream and assemble it into one response."""


def completion(client, payload):
    """Send payload (which has stream=True) and return {'model', 'choices': [{'index', 'message', 'finish_reason'}]}."""
    body = dict(payload, stream=True)
    extra = {k: body.pop(k) for k in ('reasoning', 'provider') if k in body}
    message = {'role': 'assistant', 'content': ''}
    model = finish = None
    with client.chat.completions.create(**body, extra_body=extra) as stream:
        for chunk in stream:
            raw = chunk.model_dump()
            model = raw.get('model') or model
            for choice in raw.get('choices') or []:
                if choice.get('index', 0) != 0:
                    continue
                finish = choice.get('finish_reason') or finish
                content = (choice.get('delta') or {}).get('content')
                if isinstance(content, str):
                    message['content'] += content
    if finish is None:
        raise RuntimeError('stream ended without a finish reason')
    return {'model': model, 'choices': [{'index': 0, 'message': message, 'finish_reason': finish}]}
