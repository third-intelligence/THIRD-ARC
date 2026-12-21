"""Check a value against the subset of JSON Schema used for the Sol output (const, enum, type, required, properties,
additionalProperties, minItems/maxItems, prefixItems, items, minLength, allOf, if/then/else). Returns a list of errors."""
def check(x, s, path='$'):
    errors = []
    if 'const' in s and x != s['const']:
        errors.append(path + ':const')
    if 'enum' in s and x not in s['enum']:
        errors.append(path + ':enum')
    if 'type' in s:
        kinds = s['type'] if isinstance(s['type'], list) else [s['type']]
        fits = {'object': isinstance(x, dict), 'array': isinstance(x, list), 'string': isinstance(x, str), 'integer': isinstance(x, int) and (not isinstance(x, bool)), 'number': isinstance(x, (int, float)) and (not isinstance(x, bool)), 'boolean': isinstance(x, bool), 'null': x is None}
        if not any((fits.get(k, False) for k in kinds)):
            return errors + [path + ':type']
    if isinstance(x, dict):
        for k in s.get('required', []):
            if k not in x:
                errors.append(path + '.' + k + ':required')
        for k, v in x.items():
            if k in s.get('properties', {}):
                errors += check(v, s['properties'][k], path + '.' + k)
            elif s.get('additionalProperties') is False:
                errors.append(path + '.' + k + ':extra')
    if isinstance(x, list):
        if len(x) < s.get('minItems', 0) or len(x) > s.get('maxItems', float('inf')):
            errors.append(path + ':length')
        prefix = s.get('prefixItems', [])
        for i, v in enumerate(x):
            if i < len(prefix):
                errors += check(v, prefix[i], path + f'[{i}]')
            elif isinstance(s.get('items'), dict):
                errors += check(v, s['items'], path + f'[{i}]')
            elif s.get('items') is False:
                errors.append(path + f'[{i}]:extra')
    if isinstance(x, str) and len(x) < s.get('minLength', 0):
        errors.append(path + ':minLength')
    for ss in s.get('allOf', []):
        errors += check(x, ss, path)
    if 'if' in s:
        errors += check(x, s.get('then', {}) if not check(x, s['if'], path) else s.get('else', {}), path)
    return errors
