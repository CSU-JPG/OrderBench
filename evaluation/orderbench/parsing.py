"""Strict response parsing; reasoning digits are not predictions."""
import json
import math
import re

from .data import valid_permutation
from .io import reject_constant


def parse_json_object(raw):
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError('Empty model response')
    text = re.sub(r'^```(?:json)?\s*|\s*```$', '', raw.strip(), flags=re.IGNORECASE)
    decoder = json.JSONDecoder(parse_constant=reject_constant)
    for start in [0] + [i for i,c in enumerate(text) if c == '{' and i != 0]:
        try:
            value, _ = decoder.raw_decode(text[start:])
            if isinstance(value, dict) and ('steps' in value or 'progress' in value):
                return value
        except json.JSONDecodeError:
            pass
    raise ValueError('No structured steps/progress JSON object found')


def parse_answer(raw, task):
    value = parse_json_object(raw)
    if 'think' in value and not isinstance(value['think'],str):
        raise ValueError('think must be a string when present')
    field = 'progress' if task == 'progress' else 'steps'
    mapping = value.get(field)
    keys = ['img'+str(i) for i in range(1,6)]
    if not isinstance(mapping, dict) or set(mapping) != set(keys):
        raise ValueError(field + ' must contain exactly img1..img5')
    values = [mapping[k] for k in keys]
    result = {'model_think': value.get('think', ''), 'model_'+field: mapping}
    if task == 'progress':
        if any(type(v) not in (int,float) or not math.isfinite(v) or not 0 <= v <= 100 for v in values):
            raise ValueError('Progress must be finite numeric percentages in [0,100]')
        result['progress_values'] = values
        result['progress_has_ties'] = len(set(values)) < len(values)
        # Original compute_answer_order uses Python's stable ascending sort.
        result['answer_order'] = sorted(range(1,6), key=lambda i: values[i-1])
    else:
        if not valid_permutation(values):
            raise ValueError('steps must be a permutation of integers 1..5')
        result['answer_order'] = values
    return result
