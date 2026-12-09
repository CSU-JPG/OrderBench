"""Normalized paper metrics with explicit coverage and denominator policies."""
from collections import defaultdict
from statistics import mean

from ..data import index_records, valid_permutation, validate_categories
from .source_ranking import calculate_lkf_scores


def score(truth, prediction):
    if not valid_permutation(truth):
        raise ValueError('Ground truth must be a permutation of integers 1..5')
    prediction = prediction if valid_permutation(prediction) else None
    result = calculate_lkf_scores(truth, prediction)
    result['accuracy'] = 100.0 if prediction == truth else 0.0
    # The original implementation calls position deviation F; the paper calls it P.
    result['normalized_P'] = result['normalized_F']
    return result


def summarize(rows):
    fields = ('accuracy', 'normalized_L', 'normalized_K', 'normalized_P', 'total_score')
    return dict(count=len(rows), valid_count=sum(x['is_valid'] for x in rows),
                **{k: round(mean(x[k] for x in rows), 4) if rows else None for k in fields})


def evaluate(truth_records, predictions):
    truths = index_records(truth_records)
    preds = index_records(predictions)
    unknown = set(preds) - set(truths)
    if unknown:
        raise ValueError('Prediction IDs absent from ground truth: ' + ', '.join(sorted(unknown)[:10]))
    rows, groups = [], defaultdict(list)
    for sid, item in truths.items():
        errors=validate_categories(item)
        if errors:
            raise ValueError(sid+': '+'; '.join(errors))
        pred = preds.get(sid, {})
        order = pred.get('answer_order') if pred.get('success', True) else None
        row = {'id': sid, 'type': item.get('type','unknown'), 'subtype': item.get('subtype','unknown'),
               'missing_prediction': sid not in preds, 'true_order': item['order'],
               'pred_order': order, **score(item['order'], order)}
        rows.append(row)
        groups[('type', row['type'])].append(row)
        groups[('subtype', row['type'] + '/' + row['subtype'])].append(row)
    return {'overall': summarize(rows),
            'legacy_valid_only': summarize([r for r in rows if r['is_valid']]),
            'by_type': {k[1]: summarize(v) for k,v in groups.items() if k[0]=='type'},
            'by_subtype': {k[1]: summarize(v) for k,v in groups.items() if k[0]=='subtype'},
            'per_sample': rows}
