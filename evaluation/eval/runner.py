"""Experiment execution with explicit failures, atomic checkpoints and resume guards."""
import hashlib
import json
import math
from pathlib import Path

from .backends import make_backend
from .data import load_records, index_records, validate_record, resolve_image
from .io import read_json, save_json, content_digest, file_digest
from .messages import build_messages, load_prompt, verify_prompts
from .parsing import parse_answer


def image_digest(records, image_root):
    paths=sorted({p for item in records for p in item['shuffled_images']+item.get('block_images',[])})
    hashes=[]
    for relative in paths:
        hashes.append((relative,file_digest(resolve_image(image_root,relative))))
    return content_digest(hashes)


def checkpoint_digest(row):
    return content_digest({k:v for k,v in row.items() if k!='record_sha256'})


def validate_checkpoint(row, item, args):
    if type(row.get('success')) is not bool or row.get('record_sha256')!=checkpoint_digest(row):
        raise ValueError('Checkpoint record is incomplete or was modified: '+item['id'])
    expected=dict(item,task=args.task,profile=args.profile,backend=args.backend,model=args.model)
    if any(k not in row or content_digest(row[k])!=content_digest(v) for k,v in expected.items()):
        raise ValueError('Checkpoint record metadata differs from its input: '+item['id'])
    if row['success']:
        try:
            parsed=parse_answer(row.get('model_answer'),args.task)
            if any(k not in row or content_digest(row[k])!=content_digest(v) for k,v in parsed.items()):
                raise ValueError('Parsed fields differ')
        except ValueError:
            raise ValueError('Checkpoint success record lacks a valid answer: '+item['id'])
    elif not isinstance(row.get('error'),str) or not isinstance(row.get('error_type'),str):
        raise ValueError('Checkpoint failure record lacks error metadata: '+item['id'])


def fingerprint(args, records):
    public = {k: getattr(args,k) for k in ('task','profile','backend','model','base_url','max_new_tokens',
                                         'device_map','dtype','attention_implementation','limit')}
    public['image_root'] = str(Path(args.image_root).resolve())
    public['decoding']=getattr(args,'decoding','greedy')
    if args.backend == 'custom':
        if not getattr(args,'local_adapter',None):
            raise ValueError('Provide --local-adapter for the custom backend')
        public['adapter_sha256'] = file_digest(args.local_adapter)
    public['dataset_sha256'] = hashlib.sha256(Path(args.input).read_bytes()).hexdigest()
    public['images_sha256'] = image_digest(records,args.image_root)
    public['prompt_sha256'] = hashlib.sha256(json.dumps(load_prompt(args.profile,args.task),
                                                       sort_keys=True).encode()).hexdigest()
    if args.backend == 'replay':
        if not args.replay_file:
            raise ValueError('--replay-file is required')
        public['replay_sha256'] = hashlib.sha256(Path(args.replay_file).read_bytes()).hexdigest()
    # Record only an endpoint digest. Credentials embedded in an endpoint are never written.
    import os
    endpoint = public.pop('base_url') or os.environ.get('OPENAI_BASE_URL','')
    public['endpoint_sha256'] = hashlib.sha256(endpoint.encode()).hexdigest()
    return public


def run(args):
    if args.limit is not None and args.limit < 1:
        raise ValueError('--limit must be positive')
    if not math.isfinite(args.timeout) or args.timeout <= 0 or args.retries < 0 or args.max_new_tokens < 1:
        raise ValueError('Invalid timeout/retries/token limit')
    if args.retry_failed and not args.resume:
        raise ValueError('--retry-failed requires --resume')
    verify_prompts()
    records = load_records(args.input)
    if args.limit:
        records = records[:args.limit]
    errors = []
    for item in records:
        issues = validate_record(item, args.image_root, args.task)
        if issues:
            errors.append(item['id'] + ': ' + '; '.join(issues))
    if errors:
        raise ValueError('Dataset validation failed; run validate for the complete report.\n' + '\n'.join(errors[:10]))
    config = fingerprint(args,records)
    if args.dry_run:
        return {'dry_run': True, 'total': len(records), 'config': config,
                'first_sample_messages': build_messages(records[0],args.task,args.profile,args.image_root)}
    output = Path(args.output)
    meta_path = output.with_suffix(output.suffix + '.meta.json')
    previous = {}
    if output.exists() or meta_path.exists():
        if not args.resume:
            raise FileExistsError('Output already exists. Choose a new --output or explicitly use --resume')
        if not meta_path.exists() or read_json(meta_path).get('config') != config:
            raise ValueError('Resume configuration differs from this experiment')
        if output.exists():
            previous = index_records(load_records(output,allow_empty=True))
        if set(previous) - {x['id'] for x in records}:
            raise ValueError('Checkpoint contains unknown sample IDs')
        for item in records:
            if item['id'] in previous:
                validate_checkpoint(previous[item['id']],item,args)
    elif args.resume:
        raise ValueError('No checkpoint to resume')
    pending = [x for x in records if x['id'] not in previous or (args.retry_failed and not previous[x['id']].get('success'))]
    backend = make_backend(args) if pending else None
    save_json(meta_path, {'config':config, 'status':'running'})
    for index,item in enumerate(pending,1):
        row = dict(item, task=args.task, profile=args.profile, backend=args.backend, model=args.model)
        phase = 'inference'
        try:
            messages = build_messages(item,args.task,args.profile,args.image_root)
            row['model_answer'] = backend.generate(messages,item['id'])
            phase = 'parse'
            row.update(parse_answer(row['model_answer'],args.task))
            row['success'] = True
        except Exception as exc:
            # Provider exception text can contain credentials or private URLs.
            row.update(success=False, error_type=type(exc).__name__)
            row['error'] = str(exc) if phase == 'parse' and isinstance(exc,ValueError) else 'Inference failed; inspect provider status and configuration'
            if type(getattr(exc,'status_code',None)) is int:
                row['http_status'] = exc.status_code
        row['record_sha256']=checkpoint_digest(row)
        previous[item['id']] = row
        save_json(output, [previous[x['id']] for x in records if x['id'] in previous])
        print('[{}/{}] {} {}'.format(index,len(pending),item['id'],'ok' if row['success'] else 'failed'))
    final = [previous[x['id']] for x in records]
    report = {'total':len(final), 'successful':sum(x.get('success',False) for x in final)}
    report['failed'] = report['total']-report['successful']
    save_json(meta_path, {'config':config, 'status':'finished', **report})
    return report
