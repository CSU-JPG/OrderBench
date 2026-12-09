"""Direct four-frame Emu generation, adapted from the authors' infer_task3.py.

Copyright 2025 BAAI. and/or its affiliates.
SPDX-License-Identifier: Apache-2.0
Release adaptations: portable configuration, strict inputs, atomic outputs and resume.
"""
import copy
import hashlib
import os
from pathlib import Path
import random
import tempfile

from .data import load_records, index_records, resolve_image
from .io import read_json, save_json, content_digest, file_digest
from .messages import verify_prompts
from task3.protocol import build_source_prompts, load_config, prepare_job
from .runner import checkpoint_digest


def add_parser(subs):
    p=subs.add_parser('generate',help='Predict the fifth image from four chronological frames and the event description')
    p.add_argument('--input',required=True); p.add_argument('--image-root',required=True)
    p.add_argument('--output',required=True); p.add_argument('--generated-root',required=True)
    p.add_argument('--domain',choices=('daily','robot'),required=True)
    p.add_argument('--backend',choices=('emu','custom','api','replay'),default='emu')
    p.add_argument('--local-adapter',help='Python file implementing the custom local generation adapter')
    p.add_argument('--emu-repo'); p.add_argument('--model'); p.add_argument('--vision-tokenizer')
    p.add_argument('--text-tokenizer'); p.add_argument('--device-map',default='auto')
    p.add_argument('--vq-device', default='cuda', help='Device for the Emu vision tokenizer')
    p.add_argument('--replay-file'); p.add_argument('--replay-root')
    p.add_argument('--num-workers',type=int,default=1); p.add_argument('--worker-id',type=int,default=0)
    p.add_argument('--limit',type=int); p.add_argument('--seed',type=int)
    p.add_argument('--seed-mode',choices=('source','per-sample'),default='source')
    p.add_argument('--no-proto',action='store_true')
    p.add_argument('--resume',action='store_true'); p.add_argument('--retry-failed',action='store_true')
    p.add_argument('--dry-run',action='store_true')
    from task3.api_generation import add_api_arguments
    add_api_arguments(p)


def make_backend(args,asset):
    if args.backend == 'custom':
        from .local_adapter import load_adapter
        return load_adapter(args)
    if args.backend == 'api':
        from task3.api_generation import TwoStageAPI
        return TwoStageAPI(args)
    if args.backend=='replay':
        from PIL import Image
        answers=index_records(load_records(args.replay_file))
        class Replay:
            def generate(self,job):
                answer=answers.get(job['id'],{})
                if answer.get('success') is False:raise ValueError('Recorded generation failed')
                with Image.open(resolve_image(args.replay_root,answer.get('generated_image'))) as im:
                    return {'image':im.convert('RGB'),'image_count':1}
        return Replay()
    from .emu import EmuBackend
    return EmuBackend(args,asset)


def output_valid(row,root):
    from PIL import Image
    try:
        p=resolve_image(root,row['generated_image'])
        if file_digest(p)!=row['image_sha256']:return False
        with Image.open(p) as im:im.verify()
        if row.get('proto'):
            if file_digest(resolve_image(root,row['proto']))!=row['proto_sha256']:return False
        return True
    except (KeyError,ValueError,OSError):return False


def atomic_artifact(path,writer):
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=path.name+'.',suffix='.tmp',dir=str(path.parent));os.close(fd)
    try:
        writer(tmp)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


def run_generation(args):
    if args.num_workers<1 or not 0<=args.worker_id<args.num_workers:
        raise ValueError('Require num-workers > 0 and 0 <= worker-id < num-workers')
    if args.limit is not None and args.limit<1:raise ValueError('--limit must be positive')
    if args.retry_failed and not args.resume:raise ValueError('--retry-failed requires --resume')
    verify_prompts()
    asset = load_config(args.domain) if args.backend in ('emu', 'replay') else None
    seed = args.seed if args.seed is not None else (asset['config']['seed'] if asset else 6666)
    records=load_records(args.input)
    records=records[:args.limit] if args.limit else records
    records=records[args.worker_id::args.num_workers]
    if not records:raise ValueError('Selected worker has no records')
    jobs=[prepare_job(item,args,seed) for item in records]
    output=Path(args.output).resolve();root=Path(args.generated_root).resolve()
    if output==Path(args.input).resolve():raise ValueError('Output must differ from input')
    config={k:getattr(args,k) for k in ('domain','backend','model','vision_tokenizer','text_tokenizer',
            'device_map','vq_device','num_workers','worker_id','limit','seed_mode','no_proto')}
    config.update(seed=seed,input_sha256=file_digest(args.input),
                  image_root=str(Path(args.image_root).resolve()),generated_root=str(root),output=str(output),
                  images_sha256=content_digest([(j['id'],[file_digest(p) for p in j['reference_image_paths']]) for j in jobs]))
    if asset is not None:
        config['prompt_sha256'] = content_digest(asset)
    if args.backend == 'custom':
        if not args.local_adapter or not Path(args.local_adapter).is_file():
            raise ValueError('Custom generation needs --local-adapter pointing to a Python file')
        config['local_adapter_sha256'] = file_digest(args.local_adapter)
    elif args.backend == 'api':
        from task3.api_generation import api_config, prepare_api_job
        config['api'] = api_config(args)
        jobs = [prepare_api_job(job, item, args.image_root, args) for job, item in zip(jobs, records)]
        config['generation_sizes_sha256'] = content_digest([(j['id'], j['generation_size']) for j in jobs])
    elif args.backend=='replay':
        if not args.replay_file or not args.replay_root:raise ValueError('Replay needs --replay-file and --replay-root')
        if output==Path(args.replay_file).resolve():raise ValueError('Output must differ from replay input')
        replay=load_records(args.replay_file)
        config.update(replay_sha256=file_digest(args.replay_file),replay_root=str(Path(args.replay_root).resolve()),
                      replay_images_sha256=content_digest([(r['id'],file_digest(resolve_image(args.replay_root,r['generated_image'])))
                          for r in replay if r.get('generated_image') and r.get('success') is not False]))
    elif not args.dry_run:
        if not args.emu_repo or not args.model or not args.vision_tokenizer:
            raise ValueError('Emu needs --emu-repo, --model and --vision-tokenizer')
        repo=Path(args.emu_repo).resolve()
        if not (repo/'src/utils/model_utils.py').is_file():raise ValueError('Invalid Emu source checkout')
        config.update(emu_repo=str(repo),upstream_sha256=content_digest([(p.relative_to(repo).as_posix(),file_digest(p))
                      for p in sorted((repo/'src').rglob('*.py'))]))
    if args.dry_run:
        preview = {'dry_run': True, 'total': len(jobs), 'config': config, 'first_job': jobs[0]}
        if args.backend == 'api':
            from task3.api_generation import api_prompt
            preview['description_prompt'] = api_prompt(jobs[0]['context'])
        elif asset is not None:
            preview['prompt_before_image_encoding'] = build_source_prompts(asset, jobs[0]['context'], '<|IMAGE|>')[0]
        return preview
    meta=Path(str(output)+'.meta.json');owner=root/'.orderbench-generation.json'
    root.mkdir(parents=True,exist_ok=True)
    lock=root/'.orderbench-generation.lock'
    try:fd=os.open(str(lock),os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:raise ValueError('Generation directory is locked by another run; inspect before removing stale lock')
    os.close(fd)
    try:
        previous={}
        if output.exists() or meta.exists():
            if not args.resume:raise FileExistsError('Output exists; choose a new path or --resume')
            if not meta.is_file() or read_json(meta).get('config')!=config:raise ValueError('Resume configuration differs')
            previous=index_records(load_records(output,allow_empty=True)) if output.exists() else {}
        elif args.resume:raise ValueError('No checkpoint to resume')
        if owner.exists():
            if read_json(owner)!=config:raise ValueError('Generated directory belongs to a different experiment')
        elif any(p!=lock for p in root.iterdir()):
            raise ValueError('Use an empty generated directory for a new experiment')
        ids={item['id']:item for item in records}
        if set(previous)-set(ids):raise ValueError('Checkpoint contains unknown IDs')
        for sid,row in previous.items():
            if (type(row.get('success')) is not bool or row.get('record_sha256')!=checkpoint_digest(row)
                    or row.get('source_record_sha256')!=content_digest(ids[sid])):
                raise ValueError('Checkpoint is corrupt or belongs to different source records')
        save_json(owner,config);save_json(meta,{'config':config,'status':'running'})
        backend=None
        for item,job in zip(records,jobs):
            old=previous.get(item['id'])
            if old and old.get('success') and output_valid(old,root):continue
            if old and not args.retry_failed:
                if old.get('success'):
                    old.update(success=False,error='Generated artifact missing or corrupt; use --retry-failed',error_type='ArtifactError')
                    old['record_sha256']=checkpoint_digest(old)
                continue
            row={'id':item['id'],'domain':args.domain,'backend':args.backend,'model':args.model,
                 'source_record_sha256':content_digest(item),'seed_mode':args.seed_mode,'sample_seed':job['seed'],'success':False}
            try:
                if backend is None:
                    backend=make_backend(args,copy.deepcopy(asset))
                    random.seed(seed+args.worker_id)  # Source seeds after model initialization.
                result=backend.generate(job)
                from PIL import Image
                image=result.get('image')
                if not isinstance(image,Image.Image):raise ValueError('Model returned no image')
                stem=hashlib.sha256(item['id'].encode('utf-8')).hexdigest()
                path=root/'jpg'/(stem+'.jpg')
                jpeg_quality = 75 if args.backend == 'api' else 95
                atomic_artifact(path,lambda p:image.convert('RGB').save(p,'JPEG',quality=jpeg_quality))
                row.update(generated_image=path.relative_to(root).as_posix(),image_sha256=file_digest(path),
                           image_count=result.get('image_count',1),size=list(image.size))
                if args.backend == 'api':
                    row.update(predicted_description=result['predicted_description'],
                               requested_size=result['requested_size'], image_model=args.image_model)
                if not args.no_proto and result.get('proto_writer') is not None:
                    pb=root/'proto'/(stem+'.pb');atomic_artifact(pb,result['proto_writer'].save)
                    row.update(proto=pb.relative_to(root).as_posix(),proto_sha256=file_digest(pb))
                row['success']=True
            except Exception as exc:
                row.update(error_type=type(exc).__name__,error='Generation failed; inspect model, inputs and runtime configuration')
            row['record_sha256']=checkpoint_digest(row);previous[item['id']]=row
            save_json(output,[previous[x['id']] for x in records if x['id'] in previous])
            print(item['id']+(': ok' if row['success'] else ': failed'))
        final=[previous[x['id']] for x in records]
        save_json(output,final)
        report={'total':len(final),'successful':sum(row['success'] for row in final)}
        report['failed']=report['total']-report['successful']
        save_json(meta,{'config':config,'status':'finished',**report})
        return report
    finally:lock.unlink()
