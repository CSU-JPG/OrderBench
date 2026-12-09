import argparse
import csv
import json
from pathlib import Path
import sys

from .data import load_records, prepare_record, validate_record, select_records
from .io import save_json, read_json
from .messages import TASKS, PROFILES, verify_prompts


def main(argv=None):
    parser=argparse.ArgumentParser(description='OrderBench data preparation and evaluation')
    subs=parser.add_subparsers(dest='command',required=True)
    p=subs.add_parser('validate',help='Check metadata, paths, permutations and blocks')
    p.add_argument('--input',required=True); p.add_argument('--image-root')
    p.add_argument('--task',choices=TASKS+('future-frame',)); p.add_argument('--verify-images',action='store_true')
    p.add_argument('--report',required=True)
    p=subs.add_parser('shuffle',help='Shuffle five trusted chronological selected_images')
    p.add_argument('--input',required=True); p.add_argument('--output',required=True)
    p.add_argument('--seed',required=True,type=int); p.add_argument('--block-size',type=int,choices=(2,3))
    p.add_argument('--frames-field',choices=('selected_images','image_paths','image_paths_main'),
                   help='Explicit chronological field; otherwise matching fields are inferred')
    p=subs.add_parser('subset',help='Select exact IDs from an external JSON array, retaining its order')
    p.add_argument('--input',required=True);p.add_argument('--ids',required=True);p.add_argument('--output',required=True)
    p=subs.add_parser('run',help='Run an experiment or an offline response replay')
    p.add_argument('--input',required=True); p.add_argument('--image-root',required=True)
    p.add_argument('--output',required=True); p.add_argument('--task',required=True,choices=TASKS)
    p.add_argument('--profile',required=True,choices=PROFILES)
    p.add_argument('--backend',required=True,choices=('openai','qwen','custom','replay'))
    p.add_argument('--local-adapter',help='Python file exporting create_backend(args) for a local model')
    p.add_argument('--model'); p.add_argument('--base-url')
    p.add_argument('--replay-file'); p.add_argument('--timeout',type=float,default=120)
    p.add_argument('--retries',type=int,default=2); p.add_argument('--max-new-tokens',type=int,default=2048)
    p.add_argument('--device-map',default='auto'); p.add_argument('--dtype',default='auto')
    p.add_argument('--attention-implementation'); p.add_argument('--limit',type=int)
    p.add_argument('--decoding',choices=('greedy','source-default'),default='greedy',
                   help='Paper deterministic decoding, or unchanged provider/model source defaults')
    p.add_argument('--resume',action='store_true'); p.add_argument('--retry-failed',action='store_true')
    p.add_argument('--dry-run',action='store_true')
    p=subs.add_parser('score',help='Compute normalized ordering/progress metrics')
    p.add_argument('--truth',required=True); p.add_argument('--predictions',required=True)
    p.add_argument('--output',required=True); p.add_argument('--csv')
    p=subs.add_parser('score-images',help='Evaluate generated fifth frames (generation supplied separately)')
    p.add_argument('--truth',required=True); p.add_argument('--predictions',required=True)
    p.add_argument('--image-root',required=True); p.add_argument('--generated-root',required=True)
    p.add_argument('--output',required=True); p.add_argument('--device',default='cpu')
    p.add_argument('--clip-model',default='ViT-B/32'); p.add_argument('--lpips-net',default='vgg')
    p.add_argument('--lpips-range',required=True,choices=('legacy-0-1','standard-minus1-1'))
    from .future import add_parser
    add_parser(subs)
    subs.add_parser('verify-prompts',help='Verify hashes of all original prompt assets')
    args=parser.parse_args(argv)
    try:
        if args.command=='verify-prompts':
            result=verify_prompts()
        elif args.command=='validate':
            records=load_records(args.input)
            rows=[{'id':x['id'],'errors':validate_record(x,args.image_root,args.task,args.verify_images)} for x in records]
            result={'total':len(rows),'invalid':sum(bool(x['errors']) for x in rows),'samples':rows}
            save_json(args.report,result)
            print(json.dumps({k:v for k,v in result.items() if k!='samples'}))
            return 1 if result['invalid'] else 0
        elif args.command=='shuffle':
            if Path(args.output).exists():
                raise FileExistsError('Shuffle output exists; choose a new path')
            records=load_records(args.input)
            output=[prepare_record(x,args.seed,args.block_size,args.frames_field) for x in records]
            save_json(args.output,output)
            save_json(str(args.output)+'.meta.json',{'seed':args.seed,'block_size':args.block_size,'frames_field':args.frames_field,'count':len(output)})
            result={'prepared':len(output)}
        elif args.command=='subset':
            if Path(args.output).exists():
                raise FileExistsError('Subset output exists; choose a new path')
            output=select_records(load_records(args.input),read_json(args.ids))
            save_json(args.output,output)
            result={'selected':len(output)}
        elif args.command=='run':
            from .runner import run
            if args.local_adapter:
                if args.backend not in ('qwen','custom'):
                    raise ValueError('--local-adapter requires local inference')
                args.backend='custom'
            result=run(args)
        elif args.command=='generate':
            from .future import run_generation
            result=run_generation(args)
        elif args.command=='score':
            from .metrics.ranking import evaluate
            truth,preds=load_records(args.truth),load_records(args.predictions,allow_empty=True)
            result=evaluate(truth,preds)
            save_json(args.output,result)
            if args.csv:
                path=Path(args.csv); path.parent.mkdir(parents=True,exist_ok=True)
                with path.open('w',encoding='utf-8',newline='') as f:
                    writer=csv.DictWriter(f,fieldnames=list(result['per_sample'][0]))
                    writer.writeheader(); writer.writerows(result['per_sample'])
            result={k:v for k,v in result.items() if k not in ('per_sample','by_type','by_subtype')}
        elif args.command=='score-images':
            from .metrics.images import ImageMetrics,evaluate_images
            metric=ImageMetrics(args.device,args.clip_model,args.lpips_net,args.lpips_range)
            result=evaluate_images(load_records(args.truth),load_records(args.predictions,allow_empty=True),args.image_root,args.generated_root,metric)
            result['settings']={'clip_model':args.clip_model,'lpips_net':args.lpips_net,'lpips_range':args.lpips_range,
                                'padding':'centered black, max pair dimensions','ssim_data_range':1.0}
            save_json(args.output,result)
            result={k:v for k,v in result.items() if k!='per_sample'}
            print(json.dumps(result,ensure_ascii=False,indent=2))
            return 1 if result['missing_or_failed'] else 0
        print(json.dumps(result,ensure_ascii=False,indent=2))
        return 1 if args.command in ('run','generate') and result.get('failed',0) else 0
    except (ValueError,FileNotFoundError,FileExistsError,ImportError) as exc:
        print('Error: '+str(exc),file=sys.stderr)
        return 2


if __name__=='__main__':
    sys.exit(main())
