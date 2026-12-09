"""Run inference and scoring for one OrderBench task and one domain."""
import argparse
from itertools import count
from pathlib import Path
import re
import subprocess
import sys

from orderbench.data import load_records, select_records, validate_record
from orderbench.io import file_digest, read_json, save_json


HERE = Path(__file__).resolve().parent
CONDITIONS = ('image', 'global', 'block')


def parser(backend=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="Supply one shuffled manifest per domain. Task1 runs all three conditions by default. "
               "For Task3's two-stage API set OPENAI_API_KEY for the description service and "
               "ORDERBENCH_IMAGE_API_KEY or DASHSCOPE_API_KEY for rendering. "
               "A custom local adapter exports create_backend(args); text tasks call "
               "generate(messages, item_id) for raw text; task3 calls generate(job) for {'image': PIL.Image}.")
    if backend:
        p.set_defaults(backend=backend)
    else:
        p.add_argument('--backend', choices=('local', 'api', 'external'), required=True)
    p.add_argument('--task', choices=('task1', 'task2', 'task3'), required=True)
    p.add_argument('--shuffled', '--input', type=Path, required=True, help='One shuffled JSON/JSONL manifest')
    p.add_argument('--image-root', type=Path, help='Defaults to the parent of the shuffled file')
    p.add_argument('--model', required=True, help='Chosen model ID, checkpoint path, or name for external predictions')
    p.add_argument('--results-root', type=Path, help='Defaults to results/ beside evaluation/')
    p.add_argument('--run-name', help='Model label used for the numbered result directory')
    p.add_argument('--ids', type=Path, help='JSON array selecting exact IDs within this domain')
    p.add_argument('--limit', type=int, help='Evaluate only the first N selected events')
    p.add_argument('--condition', choices=('all', *CONDITIONS), default='all', help='Task 1 conditions')
    p.add_argument('--domain', choices=('daily','robot'), help='Task 3 generation configuration')
    p.add_argument('--dry-run', action='store_true', help='Validate and save the assembled input without model calls')
    p.add_argument('--inference-python', default=sys.executable, help='Interpreter containing model dependencies')
    p.add_argument('--local-adapter', type=Path, help='Local Python module exporting create_backend(args)')
    p.add_argument('--base-url', help='OpenAI-compatible vision/text API endpoint; OPENAI_API_KEY from environment')
    p.add_argument('--decoding', choices=('greedy','source-default'), default='greedy', help='Text protocols')
    p.add_argument('--prompt-profile', choices=('api','local'),
                   help='Task 1/2 original prompt variant. Set the same variant when comparing backends. Defaults to the backend variant.')
    p.add_argument('--timeout', type=float, default=120)
    p.add_argument('--device-map', default='auto')
    p.add_argument('--max-new-tokens', type=int, default=2048)
    p.add_argument('--emu-repo', type=Path, help='Emu source checkout for built-in local image generation')
    p.add_argument('--vision-tokenizer', type=Path, help='Vision tokenizer for the built-in Emu loader')
    p.add_argument('--text-tokenizer', type=Path, help='Override the text tokenizer bundled with the Emu checkout')
    p.add_argument('--vq-device', help='Device for the Emu vision tokenizer (default: current CUDA device)')
    p.add_argument('--image-model', help='Task 3 API second-stage text-to-image model ID')
    p.add_argument('--image-provider', choices=('dashscope','openai'), default='dashscope')
    p.add_argument('--image-base-url', help='Image service endpoint')
    p.add_argument('--image-size', help='Task 3 API output resolution, WIDTHxHEIGHT')
    p.add_argument('--device', default='cpu', help='Task 3 scoring device')
    p.add_argument('--lpips-range', choices=('legacy-0-1','standard-minus1-1'), default='legacy-0-1')
    p.add_argument('--predictions', type=Path, help='Prediction file for --backend external')
    p.add_argument('--generated-root', type=Path, help='Image directory for external Task 3 predictions')
    return p


def protocols(args):
    if args.task == 'task1':
        conditions = CONDITIONS if args.condition == 'all' else (args.condition,)
        return ['ordering-' + condition for condition in conditions]
    return ['progress'] if args.task == 'task2' else ['future-frame']


def check_options(args):
    if args.prompt_profile and (args.task == 'task3' or args.backend == 'external'):
        raise ValueError('--prompt-profile applies to task1/2 inference')
    if args.limit is not None and args.limit < 1:
        raise ValueError('--limit must be positive')
    if args.task != 'task1' and args.condition != 'all':
        raise ValueError('--condition applies to task1')
    if args.local_adapter and (args.backend != 'local' or not args.local_adapter.is_file()):
        raise ValueError('--local-adapter requires a local backend and an existing Python file')
    if args.backend == 'external':
        if not args.predictions or not args.predictions.is_file() or args.dry_run:
            raise ValueError('External scoring requires an existing --predictions file and no --dry-run')
        if args.task == 'task1' and args.condition == 'all':
            raise ValueError('Specify the task1 --condition used to produce these predictions')
        if args.task == 'task3' and (not args.generated_root or not args.generated_root.is_dir()):
            raise ValueError('External task3 scoring requires --generated-root')
    elif args.predictions or args.generated_root:
        raise ValueError('--predictions and --generated-root apply to external scoring')
    elif args.task == 'task3':
        if not args.domain:
            raise ValueError('Specify --domain daily or robot for task3 generation')
        if args.backend == 'api' and not args.image_model:
            raise ValueError('Task3 API requires --model for description and --image-model for generation')
        if args.backend == 'local' and not args.local_adapter and not args.dry_run:
            if not args.emu_repo or not args.vision_tokenizer:
                raise ValueError('Provide --emu-repo and --vision-tokenizer, or a --local-adapter for your model')


def run_directory(args):
    root = (args.results_root or HERE.parent/'results') / args.task
    label = args.run_name or Path(args.model.rstrip('/\\')).name
    if not args.run_name and args.task == 'task3' and args.backend == 'api':
        label += '-' + args.image_model.rsplit('/',1)[-1]
    label = re.sub(r'[^\w.-]+', '-', label).strip('-.')[:100]
    if not label:
        raise ValueError('Provide a nonempty --run-name for this model')
    root.mkdir(parents=True,exist_ok=True)
    for i in count(1):
        run = root / f'{label}_{i}'
        try:
            run.mkdir()
            return run
        except FileExistsError:
            continue


def text_command(args, protocol, truth, predictions):
    script = 'run_api.py' if args.backend == 'api' else 'run_local_model.py'
    command = [args.inference_python, HERE/script, '--input', truth, '--task', protocol,
               '--image-root', args.image_root, '--model', args.model, '--output', predictions,
               '--decoding', args.decoding, '--max-new-tokens', args.max_new_tokens,
               '--device-map', args.device_map, '--timeout', args.timeout]
    if args.local_adapter:
        command.extend(['--local-adapter', args.local_adapter])
    if args.base_url:
        command.extend(['--base-url', args.base_url])
    if args.prompt_profile:
        command.extend(['--profile', args.prompt_profile])
    return command


def image_command(args, truth, predictions, images):
    backend = 'api' if args.backend == 'api' else ('custom' if args.local_adapter else 'emu')
    command = [args.inference_python, HERE/'eval_script.py', 'generate', '--backend', backend,
               '--domain', args.domain, '--input', truth, '--image-root', args.image_root,
               '--model', args.model, '--output', predictions, '--generated-root', images,
               '--device-map', args.device_map]
    options = ('local_adapter','emu_repo','vision_tokenizer','text_tokenizer','vq_device') if args.backend == 'local' else (
        'base_url','image_model','image_provider','image_base_url','image_size','timeout')
    for key in options:
        value = getattr(args, key)
        if value is not None:
            command.extend(['--'+key.replace('_','-'),value])
    return command


def invoke(command, preview=None):
    command = list(map(str, command))
    if preview is None:
        return subprocess.run(command).returncode
    with preview.open('w',encoding='utf8') as stream:
        return subprocess.run(command + ['--dry-run'], stdout=stream).returncode


def run_protocol(args, protocol, truth, out):
    predictions = args.predictions or out/'predictions.json'
    images = args.generated_root or out/'generated'
    inference_status = 0
    if args.backend != 'external':
        command = (image_command(args, truth, predictions, images) if args.task == 'task3'
                   else text_command(args, protocol, truth, predictions))
        if args.dry_run:
            return invoke(command, out/'preview.json')
        inference_status = invoke(command)
        if inference_status not in (0,1) or not predictions.is_file():
            return inference_status or 2
    command = [sys.executable, HERE/'metric.py','--task',args.task,'--truth',truth,'--predictions',predictions,
               '--output',out/'metrics.json']
    if args.task == 'task3':
        command.extend(['--image-root',args.image_root,'--generated-root',images,
                        '--device',args.device,'--lpips-range',args.lpips_range])
    else:
        command.extend(['--csv',out/'metrics.csv'])
    scoring_status = invoke(command)
    return scoring_status or inference_status


def evaluate(args):
    check_options(args)
    args.image_root = args.image_root or args.shuffled.parent
    rows = load_records(args.shuffled)
    if args.ids:
        rows = select_records(rows, read_json(args.ids))
    if args.limit:
        rows = rows[:args.limit]
    selected = protocols(args)
    for row in rows:
        if args.task == 'task3':
            issues = validate_record(row, args.image_root) + validate_record(row, args.image_root, 'future-frame')
        else:
            issues = [issue for key in selected for issue in validate_record(row,args.image_root,key)]
        if issues:
            raise ValueError(f"{row['id']}: " + '; '.join(dict.fromkeys(issues)))
    run = run_directory(args)
    truth = run/'truth.json'
    save_json(truth, rows)
    report = {'task':args.task, 'backend':args.backend, 'model':args.model, 'count':len(rows),
              'shuffled_sha256':file_digest(args.shuffled), 'dry_run':args.dry_run,
              'status':'running','exit_codes':{}}
    if args.backend == 'api' and args.task == 'task3':
        report.update(image_model=args.image_model, image_provider=args.image_provider)
    if args.backend in ('local', 'api') and args.task != 'task3':
        report['prompt_profile'] = args.prompt_profile or args.backend
    print(f'Results: {run}', flush=True)
    save_json(run/'run.json',report)
    try:
        for protocol in selected:
            out = run/protocol
            out.mkdir()
            report['exit_codes'][protocol] = run_protocol(args,protocol,truth,out)
            save_json(run/'run.json',report)
        code = max(abs(value) for value in report['exit_codes'].values())
        report['status'] = 'finished' if code == 0 else 'failed'
        return code
    finally:
        if report['status'] == 'running':
            report['status'] = 'interrupted'
        save_json(run/'run.json', report)


def main(argv=None, *, backend=None):
    args = parser(backend).parse_args(argv)
    try:
        return evaluate(args)
    except (OSError, ValueError, KeyError, ImportError) as exc:
        print(f'Error: {exc}',file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
