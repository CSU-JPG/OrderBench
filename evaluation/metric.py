"""Score one OrderBench experiment using its separate ground truth and predictions."""
import argparse
from pathlib import Path

from task1.evaluate import main as score_order
from task2.evaluate import main as score_progress
from task3.evaluate import main as score_frames


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', choices=('task1','task2','task3'), required=True)
    p.add_argument('--truth','--shuffled', type=Path, required=True, help='Exact manifest used for this run')
    p.add_argument('--predictions', type=Path, required=True, help='Ranking predictions or generated-image mapping')
    p.add_argument('--output', type=Path, help='Defaults to metrics.json beside the predictions')
    p.add_argument('--csv', type=Path, help='Task 1/2 per-event scores (default: output stem with .csv)')
    p.add_argument('--image-root', type=Path, help='Ground-truth image root (default: manifest directory)')
    p.add_argument('--generated-root', type=Path, help='Task 3 root for generated_image paths')
    p.add_argument('--device', default='cpu')
    p.add_argument('--clip-model', default='ViT-B/32')
    p.add_argument('--lpips-net', default='vgg')
    p.add_argument('--lpips-range', choices=('legacy-0-1','standard-minus1-1'), default='legacy-0-1')
    args = p.parse_args(argv)
    output = args.output or args.predictions.with_name('metrics.json')
    destinations = [output]
    common = ['--truth',str(args.truth),'--predictions',str(args.predictions),'--output',str(output)]
    if args.task == 'task3':
        if not args.generated_root or args.csv:
            p.error('Task 3 requires --generated-root and saves per-image scores in the JSON report')
        score = score_frames
        common += ['--image-root',str(args.image_root or args.truth.parent),
                   '--generated-root',str(args.generated_root),'--device',args.device,
                   '--clip-model',args.clip_model,'--lpips-net',args.lpips_net,'--lpips-range',args.lpips_range]
    else:
        score = score_order if args.task == 'task1' else score_progress
        csv_file = args.csv or output.with_suffix('.csv')
        destinations.append(csv_file)
        common += ['--csv',str(csv_file)]
    paths = [path.resolve() for path in destinations]
    if len(set(paths)) != len(paths) or set(paths) & {args.truth.resolve(),args.predictions.resolve()}:
        p.error('Metric outputs must be distinct from one another and from input files')
    return score(common)


if __name__ == '__main__':
    raise SystemExit(main())
