"""Download OrderBench manifests and original frames from Hugging Face."""
import argparse
import os
from pathlib import Path
from urllib.parse import urlsplit

DEFAULT_REPO_ID = 'CSU-JPG/OrderBench'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--repo-id', '--repo-url',
        default=os.environ.get('ORDERBENCH_DATASET_REPO') or DEFAULT_REPO_ID,
        help=f'Hugging Face dataset URL or ID (default: ORDERBENCH_DATASET_REPO or {DEFAULT_REPO_ID})',
    )
    parser.add_argument('--revision',default='main',help='Use a dataset commit hash for reproducibility')
    parser.add_argument('--local-dir',default=str(Path(__file__).resolve().parent),
                        help='Dataset directory for daily/ and robot/ (default: this data directory)')
    parser.add_argument('--include',nargs='+',default=['daily/**','robot/**'],
                        help='HF allow_patterns (default: daily/** robot/**)')
    args=parser.parse_args(argv)
    repo_id = args.repo_id.strip()
    if not repo_id:
        parser.error('The dataset URL or ID cannot be empty.')
    if '://' in repo_id:
        url = urlsplit(repo_id)
        parts = url.path.strip('/').split('/')
        if url.scheme != 'https' or url.netloc != 'huggingface.co' or len(parts) != 3 or parts[0] != 'datasets' or not all(parts[1:]):
            parser.error('Use the dataset page URL: https://huggingface.co/datasets/OWNER/REPOSITORY')
        repo_id = '/'.join(parts[1:])
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=repo_id,repo_type='dataset',revision=args.revision,
                      local_dir=Path(args.local_dir),allow_patterns=args.include,token=os.environ.get('HF_TOKEN'))
    print('Downloaded to '+str(Path(args.local_dir).resolve()))


if __name__=='__main__': main()
